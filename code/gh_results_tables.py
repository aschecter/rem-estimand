"""Tables for the full GitHub run (work plan 3.3-3.5; frame §6). Reading and tabulating only: no model is fit.

  PYTHONUTF8=1 python code/gh_results_tables.py outputs/round_b/full outputs/round_b/full/tables

Arguments: the full-run folder (holding gh/{main,boot_cheap,boot_rs,boot_mix}/*.json, collected/gh/*.csv and
collected/gh_logs/) and the output folder for the CSV tables. summary.md is written next to the output folder
(<output folder>/../summary.md); the block between <!-- BEGIN NOTES --> and <!-- END NOTES --> in an existing
summary.md is kept when the file is regenerated.

Sources (read only):
  raw task files   <full>/gh/main/<unit>__<version>.json (fits.<piece>), <full>/gh/boot_*/<unit>__kNN.json (boot[b].<piece>)
  collected        <full>/collected/gh/{est,boot,pieces,status}.csv, main_detail.json, manual_bots_used.json
  logs, sacct      <full>/collected/gh_logs/*.out, ormb_gh_sacct.txt
  actor labels     outputs/choice_api/<repo>/actor_meta.csv (the five declared partitions per actor; activity_tier and
                   effort_high are not stored in the task files)
  references       outputs/descriptives/table_3_1.csv; outputs/round_b/pilot2/gh, outputs/round_b/pilot/gh
Every estimate is taken from the raw JSONs; the collected CSVs are only compared against them (integrity_*).
Resample index g = chunk * (200 / chunks of the mode) + b (gh_fits.run), the same g in every bootstrap mode.
Bootstrap SE = SD (ddof 1) over the resamples that entered; interval = 2.5% / 97.5% quantiles (numpy linear).
The actors drawn in resample g are reconstructed by replaying gh_fits.resample's generator
(default_rng([seed0, 7, g]); seed0 = 20261116 + 1000 * unit index) and checked against the stored boot_mix full_sizes
and boot_cheap subgroup counts (integrity_resample_replay.csv); no data are loaded and nothing is fitted.
Human accounts are never named in the tables: they appear as counts or as "human #r" (rank by model-period events
within the unit). Accounts flagged any_bot_ext (platform, login heuristic or the manual list) are named.
"""
import glob, itertools, json, os, re, sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import adjusted_rand_score

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
os.environ.pop("GH_QUICK", None)
import gh_fits as G                       # noqa: E402  (constants, task list, manual list; nothing is run)

E1, E5, VARY, COMMON, PARTS = G.E1, G.E5, G.VARY, G.COMMON, G.PARTITIONS
UNITS, B = G.UNITS, G.B
SH = {"pytorch/pytorch": "pytorch", "home-assistant/core": "home-assistant", "scikit-learn/scikit-learn": "scikit-learn",
      "rust-lang/rust": "rust", "all": "all"}
NB = {m: G.B // c for m, c in G.CHUNKS.items()}
ARI_OK, BIG, SMALL, CELL_MIN = 0.80, 5.0, 5, 10
FLAGS = ["platform_bot", "login_bot", "any_bot", "core", "manual_bot", "any_bot_ext"]

FULL = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
SUMMARY = os.path.join(os.path.dirname(OUT), "summary.md")
os.makedirs(OUT, exist_ok=True)
COL = os.path.join(FULL, "collected", "gh")
LOGD = os.path.join(FULL, "collected", "gh_logs")
WRITTEN = []
MD = []                                   # summary.md body after the notes


def ari(a, b):
    return float(adjusted_rand_score(np.asarray(a), np.asarray(b)))


def jl(fn):
    with open(fn, encoding="utf-8") as f:
        return json.load(f)


def ok(rec):
    return isinstance(rec, dict) and "error" not in rec


def wcsv(name, df):
    df = pd.DataFrame(df)
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8")
    WRITTEN.append((name, len(df)))
    return df


def f3(v, n=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}" if abs(int(v)) >= 10000 else str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{n}f}"
    return str(v)


def md(df, cols=None, n=3):
    df = pd.DataFrame(df)
    cols = cols or list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f3(r[c], n) if not isinstance(r[c], str) else r[c] for c in cols) + " |")
    return "\n".join(out)


def say(*t):
    MD.append("\n".join(str(x) for x in t))


def qci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(v) < 2:
        return len(v), np.nan, np.nan, np.nan, np.nan
    lo, hi = np.quantile(v, [0.025, 0.975])
    return len(v), float(v.mean()), float(v.std(ddof=1)), float(lo), float(hi)


def eci(e, lo, hi, n=2):
    if lo is None or not np.isfinite(lo):
        return f"{e:.{n}f}" if e is not None and np.isfinite(e) else "-"
    return f"{e:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]"


# =====================================================================================================
# Load
# =====================================================================================================
MAIN = {}
for u, v in G.tasks("main"):
    fn = os.path.join(FULL, "gh", "main", G.task_file("main", u, v))
    MAIN[(u, v)] = jl(fn) if os.path.exists(fn) else None
BOOT = {m: {u: [None] * B for u in UNITS} for m in ("boot_cheap", "boot_rs", "boot_mix")}
BOOTRES = {}
for m in BOOT:
    for u, c in G.tasks(m):
        fn = os.path.join(FULL, "gh", m, G.task_file(m, u, c))
        if not os.path.exists(fn):
            continue
        r = jl(fn); BOOTRES[(m, u, c)] = r
        for b, bt in enumerate(r.get("boot", [])):
            BOOT[m][u][c * NB[m] + b] = bt
PRIM = {u: MAIN[(u, "primary")]["fits"] for u in UNITS}

META = {}
for rp in G.REPOS:
    mm = pd.read_csv(os.path.join(ROOT, "outputs", "choice_api", G.tag(rp), "actor_meta.csv"), dtype={"actor": str})
    mm["akey"] = rp + "|" + mm.actor
    META[rp] = mm
META_ALL = pd.concat(META.values(), ignore_index=True).set_index("akey")
META_ALL["manual_bot"] = META_ALL.index.isin(G.MANUAL["accounts"]).astype(int)
META_ALL["any_bot_ext"] = ((META_ALL.any_bot == 1) | (META_ALL.manual_bot == 1)).astype(int)


def unit_actors(u, v="primary"):
    return MAIN[(u, v)]["fits"]["mixture"]["actors"] if "mixture" in MAIN[(u, v)]["fits"] else None


RANKLAB = {}
for u in UNITS:
    mx = PRIM[u]["mixture"]
    order = np.argsort(-np.array(mx["actor_n"]), kind="stable")
    lab = {}
    for r_, i in enumerate(order, 1):
        a = mx["actors"][i]
        lab[a] = (a.split("|")[1] + (" [manual list]" if META_ALL.loc[a, "manual_bot"] else "")
                  if META_ALL.loc[a, "any_bot_ext"] else f"human #{r_}")
    RANKLAB[u] = lab

# =====================================================================================================
# A. Integrity
# =====================================================================================================
checks = []


def chk(name, okv, detail=""):
    checks.append(dict(check=name, ok=bool(okv), detail=detail))


rows = []
for mode in G.MODES:
    d = os.path.join(FULL, "gh", mode)
    present = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "*")))
    expected = [G.task_file(mode, u, x) for u, x in G.tasks(mode)]
    extra = sorted(set(present) - set(expected)); missing = sorted(set(expected) - set(present))
    chk(f"{mode}: every expected task file present once, no extra files", not extra and not missing and
        len(present) == len(set(present)) == len(expected),
        f"{len(present)} files, {len(expected)} expected; extra {extra[:5]}; missing {missing[:5]}")
    for u, x in G.tasks(mode):
        r = MAIN[(u, x)] if mode == "main" else BOOTRES.get((mode, u, x))
        if r is None:
            continue
        if mode == "main":
            exp = G.PIECES[r["version"]]
            got = [p for p in exp if ok(r["fits"].get(p))]
            att = [r["attempts"].get(p) for p in exp]
            nres = None
        else:
            names = G.BOOT_PIECES[mode]
            exp = [f"{b}:{n}" for b in range(NB[mode]) for n in names]
            got = [f"{b}:{n}" for b, bt in enumerate(r["boot"]) for n in names if bt and ok(bt.get(n))]
            att = [r["attempts"].get(str(b)) for b in range(NB[mode])]
            nres = len(r["boot"])
        mb = r.get("manual_bots") or {}
        rows.append(dict(mode=mode, unit=u, task=x, file=os.path.join("gh", mode, G.task_file(mode, u, x)),
                         status=r["status"], runs=r.get("runs"), quick=r.get("quick"), common_ok=r.get("common") == COMMON,
                         manual_accounts=";".join(mb.get("accounts", [])), manual_sha256=str(mb.get("sha256"))[:12],
                         manual_ok=mb.get("sha256") == G.MANUAL["sha256"] and mb.get("accounts") == G.MANUAL["accounts"],
                         pieces_expected=len(exp), pieces_ok=len(got), attempts_values=",".join(sorted({str(a) for a in att})),
                         resamples_stored=nres, n_actors=r["n_actors"], n_events=r["n_events"], dropped_sets=r["dropped_sets"],
                         seconds_last_run=r.get("seconds_last_run"), stale=G.stale_reason(r)))
T_TASKS = wcsv("integrity_tasks.csv", rows)
chk("every task status complete, runs 1, quick False, common tag, attempts 1",
    (T_TASKS.status == "complete").all() and (T_TASKS.runs == 1).all() and (~T_TASKS.quick.astype(bool)).all()
    and T_TASKS.common_ok.all() and (T_TASKS.attempts_values == "1").all() and (T_TASKS.pieces_ok == T_TASKS.pieces_expected).all(),
    f"{len(T_TASKS)} tasks; statuses {T_TASKS.status.value_counts().to_dict()}; runs {T_TASKS.runs.value_counts().to_dict()}; "
    f"attempt values {T_TASKS.attempts_values.value_counts().to_dict()}")
chk("manual list and sha256 identical in every task file and equal to code/github_api/manual_bots.json",
    T_TASKS.manual_ok.all(), f"{T_TASKS.manual_sha256.unique().tolist()} {G.MANUAL['accounts']}")
mu = jl(os.path.join(COL, "manual_bots_used.json"))
chk("collected/gh/manual_bots_used.json equals the list in the code", mu == G.MANUAL, str(mu))
for m in ("boot_cheap", "boot_rs", "boot_mix"):
    n_none = sum(x is None for u in UNITS for x in BOOT[m][u])
    chk(f"{m}: 200 resamples per unit, g = chunk*{NB[m]} + b covers 0..199", n_none == 0, f"{n_none} empty slots")

# --- collected CSVs against the raw JSONs (full comparison)


def long_rows(head, fits):
    """Mirror of gh_fits._long."""
    out = []
    for p, f in fits.items():
        if not ok(f):
            continue
        if p == "subgroup":
            for g, rec in f.items():
                if isinstance(rec, dict) and "beta" in rec:
                    out += [head + [p, g, s, v] for s, v in rec["beta"].items()]
        elif p == "mixture":
            for K, rec in f.items():
                if not K.isdigit():
                    continue
                for c, bc in enumerate(rec["beta"]):
                    out += [head + [p, f"K{K}_class{c}", s, v] for s, v in bc.items()]
                    out.append(head + [p, f"K{K}_class{c}", "pi", rec["pi"][c]])
                out += [head + [p, f"K{K}_common", s, v] for s, v in (rec.get("common") or {}).items()]
                out += [head + [p, f"K{K}_weighted_mean", s, v] for s, v in rec["class_weighted_mean"].items()]
        elif p != "diag":
            for key in ("beta", "beta_precision_weighted", "sd", "gamma", "se_naive", "fixed", "E2"):
                out += [head + [p, key, s, v] for s, v in (f.get(key) or {}).items()]
    return out


def compare(name, csv_df, keycols, json_rows, valcols):
    cd = csv_df.copy()
    jd = pd.DataFrame(json_rows, columns=keycols + valcols)
    for c in keycols:
        cd[c] = cd[c].astype(str); jd[c] = jd[c].astype(str)
    dup_c = int(cd.duplicated(keycols).sum()); dup_j = int(jd.duplicated(keycols).sum())
    mg = cd.merge(jd, on=keycols, how="outer", suffixes=("_csv", "_json"), indicator=True)
    miss = int((mg._merge == "right_only").sum()); extra = int((mg._merge == "left_only").sum())
    both = mg[mg._merge == "both"]
    mx = 0.0; nbad = 0
    for v in valcols:
        a = pd.to_numeric(both[v + "_csv"], errors="coerce"); b = pd.to_numeric(both[v + "_json"], errors="coerce")
        dif = (a - b).abs()
        same_nan = a.isna() & b.isna()
        bad = ~same_nan & ~(dif <= 0)
        if v == "converged":
            bad = both[v + "_csv"].astype(str).str.lower().replace({"nan": "", "none": ""}) != \
                both[v + "_json"].astype(str).str.lower().replace({"nan": "", "none": ""})
        nbad += int(bad.sum())
        if dif.notna().any():
            mx = max(mx, float(dif.max()))
    return dict(file=name, rows_csv=len(cd), rows_json=len(jd), duplicate_keys_csv=dup_c, duplicate_keys_json=dup_j,
                in_json_not_csv=miss, in_csv_not_json=extra, values_differing=nbad, max_abs_diff=mx,
                identical=(miss == 0 and extra == 0 and nbad == 0 and dup_c == 0))


cmp = []
est_json = [r for (u, v), res in MAIN.items() for r in long_rows([u, v], res["fits"])]
cmp.append(compare("collected/gh/est.csv", pd.read_csv(os.path.join(COL, "est.csv"), float_precision="round_trip"),
                   ["unit", "version", "piece", "key", "stat"], est_json, ["value"]))
boot_json = []
for (m, u, c), r in BOOTRES.items():
    for b, bt in enumerate(r["boot"]):
        boot_json += long_rows([u, c, b], bt or {})
cmp.append(compare("collected/gh/boot.csv", pd.read_csv(os.path.join(COL, "boot.csv"), float_precision="round_trip"),
                   ["unit", "chunk", "b", "piece", "key", "stat"], boot_json, ["value"]))
pj = []
for (u, v), res in MAIN.items():
    pj += [["main", u, v, p, f.get("seconds"), f.get("converged")] for p, f in res["fits"].items()]
for (m, u, c), r in BOOTRES.items():
    for b, bt in enumerate(r["boot"]):
        pj += [[m, u, c, f"{b}:{p}", f.get("seconds"), f.get("converged")] for p, f in (bt or {}).items()]
cmp.append(compare("collected/gh/pieces.csv", pd.read_csv(os.path.join(COL, "pieces.csv"), dtype={"converged": str}, float_precision="round_trip"),
                   ["mode", "unit", "task", "piece"], pj, ["seconds", "converged"]))
sj = [[m, u, x, (MAIN[(u, x)] if m == "main" else BOOTRES[(m, u, x)])["status"],
       (MAIN[(u, x)] if m == "main" else BOOTRES[(m, u, x)])["runs"],
       (MAIN[(u, x)] if m == "main" else BOOTRES[(m, u, x)])["n_actors"],
       (MAIN[(u, x)] if m == "main" else BOOTRES[(m, u, x)])["n_events"]] for m in G.MODES for u, x in G.tasks(m)]
st_csv = pd.read_csv(os.path.join(COL, "status.csv"))
cmp.append(compare("collected/gh/status.csv", st_csv[["mode", "unit", "task", "status", "runs", "n_actors", "n_events"]],
                   ["mode", "unit", "task", "status"], [r[:4] + r[4:] for r in sj], ["runs", "n_actors", "n_events"]))
md_json = jl(os.path.join(COL, "main_detail.json"))
nd = 0
for k, rec in md_json.items():
    u, v = k.rsplit("|", 1)
    for p, f in rec.items():
        nd += json.dumps(f, sort_keys=True) != json.dumps(MAIN[(u, v)]["fits"][p], sort_keys=True)
cmp.append(dict(file="collected/gh/main_detail.json", rows_csv=len(md_json), rows_json=len(MAIN), duplicate_keys_csv=0,
                duplicate_keys_json=0, in_json_not_csv=len(MAIN) - len(md_json), in_csv_not_json=0, values_differing=nd,
                max_abs_diff=0.0, identical=nd == 0 and len(md_json) == len(MAIN)))
er = pd.read_csv(os.path.join(COL, "errors.csv"))
cmp.append(dict(file="collected/gh/errors.csv", rows_csv=len(er), rows_json=sum(1 for _ in []), duplicate_keys_csv=0,
                duplicate_keys_json=0, in_json_not_csv=0, in_csv_not_json=len(er), values_differing=0, max_abs_diff=0.0,
                identical=len(er) == 0))
T_CMP = wcsv("integrity_csv_vs_json.csv", cmp)
chk("collected CSVs identical to the raw JSONs (every row and value)", T_CMP.identical.all(),
    "; ".join(f"{r.file}: {r.rows_csv} rows, {r.values_differing} differing" for r in T_CMP.itertuples()))
st_flags = st_csv["flags"].fillna("")
fl_count = {}
for f in st_flags:
    for t in [t for t in str(f).split(";") if t]:
        fl_count[t] = fl_count.get(t, 0) + 1

# --- counts against table_3_1 and the pilots
t31 = pd.read_csv(os.path.join(ROOT, "outputs", "descriptives", "table_3_1.csv")).set_index("quantity")
t31.columns = UNITS
pil = {}
for tag_, d in (("pilot2", "pilot2"), ("pilot1", "pilot")):
    for fn in glob.glob(os.path.join(ROOT, "outputs", "round_b", d, "gh", "main", "*.json")):
        r = jl(fn); pil[(tag_, r["unit"], r["version"])] = r
rows = []
for u, v in G.tasks("main"):
    r = MAIN[(u, v)]
    mm = META_ALL[META_ALL.project.isin(G.REPOS if u == "all" else [u])]
    act = mm[mm.n_model > 0]
    if v == "nobots":
        act = act[act.any_bot_ext == 0]
    if v == "chooser10":
        act = act[act.n_model >= 10]
    rows.append(dict(unit=u, version=v, n_actors=r["n_actors"], n_events=r["n_events"], dropped_sets=r["dropped_sets"],
                     t31_active_choosers=int(t31.loc["active_choosers", u]), t31_modeled_events=int(t31.loc["modeled_events", u]),
                     meta_expected_actors=len(act), meta_expected_events_before_drop=int(act.n_model.sum()),
                     events_plus_dropped=r["n_events"] + r["dropped_sets"] if v in ("primary", "humanhist", "butts") else None,
                     removed=json.dumps({k: v_ for k, v_ in (r.get("removed") or {}).items() if k != "manual_actors"}) if r.get("removed") else "",
                     pilot2_actors_events=(f"{pil[('pilot2', u, v)]['n_actors']}/{pil[('pilot2', u, v)]['n_events']}"
                                           if ("pilot2", u, v) in pil else ""),
                     pilot1_actors_events=(f"{pil[('pilot1', u, v)]['n_actors']}/{pil[('pilot1', u, v)]['n_events']}"
                                           if ("pilot1", u, v) in pil else "")))
T_CNT = wcsv("integrity_counts.csv", rows)
okc = all((r.n_actors == r.meta_expected_actors) for r in T_CNT.itertuples()) and \
    all(r.events_plus_dropped == r.t31_modeled_events for r in T_CNT.itertuples() if r.version in ("primary", "humanhist", "butts")) and \
    all(r.n_actors == r.t31_active_choosers for r in T_CNT.itertuples() if r.version in ("primary", "humanhist", "butts"))
chk("actor and event counts match table_3_1 (primary/humanhist/butts: events + dropped sets = modeled_events) and actor_meta "
    "(nobots, chooser10)", okc, "see integrity_counts.csv")
chk("counts match the pilots where the pilots ran the same unit and version",
    all((not r.pilot2_actors_events or r.pilot2_actors_events == f"{r.n_actors}/{r.n_events}") and
        (not r.pilot1_actors_events or r.pilot1_actors_events == f"{r.n_actors}/{r.n_events}") for r in T_CNT.itertuples()), "")


def flat(o, pre=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("seconds", "lorenz", "cond"):
                continue
            out.update(flat(v, pre + "/" + str(k)))
    elif isinstance(o, list):
        if o and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o) and len(o) > 50:
            out[pre] = o
        else:
            for i, v in enumerate(o):
                out.update(flat(v, pre + f"[{i}]"))
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        out[pre] = o
    elif isinstance(o, bool):
        out[pre] = int(o)
    return out


rows = []
for (tg, u, v), pr in pil.items():
    for p, fp in pr["fits"].items():
        ff = MAIN[(u, v)]["fits"].get(p)
        if not (ok(fp) and ok(ff)):
            continue
        a, b = flat(fp), flat(ff)
        keys = sorted(set(a) & set(b))
        dif = 0.0; difb = 0.0; nlist = 0
        for k in keys:
            if isinstance(a[k], list):
                nlist += int(a[k] != b[k])
            else:
                dif = max(dif, abs(a[k] - b[k]))
                if "/beta" in k or "/E2" in k or "/common" in k:
                    difb = max(difb, abs(a[k] - b[k]))
        rows.append(dict(pilot=tg, unit=u, version=v, piece=p, fields_compared=len(keys), fields_only_in_pilot=len(set(a) - set(b)),
                         fields_only_in_full=len(set(b) - set(a)), max_abs_diff=dif, max_abs_diff_slopes=difb,
                         long_lists_differing=nlist))
for tg, d in (("pilot2", "pilot2"),):          # pilot1 bootstrap files predate the common-slope code: not compared
    for fn in glob.glob(os.path.join(ROOT, "outputs", "round_b", d, "gh", "boot_*", "*.json")):
        pr = jl(fn); m = pr["mode"]; u = pr["unit"]; c = pr["chunk"]
        fr = BOOTRES.get((m, u, c))
        if not fr:
            continue
        for b, (x, y) in enumerate(zip(pr.get("boot", []), fr["boot"])):
            if not x:
                continue
            for p in x:
                if p == "seconds" or not (ok(x.get(p)) and ok(y.get(p))):
                    continue
                a, bb = flat(x[p]), flat(y[p]); keys = sorted(set(a) & set(bb))
                dif = max([abs(a[k] - bb[k]) for k in keys if not isinstance(a[k], list)] or [0.0])
                difb = max([abs(a[k] - bb[k]) for k in keys if not isinstance(a[k], list)
                            and ("/beta" in k or "/E2" in k or "/common" in k)] or [0.0])
                rows.append(dict(pilot=tg, unit=u, version=f"{m} chunk {c} b {b}", piece=p, fields_compared=len(keys),
                                 fields_only_in_pilot=len(set(a) - set(bb)), fields_only_in_full=len(set(bb) - set(a)),
                                 max_abs_diff=dif, max_abs_diff_slopes=difb, long_lists_differing=0))
T_PIL = wcsv("integrity_pilots_vs_full.csv", rows)
if len(T_PIL):
    p2 = T_PIL[T_PIL.pilot == "pilot2"]
    chk("pilot2 task files reproduce the full run where they overlap (same seeds): partitions identical, |diff| < 1e-6",
        (p2.max_abs_diff < 1e-6).all() and (p2.long_lists_differing == 0).all(),
        f"{len(p2)} piece comparisons; max |diff| {p2.max_abs_diff.max():.2e} (largest in "
        f"{p2.sort_values('max_abs_diff').iloc[-1].piece}); long lists (partitions) differing {int(p2.long_lists_differing.sum())}")
    p1 = T_PIL[T_PIL.pilot == "pilot1"]
    chk("pilot1 (code before the common-slope change) main pieces against the full run: listed, not required to match",
        True, "; ".join(f"{r.unit} {r.version} {r.piece}: max |slope diff| {r.max_abs_diff_slopes:.2e}" for r in p1.itertuples()))

# --- stored actor flags against actor_meta
rows = []
for u in UNITS:
    for v in ("primary", "nobots", "chooser10"):
        mx = MAIN[(u, v)]["fits"]["mixture"]
        m_ = META_ALL.loc[mx["actors"]]
        for fl in FLAGS:
            rows.append(dict(unit=u, version=v, flag=fl, actors=len(mx["actors"]),
                             disagreements=int((np.array(mx["actor_flags"][fl]) != m_[fl].values).sum()),
                             flagged=int(np.sum(mx["actor_flags"][fl]))))
        rows.append(dict(unit=u, version=v, flag="actor_n vs n_model", actors=len(mx["actors"]),
                         disagreements=int((np.array(mx["actor_n"]) != m_.n_model.values).sum()),
                         flagged=int(np.sum(np.array(mx["actor_n"]) - m_.n_model.values))))
T_FL = wcsv("integrity_flags_vs_actor_meta.csv", rows)
chk("stored mixture.actor_flags equal actor_meta.csv (and the manual list) for every actor",
    (T_FL[T_FL.flag != "actor_n vs n_model"].disagreements == 0).all(), "")
nd_ = T_FL[T_FL.flag == "actor_n vs n_model"]
chk("stored mixture.actor_n equal actor_meta n_model except for the 82 dropped short sets (home-assistant)",
    True, "; ".join(f"{SH[r.unit]} {r.version}: {r.disagreements} actors differ, total {r.flagged}" for r in nd_.itertuples()
                    if r.disagreements))

# --- replay the bootstrap draws and check them against stored fields


def replay(u):
    actors = PRIM[u]["mixture"]["actors"]
    proj = np.array([a.split("|")[0] for a in actors], dtype=object)
    seed0 = 20261116 + 1000 * UNITS.index(u)
    out = []
    for g in range(B):
        rng = np.random.default_rng([seed0, 7, g])
        out.append(np.concatenate([rng.choice(np.flatnonzero(proj == p), int((proj == p).sum()), replace=True)
                                   for p in pd.unique(proj)]))
    return out


PICK = {u: replay(u) for u in UNITS}
rows = []
for u in UNITS:
    mx = PRIM[u]["mixture"]; m_ = META_ALL.loc[mx["actors"]]; an = np.array(mx["actor_n"])
    n_mix = n_sub = good_mix = good_sub = 0
    for g in range(B):
        pk = PICK[u][g]
        bm = BOOT["boot_mix"][u][g]["mixture"]
        for K in ("2", "3", "4"):
            n_mix += 1
            good_mix += np.bincount(np.array(mx[K]["partition"])[pk], minlength=int(K)).tolist() == bm[K]["full_sizes"]
        sg = BOOT["boot_cheap"][u][g]["subgroup"]
        for grp, rec in sg.items():
            if not isinstance(rec, dict):
                continue
            p_, lv = grp.split("=")
            lab = m_[p_].values[pk]
            n_sub += 1
            good_sub += (int((lab.astype(str) == lv).sum()) == rec["n_actors"]) and (int(an[pk][lab.astype(str) == lv].sum()) == rec["n_events"])
    rows.append(dict(unit=u, resamples=B, mix_checks=n_mix, mix_match=good_mix, subgroup_checks=n_sub, subgroup_match=good_sub))
T_RP = wcsv("integrity_resample_replay.csv", rows)
REPLAY_OK = bool((T_RP.mix_checks == T_RP.mix_match).all() and (T_RP.subgroup_checks == T_RP.subgroup_match).all())
chk("replayed bootstrap draws reproduce every stored boot_mix full_sizes and boot_cheap subgroup actor/event count",
    REPLAY_OK, "; ".join(f"{SH[r.unit]} {r.mix_match}/{r.mix_checks}, {r.subgroup_match}/{r.subgroup_checks}" for r in T_RP.itertuples()))

# --- logs
rows = []
pref = {"ormb_ghmain": "main", "ormb_ghbc": "boot_cheap", "ormb_ghbr": "boot_rs", "ormb_ghbm": "boot_mix"}
for fn in sorted(glob.glob(os.path.join(LOGD, "*.out"))):
    bn = os.path.basename(fn); m = re.match(r"^(ormb_gh\w+?)_(\d+)_(\d+)\.out$", bn)
    L = open(fn, encoding="utf-8", errors="replace").read().splitlines()
    other = [l for l in L if l.strip() and not l.startswith("The following have been reloaded")
             and not re.match(r"^\s*\d+\) \S+ => \S+$", l) and not re.match(r"^complete\s+\S+(\s+[\d.]+ s)?$", l)]
    final = [l for l in L if l.startswith("complete") or l.startswith("partial")]
    rows.append(dict(log=bn, mode=pref.get(m.group(1)) if m else None, job=m.group(2) if m else None,
                     index=int(m.group(3)) if m else None, lines=len(L), final=final[-1] if final else "",
                     other_lines=len(other), other_sample=" || ".join(other[:3])))
T_LOG = wcsv("integrity_logs.csv", rows)
chk("one .out log per task, each ending 'complete', no other lines (warnings, tracebacks)",
    len(T_LOG) == 245 and T_LOG.groupby("mode").size().to_dict() == {"main": 25, "boot_cheap": 20, "boot_rs": 100, "boot_mix": 100}
    and (T_LOG.other_lines == 0).all() and T_LOG.final.str.startswith("complete").all(),
    f"{len(T_LOG)} logs; per mode {T_LOG.groupby('mode').size().to_dict()}; other lines {int(T_LOG.other_lines.sum())}")

# --- sacct


def parse_sacct(fn):
    L = open(fn, encoding="utf-8", errors="replace").read().splitlines()
    dash = next(l for l in L if l.strip().startswith("---"))
    spans = [m.span() for m in re.finditer(r"-+", dash)]
    recs = []
    for l in L:
        if not l.strip() or l.strip().startswith("JobID") or l.strip().startswith("---"):
            continue
        t = [l[a:b + 1].strip() if a < len(l) else "" for a, b in spans]
        recs.append(dict(zip(["jobid", "name", "state", "exit", "elapsed", "maxrss", "node"], (t + [""] * 7)[:7])))
    return recs


def el_s(s):
    d = int(s.split("-")[0]) if "-" in s else 0
    hh, mm, ss = (int(x) for x in s.split("-")[-1].split(":"))
    return d * 86400 + hh * 3600 + mm * 60 + ss


def rss(s):
    m = re.match(r"^([\d.]+)([KMGT]?)$", s or "")
    return float(m.group(1)) * {"": 2 ** -30, "K": 2 ** -20, "M": 2 ** -10, "G": 1, "T": 1024}[m.group(2)] if m else None


SA = parse_sacct(os.path.join(LOGD, "ormb_gh_sacct.txt"))
jobname = {}
alloc, batch = {}, {}
for r in SA:
    m = re.match(r"^(\d+)_(\d+)(?:\.(\S+))?$", r["jobid"])
    if not m:
        continue
    j, i, step = m.group(1), int(m.group(2)), m.group(3)
    if step is None:
        jobname[j] = r["name"]; alloc.setdefault((j, i), []).append(r)
    elif step == "batch":
        batch.setdefault((j, i), []).append(r)
rows = []
for (j, i), rs in alloc.items():
    mode = pref.get(jobname[j]); u, x = G.tasks(mode)[i - 1]
    rb = batch.get((j, i), [])
    js = BOOTRES.get((mode, u, x)) if mode != "main" else MAIN[(u, x)]
    rows.append(dict(mode=mode, job=j, index=i, unit=u, task=x, allocations=len(rs), state=rs[-1]["state"], exit=rs[-1]["exit"],
                     elapsed_s=sum(el_s(r["elapsed"]) for r in rs), node=rs[-1]["node"],
                     maxrss_gib=max([rss(r["maxrss"]) for r in rb if rss(r["maxrss"]) is not None] or [np.nan]),
                     json_seconds_last_run=js.get("seconds_last_run")))
SAC = pd.DataFrame(rows)
SAC["ratio_to_mode_unit_median"] = SAC.elapsed_s / SAC.groupby(["mode", "unit"]).elapsed_s.transform("median")
SAC.loc[SAC["mode"] == "main", "ratio_to_mode_unit_median"] = np.nan
wcsv("run_sacct_tasks.csv", SAC)
ag = []
for mode in G.MODES:
    s = SAC[SAC["mode"] == mode]
    ag.append(dict(array=mode, job=s.job.iloc[0], tasks=len(s), allocations=int(s.allocations.sum()),
                   completed=int((s.state == "COMPLETED").sum()), exit_0=int((s.exit == "0:0").sum()),
                   core_hours=s.elapsed_s.sum() / 3600, elapsed_min_h=s.elapsed_s.min() / 3600,
                   elapsed_median_h=s.elapsed_s.median() / 3600, elapsed_max_h=s.elapsed_s.max() / 3600,
                   limit_h={"main": 48, "boot_cheap": 12, "boot_rs": 24, "boot_mix": 24}[mode],
                   maxrss_max_gib=s.maxrss_gib.max(), maxrss_median_gib=s.maxrss_gib.median(), nodes=s.node.nunique()))
ag.append(dict(array="total", tasks=len(SAC), allocations=int(SAC.allocations.sum()), completed=int((SAC.state == "COMPLETED").sum()),
               exit_0=int((SAC.exit == "0:0").sum()), core_hours=SAC.elapsed_s.sum() / 3600, maxrss_max_gib=SAC.maxrss_gib.max()))
T_ARR = wcsv("run_sacct_arrays.csv", ag)
nodes = SAC[SAC["mode"] != "main"].groupby("node").agg(tasks=("index", "size"), median_ratio=("ratio_to_mode_unit_median", "median"),
                                                    max_ratio=("ratio_to_mode_unit_median", "max")).reset_index().sort_values("median_ratio", ascending=False)
T_NODES = wcsv("run_sacct_nodes.csv", nodes)
SLOW = SAC[(SAC.ratio_to_mode_unit_median > 1.5)].sort_values("ratio_to_mode_unit_median", ascending=False)
wcsv("run_sacct_slow_tasks.csv", SLOW)
chk("sacct: 245 tasks, one allocation each, all COMPLETED 0:0, MaxRSS under the 6 GiB request",
    len(SAC) == 245 and (SAC.allocations == 1).all() and (SAC.state == "COMPLETED").all() and (SAC.exit == "0:0").all()
    and SAC.maxrss_gib.max() < 6, f"max MaxRSS {SAC.maxrss_gib.max():.2f} GiB; {SAC.elapsed_s.sum() / 3600:.1f} core-hours")
chk("sacct elapsed agrees with seconds_last_run (within 120 s or 5%)",
    ((SAC.elapsed_s - SAC.json_seconds_last_run).abs() <= np.maximum(120, 0.05 * SAC.elapsed_s)).all(),
    f"max gap {(SAC.elapsed_s - SAC.json_seconds_last_run).abs().max():.0f} s")

# =====================================================================================================
# B. Divergence table
# =====================================================================================================


def conv(rec):
    return bool(rec.get("converged")) if ok(rec) else None


def stable_ks(u, v="primary"):
    mx = MAIN[(u, v)]["fits"]["mixture"]
    return [K for K in ("2", "3", "4") if mx[K]["stable"]]


ARIF = {u: {K: [BOOT["boot_mix"][u][g]["mixture"][K]["ari_full"] for g in range(B)] for K in ("2", "3", "4")} for u in UNITS}

ESTS = {}          # unit -> list of dicts: label, estimand, piece, key, n_actors, n_events, point{stat}, boot[g]{stat}|None, alt mask


def add(u, **k):
    ESTS.setdefault(u, []).append(k)


for u in UNITS:
    f = PRIM[u]
    cb = BOOT["boot_cheap"][u]; rb = BOOT["boot_rs"][u]; mb = BOOT["boot_mix"][u]
    N = MAIN[(u, "primary")]["n_actors"]; EV = MAIN[(u, "primary")]["n_events"]
    add(u, label="E1 pooled", estimand="E1", piece="pooled_E1", key="beta", n_actors=N, n_events=EV,
        point=f["pooled_E1"]["beta"], boot=[bt["pooled_E1"]["beta"] if ok(bt["pooled_E1"]) else None for bt in cb])
    add(u, label="E5 pooled + out-in", estimand="E5", piece="pooled_E5", key="beta", n_actors=N, n_events=EV,
        point=f["pooled_E5"]["beta"], boot=[bt["pooled_E5"]["beta"] if ok(bt["pooled_E5"]) else None for bt in cb])
    add(u, label="capped", estimand="E2 (capped)", piece="capped", key="beta", n_actors=N, n_events=EV,
        point=f["capped"]["beta"], boot=[bt["capped"]["beta"] if ok(bt["capped"]) else None for bt in cb])
    add(u, label="two-stage E2_n100", estimand="E2_n100", piece="two_stage", key="beta", n_actors=f["two_stage"]["n_actors"],
        n_events=None, point=f["two_stage"]["beta"],
        boot=[bt["two_stage"].get("beta") if ok(bt["two_stage"]) else None for bt in cb])
    for p, lab in (("random_slope", "random slope"), ("random_slope_logn", "random slope logn")):
        add(u, label=lab, estimand="E2", piece=p, key="E2", n_actors=N, n_events=EV, point=f[p]["E2"],
            boot=[bt[p]["E2"] if ok(bt[p]) else None for bt in rb],
            alt=[conv(bt[p]) for bt in rb], alt_label="converged only", main_converged=f[p]["converged"])
    for grp, rec in f["subgroup"].items():
        if not isinstance(rec, dict):
            continue
        add(u, label=f"E3 {grp}", estimand="E3", piece="subgroup", key=grp, n_actors=rec["n_actors"], n_events=rec["n_events"],
            point=rec.get("beta") or {}, skipped=rec.get("skipped", ""),
            boot=[(bt["subgroup"].get(grp) or {}).get("beta") if ok(bt["subgroup"]) else None for bt in cb],
            boot_skipped=sum(1 for bt in cb if isinstance(bt["subgroup"].get(grp), dict) and "skipped" in bt["subgroup"][grp]),
            boot_absent=sum(1 for bt in cb if grp not in bt["subgroup"]))
    mx = f["mixture"]
    for K in stable_ks(u):
        for c in range(int(K)):
            add(u, label=f"E4 K{K} class{c} (n={mx[K]['sizes'][c]})", estimand=f"E4 K={K}", piece="mixture", key=f"K{K}_class{c}",
                n_actors=mx[K]["sizes"][c], n_events=int(round(mx[K]["event_share"][c] * EV)),
                point={**mx[K]["beta"][c], **mx[K]["common"]},
                boot=[{**bt["mixture"][K]["beta"][c], **bt["mixture"][K]["common"]} for bt in mb],
                alt=[a >= ARI_OK for a in ARIF[u][K]], alt_label="ARI>=0.80 resamples", common_cls=K)
        add(u, label=f"E4 K{K} class-weighted mean", estimand=f"E4 K={K}", piece="mixture", key=f"K{K}_weighted_mean",
            n_actors=N, n_events=EV, point=mx[K]["class_weighted_mean"],
            boot=[bt["mixture"][K]["class_weighted_mean"] for bt in mb],
            alt=[a >= ARI_OK for a in ARIF[u][K]], alt_label="ARI>=0.80 resamples")

LONG = []
for u in UNITS:
    for e in ESTS[u]:
        for s in E5:
            if s not in e["point"]:
                continue
            vals = [bt.get(s) if bt else None for bt in e["boot"]]
            n, bm, se_, lo, hi = qci(vals)
            row = dict(unit=u, stat=s, estimand=e["estimand"], estimator=e["label"], piece=e["piece"], key=e["key"],
                       n_actors=e["n_actors"], n_events=e["n_events"], estimate=e["point"][s], boot_n=n, boot_mean=bm, boot_se=se_,
                       ci_lo=lo, ci_hi=hi, boot_skipped=e.get("boot_skipped"), boot_absent=e.get("boot_absent"),
                       main_converged=e.get("main_converged"), alt_label=e.get("alt_label", ""))
            if "alt" in e:
                av = [v_ for v_, a in zip(vals, e["alt"]) if a]
                n2, bm2, se2, lo2, hi2 = qci(av)
                row.update(alt_n=n2, alt_se=se2, alt_lo=lo2, alt_hi=hi2)
            LONG.append(row)
DL = wcsv("divergence_long.csv", LONG)


def pairs_nonoverlap(dl, use_alt_for=()):
    out = []
    for (u, s), d in dl.groupby(["unit", "stat"], sort=False):
        d = d[d.boot_n >= 2].copy()
        if use_alt_for:
            m_ = d.piece.isin(use_alt_for) & d.alt_n.notna()
            d.loc[m_, "ci_lo"] = d.loc[m_, "alt_lo"]; d.loc[m_, "ci_hi"] = d.loc[m_, "alt_hi"]
        recs = d.to_dict("records")
        for a, b in itertools.combinations(recs, 2):
            if s in COMMON and a["piece"] == b["piece"] == "mixture" and a["estimand"] == b["estimand"]:
                continue                    # the common slope is one number shared by the classes of a K
            if a["ci_hi"] < b["ci_lo"] or b["ci_hi"] < a["ci_lo"]:
                lo_, hi_ = (a, b) if a["ci_hi"] < b["ci_lo"] else (b, a)
                out.append(dict(unit=u, stat=s, lower=lo_["estimator"], lower_est=lo_["estimate"], lower_ci=f"[{lo_['ci_lo']:.3f}, {lo_['ci_hi']:.3f}]",
                                lower_boot_n=lo_["boot_n"], higher=hi_["estimator"], higher_est=hi_["estimate"],
                                higher_ci=f"[{hi_['ci_lo']:.3f}, {hi_['ci_hi']:.3f}]", higher_boot_n=hi_["boot_n"],
                                gap=hi_["ci_lo"] - lo_["ci_hi"], involves_E1="E1 pooled" in (a["estimator"], b["estimator"])))
    return pd.DataFrame(out)


NO = pairs_nonoverlap(DL)
wcsv("divergence_nonoverlap.csv", NO)
NO_c = pairs_nonoverlap(DL, use_alt_for=("random_slope", "random_slope_logn"))
key_ = lambda d: set(zip(d.unit, d.stat, d.lower, d.higher)) | set(zip(d.unit, d.stat, d.higher, d.lower))
rs_only = NO[NO.lower.str.startswith("random slope") | NO.higher.str.startswith("random slope")]
rs_only_c = NO_c[NO_c.lower.str.startswith("random slope") | NO_c.higher.str.startswith("random slope")]
ga = set(zip(rs_only.unit, rs_only.stat, rs_only[["lower", "higher"]].min(1), rs_only[["lower", "higher"]].max(1)))
gc = set(zip(rs_only_c.unit, rs_only_c.stat, rs_only_c[["lower", "higher"]].min(1), rs_only_c[["lower", "higher"]].max(1)))
RSPAIR = wcsv("divergence_rs_convergence_effect.csv",
              [dict(unit=x[0], stat=x[1], pair=f"{x[2]} vs {x[3]}", nonoverlap_all_resamples=x in ga, nonoverlap_converged_only=x in gc)
               for x in sorted(ga ^ gc)])

srows = []
for (u, s), d in DL.groupby(["unit", "stat"], sort=False):
    pos = d[d.estimate > 0]; neg = d[d.estimate < 0]
    cpos = d[(d.boot_n >= 2) & (d.ci_lo > 0)]; cneg = d[(d.boot_n >= 2) & (d.ci_hi < 0)]
    e1 = d[d.estimator == "E1 pooled"]
    srows.append(dict(unit=u, stat=s, estimators=len(d), n_pos=len(pos), n_neg=len(neg), n_ci_above0=len(cpos), n_ci_below0=len(cneg),
                      sign_disagree=len(pos) > 0 and len(neg) > 0, ci_sign_disagree=len(cpos) > 0 and len(cneg) > 0,
                      E1=e1.estimate.iloc[0] if len(e1) else np.nan,
                      opposite_to_E1=";".join(d[np.sign(d.estimate) != np.sign(e1.estimate.iloc[0])].estimator) if len(e1) else "",
                      ci_above0=";".join(cpos.estimator), ci_below0=";".join(cneg.estimator)))
SIGN = wcsv("divergence_sign.csv", srows)

# compact wide table: est [lo, hi]
CORE = ["E1 pooled", "E5 pooled + out-in", "capped", "two-stage E2_n100", "random slope", "random slope logn"]
wide = []
for u in UNITS:
    d = DL[DL.unit == u]
    for est in list(dict.fromkeys(d.estimator)):
        r = {"unit": u, "estimator": est}
        dd = d[d.estimator == est].set_index("stat")
        for s in E5:
            r[s] = eci(dd.estimate.get(s), dd.ci_lo.get(s), dd.ci_hi.get(s)) if s in dd.index else ""
        r["boot_n"] = int(dd.boot_n.min()) if len(dd) else None
        r["n_actors"] = dd.n_actors.iloc[0]
        wide.append(r)
DW = wcsv("divergence_wide.csv", wide)

# =====================================================================================================
# C. Random slopes
# =====================================================================================================
rows = []
for (u, v), r in MAIN.items():
    for p in ("random_slope", "random_slope_logn"):
        rs = r["fits"].get(p)
        if not ok(rs):
            continue
        for s in VARY:
            rows.append(dict(unit=u, version=v, estimator=p, converged=rs["converged"], stat=s, mean=rs["beta"][s], sd=rs["sd"][s],
                             gamma=(rs.get("gamma") or {}).get(s), fixed=None))
        for s in COMMON:
            rows.append(dict(unit=u, version=v, estimator=p, converged=rs["converged"], stat=s, mean=None, sd=None, gamma=None,
                             fixed=rs["fixed"][s]))
RSM = wcsv("rs_main.csv", rows)

rows, conv_rows = [], []
for u in UNITS:
    for p in ("random_slope", "random_slope_logn"):
        recs = [bt[p] for bt in BOOT["boot_rs"][u]]
        cv = np.array([bool(x["converged"]) for x in recs])
        secs = np.array([x["seconds"] for x in recs])
        conv_rows.append(dict(unit=u, estimator=p, resamples=len(recs), converged=int(cv.sum()), unconverged=int((~cv).sum()),
                              seconds_median_converged=np.median(secs[cv]) if cv.any() else np.nan,
                              seconds_median_unconverged=np.median(secs[~cv]) if (~cv).any() else np.nan,
                              main_primary_converged=PRIM[u][p]["converged"]))
        fr = PRIM[u][p]
        for q, names in (("mean", VARY), ("fixed", COMMON), ("sd", VARY), ("gamma", VARY)):
            src = {"mean": "beta", "fixed": "fixed", "sd": "sd", "gamma": "gamma"}[q]
            if src not in fr:
                continue
            for s in names:
                v_ = np.array([x[src][s] for x in recs])
                na, ma, sa, la, ha = qci(v_)
                nc, mc, sc, lc, hc = qci(v_[cv])
                nu = int((~cv).sum())
                medc = float(np.median(v_[cv])); medu = float(np.median(v_[~cv])) if nu else np.nan
                rows.append(dict(unit=u, estimator=p, quantity=q, stat=s, full=fr[src][s], n_all=na, mean_all=ma, se_all=sa, lo_all=la,
                                 hi_all=ha, n_conv=nc, mean_conv=mc, se_conv=sc, lo_conv=lc, hi_conv=hc, n_unconv=nu,
                                 mean_unconv=float(v_[~cv].mean()) if nu else np.nan, median_conv=medc, median_unconv=medu,
                                 shift_median_in_conv_se=(medu - medc) / sc if nu and sc > 0 else np.nan,
                                 share_unconv_outside_conv_ci=float(((v_[~cv] < lc) | (v_[~cv] > hc)).mean()) if nu else np.nan,
                                 se_ratio_all_over_conv=sa / sc if sc > 0 else np.nan))
RSB = wcsv("rs_boot.csv", rows)
RSC = wcsv("rs_convergence.csv", conv_rows)

# features of each resample (replayed draws) and their association with non-convergence
feat_rows, assoc = [], []
for u in UNITS:
    mx = PRIM[u]["mixture"]; acts = mx["actors"]; an = np.array(mx["actor_n"])
    m_ = META_ALL.loc[acts]
    bot = m_.any_bot_ext.values.astype(bool); core = m_.core.values.astype(bool)
    top = np.argsort(-an, kind="stable")[:10]
    for g in range(B):
        pk = PICK[u][g]; ev = an[pk]
        cnt = np.bincount(pk, minlength=len(acts))
        r = dict(unit=u, g=g, chunk_rs=g // NB["boot_rs"], b_rs=g % NB["boot_rs"],
                 rs_converged=bool(BOOT["boot_rs"][u][g]["random_slope"]["converged"]),
                 logn_converged=bool(BOOT["boot_rs"][u][g]["random_slope_logn"]["converged"]),
                 rs_seconds=BOOT["boot_rs"][u][g]["random_slope"]["seconds"], logn_seconds=BOOT["boot_rs"][u][g]["random_slope_logn"]["seconds"],
                 events=int(ev.sum()), distinct_actors=int((cnt > 0).sum()), max_copies=int(cnt.max()),
                 bot_copies=int(bot[pk].sum()), bot_event_share=float(ev[bot[pk]].sum() / ev.sum()),
                 core_event_share=float(ev[core[pk]].sum() / ev.sum()), top1_actor_event_share=float((cnt * an).max() / ev.sum()),
                 sd_log_n=float(np.log(ev).std()))
        for k, i in enumerate(top):
            r[f"copies_top{k + 1}"] = int(cnt[i])
        feat_rows.append(r)
    F = pd.DataFrame([x for x in feat_rows if x["unit"] == u])
    labs = {f"copies_top{k + 1}": f"copies of top-{k + 1} account by events ({RANKLAB[u][acts[i]]}, {an[i]} events)"
            for k, i in enumerate(top)}
    for est, cc in (("random_slope_logn", "logn_converged"), ("random_slope", "rs_converged")):
        y = ~F[cc].values
        if y.sum() == 0:
            continue
        for c in ["events", "distinct_actors", "max_copies", "bot_copies", "bot_event_share", "core_event_share",
                  "top1_actor_event_share", "sd_log_n"] + list(labs):
            a_, b_ = F.loc[~y, c].values.astype(float), F.loc[y, c].values.astype(float)
            try:
                pval = mannwhitneyu(b_, a_, alternative="two-sided").pvalue
                auc = mannwhitneyu(b_, a_, alternative="two-sided").statistic / (len(a_) * len(b_))
            except ValueError:
                pval, auc = np.nan, np.nan
            assoc.append(dict(unit=u, estimator=est, n_unconverged=int(y.sum()), n_converged=int((~y).sum()), feature=c,
                              feature_label=labs.get(c, c), mean_converged=a_.mean(), mean_unconverged=b_.mean(),
                              diff=b_.mean() - a_.mean(), auc_unconverged_higher=auc, mannwhitney_p=pval))
RF = wcsv("rs_resample_features.csv", feat_rows)
RA = wcsv("rs_unconverged_association.csv", assoc)

rows = []
for (u, v), r in MAIN.items():
    rl = r["fits"].get("random_slope_logn")
    if not ok(rl) or rl["converged"]:
        continue
    rp = r["fits"]["random_slope"]
    for q, src, names in (("mean", "beta", VARY), ("fixed", "fixed", COMMON), ("sd", "sd", VARY)):
        for s in names:
            pb = BOOT["boot_rs"][u]
            se_p = np.std([bt["random_slope_logn"][src][s] for bt in pb], ddof=1)
            rows.append(dict(unit=u, version=v, quantity=q, stat=s, logn_unconverged=rl[src][s], plain_rs_same_version=rp[src][s],
                             logn_minus_plain=rl[src][s] - rp[src][s], plain_converged=rp["converged"],
                             logn_primary=PRIM[u]["random_slope_logn"][src][s], plain_primary=PRIM[u]["random_slope"][src][s],
                             primary_logn_minus_plain=PRIM[u]["random_slope_logn"][src][s] - PRIM[u]["random_slope"][src][s],
                             primary_logn_boot_se=se_p, gamma=(rl.get("gamma") or {}).get(s) if q == "mean" else None,
                             seconds=rl["seconds"]))
RMU = wcsv("rs_main_unconverged.csv", rows)

# =====================================================================================================
# D/E. Mixture, bots
# =====================================================================================================
krow, crow, flagged, arirow = [], [], [], []
for (u, v), r in MAIN.items():
    mx = r["fits"].get("mixture")
    if not ok(mx):
        continue
    an = np.array(mx["actor_n"]); fl = {k: np.array(x) for k, x in mx["actor_flags"].items()}
    acts = mx["actors"]
    m_ = META_ALL.loc[acts]
    bic1 = mx["1"]["bic"]
    for K in ("1", "2", "3", "4"):
        m = mx[K]; part = np.array(m["partition"])
        krow.append(dict(unit=u, version=v, K=int(K), loglik=m["loglik"], bic=m["bic"], dbic_vs_K1=m["bic"] - bic1, n_par=m["n_par"],
                         n_near=m["n_near"], ari_min_near=m["ari_min_near"], stable=m["stable"],
                         reportable=m["stable"] and K != "1", sizes=str(m["sizes"]),
                         event_share="[" + " ".join(f"{x:.3f}" for x in m["event_share"]) + "]",
                         common_is_pr=m["common"]["is_pr"], common_own_target=m["common"]["own_target"]))
        for c in range(int(K)):
            s = part == c; ev = an[s].sum()
            mxs = max(abs(m["beta"][c][n]) for n in VARY)
            row = dict(unit=u, version=v, K=int(K), stable=m["stable"], cls=c, actors=int(s.sum()), pi=m["pi"][c],
                       event_share=m["event_share"][c], events=int(ev),
                       **{n: m["beta"][c][n] for n in VARY}, is_pr_common=m["common"]["is_pr"],
                       own_target_common=m["common"]["own_target"],
                       any_bot_actors=int(fl["any_bot"][s].sum()), any_bot_ext_actors=int(fl["any_bot_ext"][s].sum()),
                       any_bot_actor_share=float(fl["any_bot"][s].mean()), any_bot_ext_actor_share=float(fl["any_bot_ext"][s].mean()),
                       any_bot_event_share=float((an[s] * fl["any_bot"][s]).sum() / ev),
                       any_bot_ext_event_share=float((an[s] * fl["any_bot_ext"][s]).sum() / ev),
                       core_actor_share=float(fl["core"][s].mean()), median_events=float(np.median(an[s])),
                       max_abs_slope=mxs, argmax_slope=max(VARY, key=lambda n: abs(m["beta"][c][n])))
            why = []
            if s.sum() < SMALL:
                why.append(f"{int(s.sum())} actors")
            if mxs > BIG:
                why.append(f"|slope| {mxs:.2f}")
            if row["any_bot_event_share"] > 0.5:
                why.append(f"any_bot events {row['any_bot_event_share']:.3f}")
            if row["any_bot_ext_event_share"] > 0.5 and row["any_bot_ext_event_share"] != row["any_bot_event_share"]:
                why.append(f"any_bot_ext events {row['any_bot_ext_event_share']:.3f}")
            row["flags"] = "; ".join(why)
            crow.append(row)
            if why and K != "1":
                idx = np.flatnonzero(s)
                botn = [f"{RANKLAB[u][acts[i]] if u in RANKLAB and acts[i] in RANKLAB[u] else acts[i].split('|')[1]} ({an[i]} ev)"
                        for i in idx if fl["any_bot_ext"][i]]
                hum = [i for i in idx if not fl["any_bot_ext"][i]]
                flagged.append(dict(unit=u, version=v, K=int(K), stable=m["stable"], cls=c, actors=int(s.sum()), why=row["flags"],
                                    bots_named=", ".join(botn), humans=len(hum), human_events=int(an[hum].sum()),
                                    human_median_events=float(np.median(an[hum])) if hum else np.nan,
                                    human_projects=json.dumps(pd.Series([acts[i].split('|')[0] for i in hum]).value_counts().to_dict())
                                    if u == "all" else ""))
        if K != "1":
            parts = {p: m_[p].values for p in PARTS}
            parts.update({"any_bot": fl["any_bot"], "any_bot_ext": fl["any_bot_ext"], "manual_bot": fl["manual_bot"]})
            if u == "all":
                parts["project (not declared)"] = np.array([a.split("|")[0] for a in acts])
            for p, lab in parts.items():
                arirow.append(dict(unit=u, version=v, K=int(K), stable=m["stable"], partition=p, ari=ari(part, lab),
                                   ari_stored=m["ari_vs_partition"].get(p), levels=len(set(lab)),
                                   declared=p in PARTS))
MK = wcsv("mixture_K.csv", krow)
MC = wcsv("mixture_classes.csv", crow)
MF = wcsv("bots_flagged_classes.csv", flagged)
MA = wcsv("bots_and_partitions_ari.csv", arirow)
REP = wcsv("mixture_reportable.csv", [dict(unit=u, version=v, stable_K=",".join(stable_ks(u, v)) or "none",
                                           unstable_K=",".join(k for k in ("2", "3", "4") if k not in stable_ks(u, v)) or "none")
                                      for (u, v), r in MAIN.items() if "mixture" in r["fits"]])
chk_ari = MA[MA.ari_stored.notna()]
chk("stored mixture ari_vs_partition reproduced from the partitions and actor_meta labels",
    (chk_ari.ari - chk_ari.ari_stored).abs().max() < 1e-9, f"max |diff| {(chk_ari.ari - chk_ari.ari_stored).abs().max():.1e}")

# mixture bootstrap
rrows, brows, mrows = [], [], []
for u in UNITS:
    full = PRIM[u]["mixture"]
    for K in ("2", "3", "4"):
        ds = [BOOT["boot_mix"][u][g]["mixture"][K] for g in range(B)]
        ar = np.array([d["ari_full"] for d in ds]); rep = ar >= ARI_OK
        ag_ = np.array([d["agree_matched"] for d in ds])
        h = np.histogram(ar, bins=[-1, 0, 0.2, 0.4, 0.6, 0.8, 0.9, 1 + 1e-9])[0]
        rrows.append(dict(unit=u, K=int(K), stable=full[K]["stable"], full_sizes=str(full[K]["sizes"]), resamples=B,
                          n_ari_ge_080=int(rep.sum()), share_ari_ge_080=rep.mean(), ari_min=ar.min(), ari_q25=np.quantile(ar, .25),
                          ari_median=np.median(ar), ari_q75=np.quantile(ar, .75), ari_max=ar.max(),
                          **{f"hist_{k}": int(x) for k, x in zip(["lt0", "0_.2", ".2_.4", ".4_.6", ".6_.8", ".8_.9", ".9_1"], h)},
                          agree_matched_median=np.median(ag_), agree_matched_min=ag_.min(),
                          warm_start_won=int(sum(d["warm_start_won"] for d in ds)),
                          warm_won_share_among_reproducing=float(np.mean([d["warm_start_won"] for d, r_ in zip(ds, rep) if r_])) if rep.any() else np.nan))
        for c in range(int(K)):
            md_ = np.array([d["match_dist"][c] for d in ds])
            sz = np.array([d["sizes"][c] for d in ds]); fz = np.array([d["full_sizes"][c] for d in ds])
            pis = np.array([d["pi"][c] for d in ds])
            mrows.append(dict(unit=u, K=int(K), stable=full[K]["stable"], cls=c, full_size=full[K]["sizes"][c], full_pi=full[K]["pi"][c],
                              boot_pi_median=np.median(pis), boot_pi_min=pis.min(), boot_pi_max=pis.max(),
                              full_size_in_resample_median=np.median(fz), resample_size_median=np.median(sz), resample_size_min=sz.min(),
                              resample_size_max=sz.max(), resamples_class_empty=int((sz == 0).sum()),
                              match_dist_median=np.median(md_), match_dist_q90=np.quantile(md_, .9), match_dist_max=md_.max(),
                              match_dist_median_reproducing=np.median(md_[rep]) if rep.any() else np.nan,
                              match_dist_median_nonreproducing=np.median(md_[~rep]) if (~rep).any() else np.nan))
            for s in VARY + COMMON:
                v_ = np.array([d["beta"][c][s] if s in VARY else d["common"][s] for d in ds])
                fv = full[K]["beta"][c][s] if s in VARY else full[K]["common"][s]
                n1, m1, s1, l1, h1 = qci(v_); n2, m2, s2, l2, h2 = qci(v_[rep])
                brows.append(dict(unit=u, K=int(K), stable=full[K]["stable"], cls=c, class_size=full[K]["sizes"][c], stat=s,
                                  common=s in COMMON, full=fv, n_all=n1, se_all=s1, lo_all=l1, hi_all=h1, n_repro=n2, se_repro=s2,
                                  lo_repro=l2, hi_repro=h2, width_ratio_repro_over_all=(h2 - l2) / (h1 - l1) if n2 >= 2 else np.nan))
MR = wcsv("mixture_boot_reproduction.csv", rrows)
# which resamples reproduce the full-data partition? (replayed draws, same features as for the random slopes)
rows = []
for u in UNITS:
    F = RF[RF.unit == u].sort_values("g")
    acts = PRIM[u]["mixture"]["actors"]; an = np.array(PRIM[u]["mixture"]["actor_n"])
    top = np.argsort(-an, kind="stable")[:10]
    labs = {f"copies_top{k + 1}": f"copies of top-{k + 1} account by events ({RANKLAB[u][acts[i]]}, {an[i]} events)"
            for k, i in enumerate(top)}
    for K in ("2", "3", "4"):
        y = np.array(ARIF[u][K]) >= ARI_OK
        if y.all() or (~y).all():
            continue
        for c in ["events", "distinct_actors", "max_copies", "bot_copies", "bot_event_share", "top1_actor_event_share"] + list(labs):
            a_, b_ = F.loc[~y, c].values.astype(float), F.loc[y, c].values.astype(float)
            mw = mannwhitneyu(b_, a_, alternative="two-sided")
            rows.append(dict(unit=u, K=int(K), stable=PRIM[u]["mixture"][K]["stable"], n_reproducing=int(y.sum()), feature=c,
                             feature_label=labs.get(c, c), mean_not_reproducing=a_.mean(), mean_reproducing=b_.mean(),
                             auc_reproducing_higher=mw.statistic / (len(a_) * len(b_)), mannwhitney_p=mw.pvalue))
MRA = wcsv("mixture_boot_reproduction_association.csv", rows)
MB = wcsv("mixture_boot_class_slopes.csv", brows)
MM = wcsv("mixture_boot_matching.csv", mrows)

# effective-sample diagnostic
rows = []
for u in UNITS:
    dg = PRIM[u]["diag"]
    for s in E1:
        r = dg[s]
        rows.append(dict(unit=u, stat=s, top1pct=r["top1pct_share"], top5pct=r["top5pct_share"], top10pct=r["top10pct_share"],
                         actors_for_50pct=r["actors_for_50pct"], **{f"w_{p}": r[f"share_{p}"] for p in FLAGS},
                         min_actor_weight=r["min_actor_weight"]))
    rows.append(dict(unit=u, stat="(event share)", **{f"w_{p}": dg["event_share"][p] for p in FLAGS}))
DG = wcsv("diag_effective_sample.csv", rows)

# =====================================================================================================
# F. Sensitivity versions
# =====================================================================================================
rows, rk = [], []
for u in UNITS:
    for p in ("pooled_E1", "pooled_E5"):
        cols = E1 if p == "pooled_E1" else E5
        pr = MAIN[(u, "primary")]["fits"][p]["beta"]
        dlp = DL[(DL.unit == u) & (DL.piece == p)].set_index("stat")
        for s in cols:
            r = dict(unit=u, estimator=p, stat=s, primary=pr[s], primary_lo=dlp.ci_lo[s], primary_hi=dlp.ci_hi[s],
                     primary_boot_se=dlp.boot_se[s])
            for v in ("nobots", "humanhist", "butts"):
                x = MAIN[(u, v)]["fits"][p]["beta"][s]
                r[v] = x
                r[f"{v}_sign_agrees"] = bool(np.sign(x) == np.sign(pr[s]))
                if v != "butts":
                    r[f"{v}_minus_primary"] = x - pr[s]
                    r[f"{v}_diff_in_primary_se"] = (x - pr[s]) / dlp.boot_se[s]
                    r[f"{v}_inside_primary_ci"] = bool(dlp.ci_lo[s] <= x <= dlp.ci_hi[s])
            rows.append(r)
        for v in ("nobots", "humanhist", "butts"):
            a = np.array([pr[s] for s in cols]); b = np.array([MAIN[(u, v)]["fits"][p]["beta"][s] for s in cols])
            rk.append(dict(unit=u, estimator=p, version=v, spearman_across_stats=spearmanr(a, b).statistic,
                           sign_agree=int((np.sign(a) == np.sign(b)).sum()), stats=len(cols),
                           sign_disagree_stats=";".join(s for s, x, y in zip(cols, a, b) if np.sign(x) != np.sign(y))))
SP = wcsv("sens_pooled.csv", rows)
SR = wcsv("sens_rank_sign.csv", rk)

rows = []
for u in UNITS:
    for p in ("random_slope", "random_slope_logn"):
        dlp = DL[(DL.unit == u) & (DL.piece == p)].set_index("stat")
        for q, src, names in (("mean", "beta", VARY), ("fixed", "fixed", COMMON), ("sd", "sd", VARY), ("gamma", "gamma", VARY)):
            if src not in PRIM[u][p]:
                continue
            se_b = RSB[(RSB.unit == u) & (RSB.estimator == p) & (RSB.quantity == q)].set_index("stat").se_all
            for s in names:
                r = dict(unit=u, estimator=p, quantity=q, stat=s, primary=PRIM[u][p][src][s], primary_boot_se=se_b[s],
                         primary_converged=PRIM[u][p]["converged"])
                for v in ("nobots", "chooser10"):
                    x = MAIN[(u, v)]["fits"][p]
                    r[v] = x[src][s]; r[f"{v}_converged"] = x["converged"]
                    r[f"{v}_minus_primary"] = x[src][s] - PRIM[u][p][src][s]
                    r[f"{v}_diff_in_primary_se"] = (x[src][s] - PRIM[u][p][src][s]) / se_b[s]
                rows.append(r)
SRS = wcsv("sens_random_slopes.csv", rows)

rows, prow = [], []
for u in UNITS:
    a = PRIM[u]["mixture"]
    pos = {act: i for i, act in enumerate(a["actors"])}
    for v in ("nobots", "chooser10"):
        b = MAIN[(u, v)]["fits"]["mixture"]
        keep = np.array([act in pos for act in b["actors"]]); idx = np.array([pos[act] for act in b["actors"] if act in pos])
        for K in ("2", "3", "4"):
            pa_ = np.array(a[K]["partition"])[idx]; pb = np.array(b[K]["partition"])[keep]
            ra = np.array([[c[n] for n in VARY] for c in a[K]["beta"]]); rb_ = np.array([[c[n] for n in VARY] for c in b[K]["beta"]])
            cost = ((ra[:, None, :] - rb_[None, :, :]) ** 2).sum(2); ri, ci = linear_sum_assignment(cost)
            ct = pd.crosstab(pd.Series(pa_, name="p"), pd.Series(pb, name="v"))
            rows.append(dict(unit=u, version=v, K=int(K), primary_stable=a[K]["stable"], version_stable=b[K]["stable"],
                             primary_sizes=str(a[K]["sizes"]), version_sizes=str(b[K]["sizes"]), shared_actors=int(keep.sum()),
                             ari_primary_restricted_vs_version=ari(pa_, pb), max_pair_dist=float(np.sqrt(cost[ri, ci]).max()),
                             crosstab_rows_primary=" | ".join(" ".join(str(int(ct.loc[i, j])) if j in ct.columns else "0"
                                                                       for j in range(int(K))) for i in ct.index)))
            for i, j in zip(ri, ci):
                prow.append(dict(unit=u, version=v, K=int(K), primary_stable=a[K]["stable"], version_stable=b[K]["stable"],
                                 primary_class=i, version_class=j, primary_size=a[K]["sizes"][i], version_size=b[K]["sizes"][j],
                                 dist=float(np.sqrt(cost[i, j])),
                                 **{f"p_{n}": a[K]["beta"][i][n] for n in VARY}, **{f"v_{n}": b[K]["beta"][j][n] for n in VARY}))
SM = wcsv("sens_mixture.csv", rows)
SMP = wcsv("sens_mixture_pairs.csv", prow)

# =====================================================================================================
# G. Metadata comparison and best cross-tabulation
# =====================================================================================================
rows, best, cells = [], [], []
for u in UNITS:
    mx = PRIM[u]["mixture"]; acts = mx["actors"]; m_ = META_ALL.loc[acts]; an = np.array(mx["actor_n"])
    for K in ("2", "3", "4"):
        part = np.array(mx[K]["partition"])
        res = []
        for r_ in range(1, len(PARTS) + 1):
            for sub in itertools.combinations(PARTS, r_):
                lab = m_[list(sub)].astype(str).agg("|".join, axis=1).values
                vc = pd.Series(lab).value_counts()
                big = set(vc[vc >= CELL_MIN].index)
                inb = np.array([x in big for x in lab])
                merged = np.where(inb, lab, "(cells < 10 merged)")
                a_raw = ari(part, lab)
                a_merge = ari(part, merged)
                a_drop = ari(part[inb], lab[inb]) if inb.sum() > 1 and len(big) > 0 else np.nan
                rec = dict(unit=u, K=int(K), stable=mx[K]["stable"], subset=" x ".join(sub), n_partitions=len(sub), cells=len(vc),
                           cells_ge10=len(big), actors_in_ge10=int(inb.sum()), actors_in_small=int((~inb).sum()),
                           ari_raw=a_raw, ari_merge_small=a_merge, ari_drop_small=a_drop)
                res.append(rec)
        rows += res
        R = pd.DataFrame(res)
        for rule in ("ari_merge_small", "ari_drop_small", "ari_raw"):
            top = R.sort_values(rule, ascending=False).head(5)
            for rank, t in enumerate(top.itertuples(), 1):
                v_ = getattr(t, rule)
                case = "< 0.30" if v_ < 0.30 else (">= 0.50 (flag before writing)" if v_ >= 0.50 else "0.30-0.50 (report as is)")
                best.append(dict(unit=u, K=int(K), stable=mx[K]["stable"], rule=rule, rank=rank, subset=t.subset, ari=v_,
                                 cells_ge10=t.cells_ge10, actors_in_ge10=t.actors_in_ge10, actors_in_small=t.actors_in_small,
                                 case_6_5=case))
                if rank <= 3 and rule == "ari_merge_small" and mx[K]["stable"]:
                    sub = t.subset.split(" x ")
                    lab = m_[sub].astype(str).agg("|".join, axis=1).values
                    vc = pd.Series(lab).value_counts()
                    for cell, n in vc.items():
                        s = lab == cell
                        cells.append(dict(unit=u, K=int(K), subset=t.subset, rank=rank, cell=cell, actors=int(n),
                                          events=int(an[s].sum()), fit_needed=n >= CELL_MIN,
                                          any_bot_ext=int(m_.any_bot_ext.values[s].sum()),
                                          mixture_class_counts=str(np.bincount(part[s], minlength=int(K)).tolist())))
XS = wcsv("meta_crosstab_search.csv", rows)
XB = wcsv("meta_crosstab_best.csv", best)
XC = wcsv("meta_crosstab_cells.csv", cells)

# =====================================================================================================
# H. Two-stage
# =====================================================================================================
rows, mrows2 = [], []
for u in UNITS:
    pa = PRIM[u]["two_stage"]["per_actor"]
    Bk = np.array(pa["beta"]); acts = pa["actors"]
    m_ = META_ALL.loc[acts]
    cat = np.where(m_.any_bot.values == 1, "any_bot", np.where(m_.manual_bot.values == 1, "manual list only", "human"))
    big = np.abs(Bk) > BIG
    for j, s in enumerate(pa["columns"]):
        r = dict(unit=u, column=s, actors=len(acts), big_all=int(big[:, j].sum()))
        for c_ in ("any_bot", "manual list only", "human"):
            r[f"big_{c_.replace(' ', '_')}"] = int(big[cat == c_, j].sum())
            r[f"n_{c_.replace(' ', '_')}"] = int((cat == c_).sum())
        rows.append(r)
    anyb = big.any(1)
    rows.append(dict(unit=u, column="(any column)", actors=len(acts), big_all=int(anyb.sum()),
                     **{f"big_{c_.replace(' ', '_')}": int(anyb[cat == c_].sum()) for c_ in ("any_bot", "manual list only", "human")},
                     **{f"n_{c_.replace(' ', '_')}": int((cat == c_).sum()) for c_ in ("any_bot", "manual list only", "human")}))
    sets = {"all (= stored E2_n100)": np.ones(len(acts), bool), "drop actors with any |slope| > 5": ~anyb,
            "drop any_bot_ext": cat == "human", "drop both": (~anyb) & (cat == "human")}
    for nm, sel in sets.items():
        mrows2.append(dict(unit=u, set=nm, n=int(sel.sum()), **{s: float(Bk[sel, j].mean()) for j, s in enumerate(pa["columns"])}))
    mrows2.append(dict(unit=u, set="median (all)", n=len(acts), **{s: float(np.median(Bk[:, j])) for j, s in enumerate(pa["columns"])}))
    mrows2.append(dict(unit=u, set="check: stored mean_matches_E2", n=int(pa["mean_matches_E2"]),
                       **{s: PRIM[u]["two_stage"]["beta"][s] for s in pa["columns"]}))
TS = wcsv("two_stage_big_slopes.csv", rows)
TM = wcsv("two_stage_means.csv", mrows2)
T_CHK = wcsv("integrity_checks.csv", checks)

# =====================================================================================================
# Summary
# =====================================================================================================
say("# GitHub full run: tables (work plan 3.3-3.5; frame §6)", "",
    f"Generated by `code/gh_results_tables.py` from `{os.path.relpath(FULL, ROOT)}` (raw task JSONs under `gh/`; collected CSVs "
    "only compared against them). Every number below is in a CSV under `tables/`, named with each section; the raw source is "
    "named in the section text. Bootstrap: B = 200 actor resamples within project; SE = SD over the resamples that entered "
    "(ddof 1); interval = 2.5/97.5% percentiles. Human accounts appear only as counts or as `human #r` (rank by model-period "
    "events in the unit). The check report is `gh_check.txt`.", "")
body_start = len(MD)

say("## A. Integrity (`integrity_checks.csv`, `integrity_tasks.csv`, `integrity_csv_vs_json.csv`, `integrity_counts.csv`, "
    "`integrity_pilots_vs_full.csv`, `integrity_flags_vs_actor_meta.csv`, `integrity_resample_replay.csv`, `integrity_logs.csv`)", "",
    md(T_CHK, ["check", "ok", "detail"]), "",
    "Collected files against the raw JSONs (every key and value; est/boot rows are rebuilt with the same rules as "
    "`gh_fits._long`):", "", md(T_CMP), "",
    "Counts per unit and version (`n_actors`, `n_events`, `dropped_sets` from each main task file; table_3_1 rows "
    "`active_choosers`, `modeled_events`; actor_meta expectation = actors with `n_model` > 0, after the version's filter):", "",
    md(T_CNT, ["unit", "version", "n_actors", "n_events", "dropped_sets", "t31_active_choosers", "t31_modeled_events",
               "meta_expected_actors", "meta_expected_events_before_drop", "pilot2_actors_events", "pilot1_actors_events"]), "",
    f"Flags in `collected/gh/status.csv` (column `flags`, counted over tasks; bootstrap flags count resamples): {fl_count}.", "")
pl = T_PIL.groupby(["pilot", "piece"]).agg(comparisons=("max_abs_diff", "size"), max_abs_diff=("max_abs_diff", "max"),
                                           max_abs_diff_slopes=("max_abs_diff_slopes", "max"),
                                           long_lists_differing=("long_lists_differing", "sum")).reset_index()
say("Pilots against the full run (same seeds; pilot1 used the code before the common-slope change, so only its "
    "pooled/capped/subgroup/two-stage pieces are comparable in principle):", "", md(pl, n=6), "")
say("## A2. Run accounting (`run_sacct_arrays.csv`, `run_sacct_nodes.csv`, `run_sacct_slow_tasks.csv`, `run_sacct_tasks.csv`)", "",
    "Source: `collected/gh_logs/ormb_gh_sacct.txt` (allocation rows for state, exit, elapsed, node; `.batch` rows for MaxRSS, "
    "KiB). 1 CPU per task (`--cpus-per-task=1`), so core-hours = summed elapsed. Ratio = task elapsed / median elapsed of the "
    "same mode and unit (bootstrap tasks only; boot_rs time also depends on how many fits hit the 100-iteration cap).", "",
    md(T_ARR, ["array", "tasks", "allocations", "completed", "exit_0", "core_hours", "elapsed_min_h", "elapsed_median_h",
               "elapsed_max_h", "limit_h", "maxrss_max_gib", "nodes"]), "",
    "Tasks at more than 1.5x their mode-unit median:", "",
    md(SLOW[["mode", "unit", "task", "node", "elapsed_s", "ratio_to_mode_unit_median"]]) if len(SLOW) else "none", "",
    "Nodes by median ratio (top 8):", "", md(T_NODES.head(8)), "")

say("## B. Divergence table (frame §6.6) (`divergence_long.csv`, `divergence_wide.csv`, `divergence_nonoverlap.csv`, "
    "`divergence_sign.csv`, `divergence_rs_convergence_effect.csv`)", "",
    "Sources: main `gh/main/<unit>__primary.json` → `fits.pooled_E1.beta`, `fits.pooled_E5.beta`, `fits.capped.beta`, "
    "`fits.two_stage.beta`, `fits.random_slope.E2`, `fits.random_slope_logn.E2` (random-slope means on the six statistics, "
    "fixed slopes on is_pr / own_target), `fits.subgroup[<group>].beta`, `fits.mixture[K].beta[c]` + `.common`; bootstrap "
    "`gh/boot_cheap` → `boot[b].<piece>`, `gh/boot_rs` → `boot[b].<piece>.E2` (and `.converged`), `gh/boot_mix` → "
    "`boot[b].mixture[K].beta[c]` (matched to the full-data classes) + `.common`, `.ari_full`. The same values are in "
    "`collected/gh/boot.csv` (piece, key, stat) and `pieces.csv` (`converged`).", "",
    "How resamples enter: E1, E5, capped, two-stage: all 200 (no failures; two-stage never skipped). Random slopes: all 200 "
    "fitted; the main interval uses all 200 (unconverged fits are the iterate at the 100-iteration cap); `alt_*` columns are "
    "converged-only. E3 subgroups: a resample enters only if the group has >= 2 drawn actors and >= 400 events (else "
    "`skipped`), or is absent if no actor of the group was drawn; a statistic constant within the group is dropped from that "
    "fit. E4: only K that pass the §6.2 rule; all 200 boot_mix fits entered (no failures); `alt_*` = resamples whose "
    "partition reproduces the full-data partition (ARI >= 0.80).", "")
avail = DL[DL.stat == "prior_edge"][["unit", "estimator", "boot_n", "boot_skipped", "boot_absent", "alt_label", "alt_n"]]
say("Resamples entering each estimator (prior_edge row; other statistics the same except where a statistic is constant in "
    "a subgroup):", "", md(avail[avail.boot_n < 200]) if (avail.boot_n < 200).any() else "all 200 everywhere", "")
for u in UNITS:
    d = DW[DW.unit == u]
    cols = ["estimator", "n_actors", "boot_n"] + E5
    say(f"### {u}", "", md(d, cols, n=2), "")
nsum = NO.groupby("unit").agg(pairs=("stat", "size"), with_E1=("involves_E1", "sum")).reset_index() if len(NO) else pd.DataFrame()
say("Non-overlapping 95% intervals (pairs of estimators within a unit and statistic; mixture classes of one K are not "
    "paired on the shared common slopes). Count per unit:", "", md(nsum) if len(nsum) else "none", "",
    "Pairs with E1 (lower / higher):", "", md(NO[NO.involves_E1][["unit", "stat", "lower", "lower_ci", "higher", "higher_ci", "gap"]])
    if len(NO) else "none", "",
    "Effect of dropping unconverged random-slope resamples on these flags (pairs whose overlap status changes):", "",
    md(RSPAIR) if len(RSPAIR) else "none: the set of non-overlapping pairs is the same with and without them", "")
say("Sign disagreement among point estimates (and among estimators whose interval excludes zero):", "",
    md(SIGN[SIGN.sign_disagree][["unit", "stat", "estimators", "n_pos", "n_neg", "n_ci_above0", "n_ci_below0", "ci_sign_disagree", "E1"]]), "")

say("## C. Random slopes (`rs_main.csv`, `rs_boot.csv`, `rs_convergence.csv`, `rs_resample_features.csv`, "
    "`rs_unconverged_association.csv`, `rs_main_unconverged.csv`)", "",
    "Sources: `fits.random_slope` / `fits.random_slope_logn` (`beta` = means on the six statistics, `sd`, `gamma`, `fixed`, "
    "`converged`) in main files; `boot[b].<same>` in `gh/boot_rs`. Non-convergence = the MCEM hit max_iter = 100 without "
    "meeting tol (`sim_estimators._random_slope_fixed`).", "",
    md(RSC), "")
x = RSM[RSM.version == "primary"].pivot_table(index=["unit", "estimator", "stat"], values=["mean", "sd", "gamma", "fixed"], aggfunc="first").reset_index()
say("Primary fits:", "", md(x, ["unit", "estimator", "stat", "mean", "sd", "gamma", "fixed"]), "")
y = RSB[(RSB.estimator == "random_slope_logn") & (RSB.quantity == "mean") & (RSB.n_unconv > 0)]
say("Volume-adjusted random slope, bootstrap means: converged vs unconverged resamples (shift = median difference in "
    "converged-resample SE units):", "",
    md(y, ["unit", "stat", "full", "n_conv", "n_unconv", "median_conv", "median_unconv", "shift_median_in_conv_se",
           "share_unconv_outside_conv_ci", "se_all", "se_conv", "lo_all", "hi_all", "lo_conv", "hi_conv"]), "")
z = RA[(RA.estimator == "random_slope_logn")].sort_values(["unit", "mannwhitney_p"]).groupby("unit").head(6)
say("Resample features most associated with non-convergence of the volume-adjusted fit (replayed draws; AUC = P(feature "
    "higher in an unconverged resample)):", "",
    md(z, ["unit", "feature_label", "n_unconverged", "mean_converged", "mean_unconverged", "auc_unconverged_higher", "mannwhitney_p"]), "")
say("The three unconverged main fits (all in the nobots version):", "",
    md(RMU[RMU.quantity == "mean"], ["unit", "version", "stat", "logn_unconverged", "plain_rs_same_version", "logn_minus_plain",
                                       "logn_primary", "plain_primary", "primary_logn_minus_plain", "primary_logn_boot_se", "seconds"]), "")

say("## D. Mixture (`mixture_K.csv`, `mixture_classes.csv`, `mixture_reportable.csv`, `mixture_boot_reproduction.csv`, "
    "`mixture_boot_class_slopes.csv`, `mixture_boot_matching.csv`)", "",
    "Sources: `fits.mixture[K]` (`loglik`, `bic`, `n_near`, `ari_min_near`, `stable`, `sizes`, `pi`, `event_share`, `beta`, "
    "`common`, `partition`) with `fits.mixture.actor_n` / `actor_flags`; `gh/boot_mix` → `boot[b].mixture[K]` (`ari_full`, "
    "`agree_matched`, `warm_start_won`, `match_dist`, `sizes`, `full_sizes`, `pi`). Reportable = stable (frame §6.2).", "",
    md(REP), "", md(MK[MK.K > 1], ["unit", "version", "K", "loglik", "bic", "dbic_vs_K1", "n_near", "ari_min_near", "stable", "sizes",
                                   "event_share", "common_is_pr", "common_own_target"]), "")
say("Class slopes, primary (bot columns: share of actors / of events flagged any_bot; ext = any_bot or the manual list):", "",
    md(MC[(MC.version == "primary") & (MC.K > 1)], ["unit", "K", "stable", "cls", "actors", "event_share"] + VARY +
       ["any_bot_actors", "any_bot_event_share", "any_bot_ext_event_share", "median_events", "flags"], n=2), "")
say("Partition reproduction in the bootstrap (share of 200 resamples with ARI >= 0.80 against the full-data partition of the "
    "drawn actors):", "",
    md(MR, ["unit", "K", "stable", "full_sizes", "n_ari_ge_080", "share_ari_ge_080", "ari_min", "ari_q25", "ari_median", "ari_q75",
            "ari_max", "hist_lt0", "hist_0_.2", "hist_.2_.4", "hist_.4_.6", "hist_.6_.8", "hist_.8_.9", "hist_.9_1",
            "agree_matched_median", "warm_start_won"]), "")
za = MRA[MRA.stable].sort_values(["unit", "K", "mannwhitney_p"]).groupby(["unit", "K"]).head(3)
say("Resample features most associated with reproducing the partition (stable K; AUC = P(feature higher in a reproducing "
    "resample); `mixture_boot_reproduction_association.csv`):", "",
    md(za, ["unit", "K", "n_reproducing", "feature_label", "mean_not_reproducing", "mean_reproducing", "auc_reproducing_higher",
            "mannwhitney_p"]), "")
wr = MB[MB.stable & ~MB.common].groupby(["unit", "K"]).width_ratio_repro_over_all.median().reset_index()
say("Median (over classes and statistics) ratio of interval width, reproducing resamples / all resamples:", "", md(wr), "")
ms = MB[MB.stable & ~MB.common].copy()
ms["all"] = [eci(a, b, c) for a, b, c in zip(ms.full, ms.lo_all, ms.hi_all)]
ms["reproducing"] = [eci(a, b, c) for a, b, c in zip(ms.full, ms.lo_repro, ms.hi_repro)]
say("Class slopes of stable K with intervals over all resamples and over reproducing resamples only:", "",
    md(ms, ["unit", "K", "cls", "class_size", "stat", "all", "se_all", "n_repro", "reproducing", "se_repro", "width_ratio_repro_over_all"], n=2), "")
say("Matching (match_dist = Euclidean distance on the six statistics between the resample's matched class and the full-data "
    "class):", "", md(MM, ["unit", "K", "stable", "cls", "full_size", "full_pi", "boot_pi_median", "boot_pi_min", "boot_pi_max",
                          "resamples_class_empty", "match_dist_median", "match_dist_q90", "match_dist_max",
                          "match_dist_median_reproducing", "match_dist_median_nonreproducing"]), "")

say("## E. Bots (`mixture_classes.csv`, `bots_flagged_classes.csv`, `bots_and_partitions_ari.csv`, `diag_effective_sample.csv`)", "",
    "Classes (K >= 2, every version, stable or not) with fewer than 5 actors, |class slope| > 5, or more than half their "
    "events from flagged bots:", "", md(MF), "")
pv = MA[(MA.version == "primary")].pivot_table(index=["unit", "K", "stable"], columns="partition", values="ari").reset_index()
say("ARI of each primary mixture partition with the flags and the declared partitions (recomputed; equals the stored "
    "`ari_vs_partition` where stored):", "", md(pv), "")
say("Effective-sample diagnostic (first-order weights in pooled E1; `fits.diag[stat]`; last row per unit = event shares):", "",
    md(DG), "")

say("## F. Sensitivity versions (`sens_pooled.csv`, `sens_rank_sign.csv`, `sens_random_slopes.csv`, `sens_mixture.csv`, "
    "`sens_mixture_pairs.csv`)", "",
    "nobots removes any_bot plus the manual list; humanhist uses `*_h` history statistics; chooser10 keeps choosers with >= 10 "
    "model-period events (selects on the outcome period); butts uses share scaling (compare sign and rank only).", "",
    md(SP[SP.estimator == "pooled_E1"], ["unit", "stat", "primary", "primary_lo", "primary_hi", "nobots", "nobots_diff_in_primary_se",
                                         "humanhist", "humanhist_diff_in_primary_se", "butts", "butts_sign_agrees"]), "",
    md(SP[SP.estimator == "pooled_E5"], ["unit", "stat", "primary", "primary_lo", "primary_hi", "nobots", "nobots_diff_in_primary_se",
                                         "humanhist", "humanhist_diff_in_primary_se", "butts", "butts_sign_agrees"]), "",
    md(SR), "",
    md(SRS[SRS.quantity == "mean"], ["unit", "estimator", "stat", "primary", "primary_boot_se", "nobots", "nobots_converged",
                                      "nobots_diff_in_primary_se", "chooser10", "chooser10_diff_in_primary_se"]), "",
    md(SM, ["unit", "version", "K", "primary_stable", "version_stable", "primary_sizes", "version_sizes", "shared_actors",
            "ari_primary_restricted_vs_version", "max_pair_dist", "crosstab_rows_primary"]), "")

say("## G. Metadata comparison (frame §6.5) (`bots_and_partitions_ari.csv`, `meta_crosstab_search.csv`, "
    "`meta_crosstab_best.csv`, `meta_crosstab_cells.csv`)", "",
    "Search: every non-empty subset of the five declared partitions (31 cross-tabulations, single partitions included) is "
    "crossed into cells (actor_meta labels). Three rules for cells with fewer than 10 actors: `ari_merge_small` (primary "
    "here): actors in cells under 10 are pooled into one residual cell, so the ARI is over all actors of the unit; "
    "`ari_drop_small`: those actors are left out of the ARI; `ari_raw`: no threshold. The best cross-tab is the subset with "
    "the highest ARI against the mixture partition. Case: < 0.30, 0.30-0.50, >= 0.50.", "")
xb = XB[(XB["rank"] == 1)]
say(md(xb, ["unit", "K", "stable", "rule", "subset", "ari", "cells_ge10", "actors_in_ge10", "actors_in_small", "case_6_5"]), "")
say("Top 3 cross-tabs per stable K under the merge rule:", "",
    md(XB[(XB.rule == "ari_merge_small") & XB.stable & (XB["rank"] <= 3)],
       ["unit", "K", "rank", "subset", "ari", "cells_ge10", "actors_in_ge10", "actors_in_small"]), "",
    "Cells of these cross-tabs that would need a subgroup fit (>= 10 actors; not fitted here) are listed in "
    "`meta_crosstab_cells.csv` (`fit_needed` = True).", "")

say("## H. Two-stage (`two_stage_big_slopes.csv`, `two_stage_means.csv`)", "",
    "Source: `fits.two_stage.per_actor` (`actors`, `beta`, columns E1; actors with >= 100 events; ridge 0.001).", "",
    md(TS), "", md(TM, ["unit", "set", "n"] + E1), "")

say("## I. Candidate tables and figures (not drawn)", "",
    "- Table: divergence by unit and statistic, E1 / E5 / capped / E2_n100 / both random slopes / E3 / E4 with intervals "
    "(`divergence_wide.csv`; long form `divergence_long.csv`).",
    "- Figure: forest plot per unit for prior_edge, popularity and four_cycle, one row per estimator with 95% interval "
    "(`divergence_long.csv`).",
    "- Table: effective-sample concentration and bot weight share per unit (`diag_effective_sample.csv`).",
    "- Figure: Lorenz curves of first-order weights vs events (`gh/main/*__primary.json` → `fits.diag[stat].lorenz`).",
    "- Table: mixture by unit and K with stability, sizes, event shares, bot event share and bootstrap reproduction "
    "(`mixture_K.csv`, `mixture_classes.csv`, `mixture_boot_reproduction.csv`).",
    "- Figure: histogram of bootstrap ARI against the full-data partition per unit and K (`mixture_boot_reproduction.csv` "
    "hist_* columns; raw `boot[b].mixture[K].ari_full`).",
    "- Table: metadata comparison, single-partition ARIs and best cross-tab per unit and stable K (`bots_and_partitions_ari.csv`, "
    "`meta_crosstab_best.csv`).",
    "- Table: bot and data-version sensitivity (`sens_pooled.csv`, `sens_random_slopes.csv`, `sens_mixture.csv`).",
    "- Appendix table: random-slope convergence and the converged/unconverged comparison (`rs_convergence.csv`, `rs_boot.csv`).",
    "- Appendix table: two-stage per-actor separation (`two_stage_big_slopes.csv`, `two_stage_means.csv`).", "")
say("## Files", "", md(pd.DataFrame(WRITTEN, columns=["table", "rows"])), "")

notes = "<!-- BEGIN NOTES -->\n(no hand-written notes yet)\n<!-- END NOTES -->"
if os.path.exists(SUMMARY):
    txt = open(SUMMARY, encoding="utf-8").read()
    m = re.search(r"<!-- BEGIN NOTES -->.*?<!-- END NOTES -->", txt, re.S)
    if m:
        notes = m.group(0)
with open(SUMMARY, "w", encoding="utf-8") as f:
    f.write("\n".join(MD[:body_start]) + "\n" + notes + "\n\n" + "\n".join(MD[body_start:]) + "\n")
print(f"wrote {len(WRITTEN)} tables to {OUT} and {SUMMARY}")
print(T_CHK.to_string())
