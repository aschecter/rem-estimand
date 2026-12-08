"""Read GitHub fit results (a re-pilot folder or the full-run collect) and print a plain-text report.
Reading and tabulating only; no model is fit here. Successor of round_b_pilot2_check.py (2026-12-01),
which is kept unchanged as the record of the re-pilot check.

  python code/gh_results_check.py outputs/round_b/pilot2      > outputs/round_b/pilot2/<report>.txt
  python code/gh_results_check.py <unpacked ormb_gh_results>  > <that folder>/gh_check.txt

Layouts (both hold the raw task JSONs in gh/{main,boot_cheap,boot_rs,boot_mix}/):
  re-pilot   collected/{gh,logs}; task list collected/logs/repilot_tasks.txt (else cluster/ormb/repilot_tasks.txt);
             sacct collected/logs/ormb_pilot2_sacct.txt; logs ormb_pilot2_<job>_<line>.out
  full run   collected/{gh,gh_logs} (collect.sh); every task of gh_fits.tasks(); sacct
             collected/gh_logs/ormb_gh_sacct.txt; logs ormb_gh{main,bc,br,bm}_<job>_<index>.out
Task order, column names and piece lists come from gh_fits.py (imported from this folder; its GH_QUICK
setting is not used: each task file's own "quick" flag sets what is expected of it). Fields that a task
file does not have (files written before 2026-12-01 lack the manual-list record, the manual_bot /
any_bot_ext flags and the boot_mix partition agreement) are reported as absent, not as failures.

Sections: 0 task map and sacct (MaxRSS in GiB; sacct's K suffix is KiB); 1 completion; 2 timing;
3 main fits per unit and version, with bot share of each class by actors AND by events; 3a no-bots fits
next to the primary ones per unit (stable K, class slopes, crosstab and ARI of the primary partition
restricted to the no-bots actors against the no-bots partition, random-slope fits); 3b effective-sample
diagnostic (diag); 3c classes with fewer than 5 actors, a slope beyond 5, or more than half of their events
from flagged bots; 4 bootstrap, aggregated per unit (boot_mix: share of resamples reproducing the full-data
partition, ARI >= 0.80, and the distribution); 5 cost of the full arrays; 6 problems.
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gh_fits as G                     # noqa: E402
import sim_estimators as se             # noqa: E402

P = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "outputs", "round_b", "pilot2"))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
C = os.path.join(P, "collected")
E1, VARY, COMMON, PARTS = G.E1, G.VARY, G.COMMON, G.PARTITIONS
BIG = 5.0                    # |slope| above this is reported as a separation sign
SMALL = 5                    # classes with fewer actors are listed
BOTHALF = 0.5                # classes whose flagged-bot share of events exceeds this are listed
ARI_OK = 0.80                # a resample "reproduces" the full-data partition at ARI >= this
LIMIT_H = {"main": 48, "boot_cheap": 12, "boot_rs": 24, "boot_mix": 24}   # gh_*_array.sh
SLOW_NODE = 2.6              # round A: one node ran 2.6x slow (design memo section 4)
MEM_GIB = 6                  # --mem=6G per task
JOBNAME = {"ormb_ghmain": "main", "ormb_ghbc": "boot_cheap", "ormb_ghbr": "boot_rs", "ormb_ghbm": "boot_mix"}
PREFIX = {v: k for k, v in JOBNAME.items()}
PROBLEMS, ABSENT = [], []


def say(*a):
    print(*a)


def hdr(t):
    say("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def sub(t):
    say("\n--- " + t)


def problem(t):
    PROBLEMS.append(t)


def absent(t):
    if t not in ABSENT:
        ABSENT.append(t)


def f3(v, n=3):
    if v is None:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, str):
        return v
    try:
        if not np.isfinite(v):
            return str(v)
    except TypeError:
        return str(v)
    return f"{v:.{n}f}"


def tab(rows, cols, ind="  "):
    s = [[f3(c) for c in r] for r in rows]
    w = [max([len(str(cols[j]))] + [len(r[j]) for r in s]) for j in range(len(cols))]
    say(ind + "  ".join(str(c).rjust(w[j]) for j, c in enumerate(cols)))
    for r in s:
        say(ind + "  ".join(c.rjust(w[j]) for j, c in enumerate(r)))


def jload(fn):
    with open(fn, encoding="utf-8") as f:
        return json.load(f)


def ok(rec):
    return isinstance(rec, dict) and "error" not in rec


def hms(s):
    s = int(round(s)); return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def short(u):
    return u.split("/")[0]                   # pytorch, home-assistant, scikit-learn, rust-lang, all


def per_chunk(res, mode):
    return 2 if res.get("quick") else G.B // G.CHUNKS[mode]


def mix_ks(res):
    return ["1", "2"] if res.get("quick") else ["1", "2", "3", "4"]


def qtl(v):
    v = np.asarray(v, dtype=float)
    return [v.min(), np.quantile(v, 0.25), np.median(v), np.quantile(v, 0.75), v.max()] if len(v) else [None] * 5


# =====================================================================================
# 0. Layout, task map and sacct
# =====================================================================================
hdr("0. LAYOUT, TASK MAP AND SACCT")
say(f"results folder: {P}")
LOGD = next((d for d in (os.path.join(C, "logs"), os.path.join(C, "gh_logs")) if os.path.isdir(d)), None)
say(f"log folder: {LOGD or 'ABSENT'}")
if LOGD is None:
    absent("collected log folder (collected/logs or collected/gh_logs): sacct, .out logs")
tf = os.path.join(LOGD, "repilot_tasks.txt") if LOGD else ""
if not os.path.exists(tf) and LOGD and LOGD.endswith("logs") and not LOGD.endswith("gh_logs"):
    tf = os.path.join(ROOT, "cluster", "ormb", "repilot_tasks.txt")
PILOT = os.path.exists(tf)
if PILOT:
    say(f"layout: re-pilot; task list {tf}")
    TLIST = [(m, int(t)) for m, t in (l.split() for l in open(tf, encoding="utf-8").read().splitlines() if l.strip())]
else:
    say("layout: full run; every task of gh_fits.tasks() (present files only below; missing ones counted)")
    TLIST = [(m, k) for m in G.MODES for k in range(len(G.tasks(m)))]
say(f"manual bot list of this code (github_api/manual_bots.json): {G.MANUAL['accounts']} (sha256 {G.MANUAL['sha256'][:12]})")
mu = os.path.join(C, "gh", "manual_bots_used.json")
if os.path.exists(mu):
    say(f"manual bot list recorded by collect: {jload(mu)}")
else:
    absent("collected/gh/manual_bots_used.json (collect before 2026-12-01)")


def parse_sacct(fn):
    """{(jobname, array index): {"alloc": [rows], "batch": [rows]}}; columns from the dashed separator."""
    out = {}
    if not fn or not os.path.exists(fn):
        return None
    L = open(fn, encoding="utf-8", errors="replace").read().splitlines()
    dash = next((l for l in L if l.strip().startswith("---")), None)
    spans = [m.span() for m in re.finditer(r"-+", dash)] if dash else None
    names = {}
    recs = []
    for l in L:
        if not l.strip() or l.strip().startswith("JobID") or l.strip().startswith("---"):
            continue
        if spans:
            t = [l[a:b + 1].strip() if a < len(l) else "" for a, b in spans]
            jid, name, state, ex, el, rss, node = (t + [""] * 7)[:7]
        else:
            t = l.split()
            jid, name, state, ex, el = t[:5]
            rss, node = (t[5], t[6]) if len(t) >= 7 else ("", t[5] if len(t) > 5 else "")
        m = re.match(r"^(\d+)_(\d+)(?:\.(\S+))?$", jid)
        if not m:
            continue
        job, idx, step = int(m.group(1)), int(m.group(2)), m.group(3)
        rec = dict(jobid=jid, job=job, idx=idx, step=step, state=state, exit=ex, elapsed=el, maxrss=rss, node=node)
        try:
            d = int(el.split("-")[0]) if "-" in el else 0
            hh, mm, ss = (int(x) for x in el.split("-")[-1].split(":")[-3:])
            rec["elapsed_s"] = d * 86400 + hh * 3600 + mm * 60 + ss
        except Exception:
            rec["elapsed_s"] = None
        if step is None:
            names[job] = name
        recs.append(rec)
    for rec in recs:
        g = out.setdefault((names.get(rec["job"], "?"), rec["idx"]), {"alloc": [], "batch": []})
        if rec["step"] is None:
            g["alloc"].append(rec)
        elif rec["step"] == "batch":
            g["batch"].append(rec)
    return out


def rss_gib(s):
    """sacct MaxRSS -> GiB. sacct's suffixes are binary: K = KiB, M = MiB, G = GiB; no suffix = bytes."""
    m = re.match(r"^([\d.]+)([KMGT]?)$", s or "")
    if not m:
        return None
    return float(m.group(1)) * {"": 1 / 2 ** 30, "K": 1 / 2 ** 20, "M": 1 / 2 ** 10, "G": 1, "T": 2 ** 10}[m.group(2)]


sf = os.path.join(LOGD, "ormb_pilot2_sacct.txt" if PILOT else "ormb_gh_sacct.txt") if LOGD else None
SACCT = parse_sacct(sf)
if SACCT is None:
    say(f"  sacct log {sf}: ABSENT"); absent("sacct log (elapsed, MaxRSS, node)"); SACCT = {}
TASKS = []
for i, (mode, tid) in enumerate(TLIST, start=1):
    u, x = G.tasks(mode)[tid]
    fn = os.path.join(P, "gh", mode, G.task_file(mode, u, x))
    T = dict(idx=i, mode=mode, tid=tid, unit=u, x=x, fn=fn, what=f"{mode} {short(u)} {x}")
    try:
        T["res"] = jload(fn) if os.path.exists(fn) else None
    except Exception as e:
        T["res"] = None; problem(f"{T['what']}: unreadable task file ({e})")
    key = ("ormb_pilot2", i) if PILOT else (PREFIX[mode], tid + 1)
    s = SACCT.get(key, {"alloc": [], "batch": []})
    T["alloc"] = sorted(s["alloc"], key=lambda r: r["job"]); T["batch"] = s["batch"]
    el = [r["elapsed_s"] for r in T["alloc"] if r["elapsed_s"] is not None]
    T["elapsed_s"] = sum(el) if el else None
    rs = [rss_gib(r["maxrss"]) for r in T["batch"]]
    rs = [r for r in rs if r is not None]
    T["rss"] = max(rs) if rs else None
    T["log"] = (f"ormb_pilot2_*_{i}.out" if PILOT else f"{PREFIX[mode]}_*_{tid + 1}.out")
    TASKS.append(T)
MISSING = [T for T in TASKS if T["res"] is None]
if not PILOT:
    say(f"  task files present: {len(TASKS) - len(MISSING)} of {len(TASKS)}"
        + "".join(f"; {m} {sum(1 for T in MISSING if T['mode'] == m)} missing" for m in G.MODES))
    for m in G.MODES:
        mm_ = [T["what"] for T in MISSING if T["mode"] == m]
        if mm_:
            problem(f"{m}: {len(mm_)} task file(s) missing, e.g. {mm_[:4]}")
    TASKS = [T for T in TASKS if T["res"] is not None]
rows = []
for T in TASKS:
    a = T["alloc"][-1] if T["alloc"] else {}
    rows.append([str(T["idx"]) if PILOT else "-", f"{T['mode']} {T['tid']}", f"{T['unit']} | {T['x']}",
                 os.path.relpath(T["fn"], P), "yes" if T["res"] else "NO", a.get("jobid", "-"), a.get("state", "-"),
                 a.get("exit", "-"), hms(T["elapsed_s"]) if T["elapsed_s"] is not None else "-",
                 f"{T['rss']:.2f}" if T["rss"] is not None else "-", a.get("node", "-"), str(len(T["alloc"]))])
    if PILOT and not T["res"]:
        problem(f"line {T['idx']} ({T['what']}): task file missing")
    if T["alloc"] and any(r["state"] != "COMPLETED" or r["exit"] != "0:0" for r in T["alloc"][-1:]):
        problem(f"{T['what']}: last sacct state {a.get('state')} exit {a.get('exit')}")
tab(rows, ["line", "task", "unit | version/chunk", "file", "exists", "last jobid", "state", "exit", "elapsed (sum)",
           "MaxRSS GiB", "node", "allocs"])
say("  elapsed is summed over every allocation of the task (resubmissions). MaxRSS is the largest .batch value,")
say(f"  converted to GiB (sacct prints K = KiB, M = MiB); the memory request is {MEM_GIB}G = {MEM_GIB} GiB per task.")
if SACCT and all(T["rss"] is None for T in TASKS):
    problem("no .batch MaxRSS in the sacct log: memory use unknown")
for T in TASKS:
    if T["rss"] is not None and T["rss"] > 0.8 * MEM_GIB:
        problem(f"{T['what']}: MaxRSS {T['rss']:.2f} GiB is above 80% of the {MEM_GIB} GiB request")

sub("manual bot list recorded in each task file")
recs = {}
for T in TASKS:
    mb = T["res"].get("manual_bots")
    k = "ABSENT (written before 2026-12-01)" if not isinstance(mb, dict) else f"{mb.get('accounts')} sha256 {str(mb.get('sha256'))[:12]}"
    recs.setdefault(k, []).append(T["what"])
for k, v in recs.items():
    say(f"  {k}: {len(v)} task file(s)")
if any(k.startswith("ABSENT") for k in recs):
    absent("manual_bots record in task files (gh_fits.py refuses to resume these; read-only here)")
if len(recs) > 1:
    problem(f"task files were written under {len(recs)} different manual-list records: do not pool them")
for T in TASKS:
    why = G.stale_reason(T["res"])
    T["stale"] = why
    if why and not why.startswith("written before the manual bot list existed"):
        problem(f"{T['what']}: {why}")

# =====================================================================================
# 1. Completion
# =====================================================================================
hdr("1. COMPLETION AND ATTEMPTS")
rows = []
for T in TASKS:
    r = T["res"]
    if T["mode"] == "main":
        exp = G.PIECES[r["version"]]; got = [p for p in exp if ok(r["fits"].get(p))]
        att = [r["attempts"].get(p) for p in exp]
    else:
        n_b = per_chunk(r, T["mode"]); names = G.BOOT_PIECES[T["mode"]]
        boot = r.get("boot", [])
        exp = [f"{b}:{n}" for b in range(n_b) for n in names]
        got = [f"{b}:{n}" for b, bt in enumerate(boot) for n in names if bt and ok(bt.get(n))]
        att = [r["attempts"].get(str(b)) for b in range(n_b)]
        if len(boot) != n_b:
            problem(f"{T['what']}: {len(boot)} resamples stored, expected {n_b}")
    rows.append([T["what"], r["status"], str(r.get("quick")), str(r.get("common") == COMMON),
                 "absent" if "manual_bots" not in r else str(r["manual_bots"].get("sha256") == G.MANUAL["sha256"]),
                 str(r.get("runs")), f"{len(got)}/{len(exp)}", ",".join(str(a) for a in sorted(set(att), key=str))])
    if r["status"] != "complete" or len(got) != len(exp):
        problem(f"{T['what']}: status {r['status']}, {len(got)}/{len(exp)} pieces"
                + (" (expected pieces are this code's; files written before 2026-12-01 had fewer nobots pieces)"
                   if r.get("version") == "nobots" else ""))
    if any(a != 1 for a in att):
        problem(f"{T['what']}: attempts other than 1: {att}")
    if r.get("quick"):
        problem(f"{T['what']}: written under GH_QUICK=1 (wiring settings, not the production design)")
    if r.get("common") != COMMON:
        problem(f"{T['what']}: no common-slope tag")
tab(rows, ["task", "status", "quick", "common", "manual list = this code's", "runs", "pieces ok", "attempt values"])
say("  bootstrap attempts are per resample (keys '0'..'n-1'); main attempts are per piece.")

sub("collected CSVs (collected/gh)")
for f in ("errors.csv", "status.csv", "problems.txt"):
    fn = os.path.join(C, "gh", f)
    if not os.path.exists(fn):
        say(f"  {f}: ABSENT"); problem(f"collected/gh/{f} missing"); continue
    if f == "errors.csv":
        df = pd.read_csv(fn); say(f"  errors.csv: {len(df)} data rows")
        if len(df):
            problem(f"errors.csv has {len(df)} rows")
            for _, e in df.iterrows():
                say(f"    {e['mode']} {e['unit']} {e['task']} {e['piece']}: {str(e['error']).strip().splitlines()[-1]}")
    elif f == "status.csv":
        st = pd.read_csv(fn, dtype=str)
        mism = []
        for T in TASKS:
            row = st[(st["mode"] == T["mode"]) & (st.unit == T["unit"]) & (st.task == str(T["x"]))]
            if len(row) != 1 or row.iloc[0]["status"] != T["res"]["status"]:
                mism.append(T["what"])
        say(f"  status.csv rows agreeing with the raw JSON status: {len(TASKS) - len(mism)}/{len(TASKS)}"
            + (f"; disagree: {mism[:10]}" if mism else ""))
        if mism:
            problem(f"status.csv disagrees with the raw JSONs for {len(mism)} tasks, e.g. {mism[:5]}")
    else:
        for l in open(fn, encoding="utf-8").read().splitlines():
            say(f"  problems.txt: {l}")
        if PILOT:
            say("  ('missing' there counts the full-array tasks the pilot does not run.)")

sub(".out logs: lines other than module notices, the echo and the final status")
nlog = 0
for T in (TASKS if LOGD else []):
    fs = sorted(glob.glob(os.path.join(LOGD, T["log"])))
    fs.sort(key=lambda f: int(re.findall(r"_(\d+)_\d+\.out$", f)[0]) if re.findall(r"_(\d+)_\d+\.out$", f) else 0)
    if not fs:
        problem(f"{T['what']}: .out log missing"); continue
    for fn in fs:
        L = open(fn, encoding="utf-8", errors="replace").read().splitlines()
        rest, final = [], None
        for l in L:
            if (not l.strip() or l.startswith("The following have been reloaded") or re.match(r"^\s*\d+\) \S+ => \S+$", l)
                    or l.startswith("repilot line")):
                continue
            if re.match(r"^(complete|partial)\s+\S+\s+[\d.]+ s$", l) or re.match(r"^complete\s+\S+$", l):
                final = l; continue
            rest.append(l)
        if rest or PILOT:
            say(f"  {T['what']} {os.path.basename(fn)}: final '{final}'; other lines: {rest[:5] if rest else 'none'}")
        if rest:
            problem(f"log {os.path.basename(fn)}: {rest[:3]}")
        if fn == fs[-1] and (final is None or not final.startswith("complete")):
            problem(f"log {os.path.basename(fn)}: last run did not end 'complete'")
        nlog += 1
if not PILOT:
    say(f"  {nlog} logs read; only logs with other lines are listed above")

# =====================================================================================
# 2. Timing
# =====================================================================================
hdr("2. TIMING (seconds; pieces = JSON 'seconds'; run = 'seconds_last_run'; elapsed = sacct, all allocations)")
rows = []
for T in TASKS:
    r = T["res"]
    if T["mode"] == "main":
        ps = {p: f.get("seconds", 0) for p, f in r["fits"].items()}
    else:
        ps = {}
        for bt in r.get("boot", []):
            for p, f in (bt or {}).items():
                ps[p] = ps.get(p, 0) + (f.get("seconds") or 0)
    tot = sum(ps.values())
    big = sorted(ps.items(), key=lambda kv: -kv[1])[:3]
    T["piece_s"] = ps
    if T["mode"] == "main" or PILOT:
        rows.append([T["what"], T["alloc"][-1]["node"] if T["alloc"] else "-",
                     T["elapsed_s"], r.get("seconds_last_run"), round(tot, 1),
                     (T["elapsed_s"] - r["seconds_last_run"]) if T["elapsed_s"] is not None and r.get("runs") == 1 else "-",
                     "; ".join(f"{p} {v:.0f} ({v / max(tot, 1e-9):.0%})" for p, v in big)])
    if T["elapsed_s"] is not None and r.get("runs") == 1 and r.get("seconds_last_run") is not None:
        if abs(T["elapsed_s"] - r["seconds_last_run"]) > max(120, 0.05 * T["elapsed_s"]):
            problem(f"{T['what']}: sacct elapsed {T['elapsed_s']} s vs run {r['seconds_last_run']} s")
tab(rows, ["task", "node", "elapsed", "run", "sum pieces", "elapsed-run", "largest pieces (share)"])
if not PILOT:
    say("  (bootstrap tasks are summarised per mode and unit below)")
sub("main: seconds per piece")
allp = G.PIECES["primary"]
rows = []
for T in TASKS:
    if T["mode"] == "main":
        f = T["res"]["fits"]
        rows.append([short(T["unit"]), T["x"]] + [f[p].get("seconds") if p in f else None for p in allp])
tab(rows, ["unit", "version"] + allp)
sub("bootstrap: seconds per resample, all chunks of a unit together; task = one chunk")
rows = []
for mode in ("boot_cheap", "boot_rs", "boot_mix"):
    for u in G.UNITS:
        TT = [T for T in TASKS if T["mode"] == mode and T["unit"] == u]
        if not TT:
            continue
        for p in G.BOOT_PIECES[mode]:
            v = np.array([bt[p]["seconds"] for T in TT for bt in T["res"].get("boot", [])
                          if bt and p in bt and bt[p].get("seconds") is not None])
            el = [T["elapsed_s"] for T in TT if T["elapsed_s"] is not None]
            if len(v):
                rows.append([mode, short(u), p, len(TT), len(v), v.sum(), v.mean(), v.min(), v.max(),
                             max(el) if el else None])
tab(rows, ["mode", "unit", "piece", "chunks", "n", "total", "mean", "min", "max", "longest task elapsed"])

# =====================================================================================
# 3. Main fits
# =====================================================================================
hdr("3. MAIN FITS (per unit and version)")
say(f"  Common slopes: {COMMON} share one slope across mixture classes and are fixed in the random-slope fits;")
say(f"  class slopes / random-slope means and SDs are on the six statistics {VARY}.")
say(f"  BIC recomputed as -2 loglik + (6K + 2 + K - 1) log(n_actors). Stable = ari_min_near >= 0.80 (frame §6.2).")
say("  Bot columns: 'bots' = any_bot actors in the class; 'bot share' = their share of the class's actors;")
say("  'bot ev share' = their share of the class's model-period events. 'ext' columns use any_bot_ext")
say("  (any_bot OR the manual list) when the task file stores it.")
STABLE_COUNT = {}
FLAGQ = []
MAIN = {(T["unit"], T["x"]): T["res"] for T in TASKS if T["mode"] == "main"}


def betarow(d, names):
    return [d.get(n) if d else None for n in names]


def show_rs(f, u, v):
    for p in ("random_slope", "random_slope_logn"):
        rs = f.get(p)
        if rs is None:
            continue
        if not ok(rs):
            say(f"  {p}: ERROR {rs['error'].strip().splitlines()[-1]}"); continue
        say(f"  {p}: converged {rs['converged']}, {rs['seconds']} s; fixed slopes " +
            ", ".join(f"{c} {rs['fixed'][c]:.3f}" for c in COMMON))
        rows = [["mean"] + betarow(rs["beta"], VARY), ["SD"] + betarow(rs["sd"], VARY)]
        if "gamma" in rs:
            rows.append(["gamma (log n)"] + betarow(rs["gamma"], VARY))
        tab(rows, [""] + VARY, ind="    ")
        if not rs["converged"]:
            problem(f"{u}|{v}: {p} not converged")


def show_mixture(T, r, f, u, v):
    mix = f.get("mixture")
    if mix is None:
        return
    if not ok(mix):
        say(f"  mixture: ERROR {mix['error'].strip().splitlines()[-1]}"); return
    D = len(mix["actors"]); Ks = [k for k in mix if k.isdigit()]
    if Ks != mix_ks(r):
        problem(f"{u}|{v}: mixture K {Ks}, expected {mix_ks(r)}")
    say(f"  mixture ({mix['seconds']} s): {'2' if r.get('quick') else '50'} random starts per K >= 2; n_near = starts within 50 nats of the best")
    rows = []
    bic1 = mix["1"]["bic"]
    for K in Ks:
        m = mix[K]; k = int(K)
        npar = k * len(VARY) + len(COMMON) + (k - 1)
        bic = -2 * m["loglik"] + npar * np.log(D)
        rows.append([K, m["loglik"], m["bic"], bic, abs(bic - m["bic"]), f"{m['n_par']}/{npar}", m["bic"] - bic1,
                     m["n_near"], m["ari_min_near"], m["stable"], str(m["sizes"]),
                     "[" + " ".join(f"{x:.3f}" for x in m["pi"]) + "]", "[" + " ".join(f"{x:.3f}" for x in m["event_share"]) + "]"])
        if abs(bic - m["bic"]) > 1e-6 * abs(bic) or m["n_par"] != npar:
            problem(f"{u}|{v} K={K}: stored BIC/n_par disagree with 6K+2+(K-1)")
        if m["stable"] != (m["ari_min_near"] >= 0.80):
            problem(f"{u}|{v} K={K}: stable flag disagrees with ari_min_near")
        if sum(m["sizes"]) != D or abs(sum(m["pi"]) - 1) > 1e-8:
            problem(f"{u}|{v} K={K}: sizes/pi do not add up")
    tab(rows, ["K", "loglik", "BIC stored", "BIC recomp", "|diff|", "n_par st/exp", "dBIC vs K1", "n_near", "ari_min",
               "stable", "sizes", "pi", "event share"])
    stab = [K for K in Ks if K != "1" and mix[K]["stable"]]
    STABLE_COUNT[(u, v)] = (stab, [K for K in Ks if K != "1"])
    if ok(f.get("pooled_E1")):
        m1 = mix["1"]
        d1 = max(max(abs(m1["beta"][0][n] - f["pooled_E1"]["beta"][n]) for n in VARY),
                 max(abs(m1["common"][n] - f["pooled_E1"]["beta"][n]) for n in COMMON))
        say(f"  K = 1 mixture vs pooled E1: max |slope diff| {d1:.2e}; loglik {m1['loglik']:.4f} vs {f['pooled_E1']['loglik']:.4f}")
        if d1 > 1e-4:
            problem(f"{u}|{v}: K=1 mixture differs from pooled E1 by {d1:.2e}")
    fl = mix["actor_flags"]; an = np.array(mix["actor_n"])
    anybot = np.array(fl["any_bot"])
    ext = np.array(fl["any_bot_ext"]) if "any_bot_ext" in fl else None
    if ext is None:
        absent("mixture.actor_flags.manual_bot / any_bot_ext (task files before 2026-12-01)")
    const = {p: len(set(fl[p])) < 2 for p in fl}
    for K in Ks:
        m = mix[K]; part = np.array(m["partition"])
        say(f"  K = {K} class slopes (six statistics), common slopes and per-class bot counts")
        rows = []
        for c, bc in enumerate(m["beta"]):
            s = part == c
            ev = an[s].sum()
            row = [f"class {c}"] + betarow(bc, VARY) + [int(s.sum()), int(ev), int(anybot[s].sum()),
                                                       anybot[s].mean() if s.any() else None,
                                                       (an[s] * anybot[s]).sum() / ev if ev else None]
            if ext is not None:
                row += [int(ext[s].sum()), (an[s] * ext[s]).sum() / ev if ev else None]
            row.append(max(abs(bc[n]) for n in VARY))
            rows.append(row)
        wm = ["weighted mean"] + betarow(m["class_weighted_mean"], VARY) + [D, int(an.sum()), int(anybot.sum()),
                                                                             anybot.mean(), (an * anybot).sum() / an.sum()]
        if ext is not None:
            wm += [int(ext.sum()), (an * ext).sum() / an.sum()]
        rows.append(wm + [None])
        cols = [""] + VARY + ["actors", "events", "bots", "bot share", "bot ev share"]
        if ext is not None:
            cols += ["ext bots", "ext ev share"]
        tab(rows, cols + ["max|slope|"], ind="    ")
        av = m["ari_vs_partition"]
        say("    common: " + ", ".join(f"{c} {m['common'][c]:.3f}" for c in COMMON)
            + "   ARI vs partitions: " + ", ".join(
                f"{p} {av[p]:.3f}" + (" (flag constant here)" if const.get(p) else "") for p in PARTS + list(G.FLAGS_EXT) if p in av)
            + f", any_bot {se._ari(part, anybot):.3f}" + (" (flag constant here)" if const.get("any_bot") else ""))
        if any(abs(m["common"][c]) > BIG for c in COMMON):
            say(f"    NOTE: a common slope exceeds {BIG:g} in absolute value")
        for c, bc in enumerate(m["beta"]):
            s = np.flatnonzero(part == c); mx = max(abs(bc[n]) for n in VARY)
            ev = an[s].sum()
            bsh = (an[s] * anybot[s]).sum() / ev if ev else 0.0
            esh = (an[s] * ext[s]).sum() / ev if (ev and ext is not None) else None
            why = []
            if len(s) < SMALL:
                why.append(f"{len(s)} actor(s)")
            if mx > BIG:
                why.append(f"|slope| {mx:.2f}")
            if bsh > BOTHALF:
                why.append(f"any_bot events {bsh:.3f}")
            if esh is not None and esh > BOTHALF and esh != bsh:
                why.append(f"any_bot_ext events {esh:.3f}")
            if why:
                FLAGQ.append(dict(unit=u, version=v, K=K, cls=c, size=len(s), maxabs=mx, why=why,
                                  argmax=max(VARY, key=lambda n: abs(bc[n])), stable=m["stable"],
                                  members=[(mix["actors"][i], int(an[i]), fl["platform_bot"][i], fl["login_bot"][i],
                                            fl.get("manual_bot", ["-"] * D)[i], fl["core"][i]) for i in s]))


for T in [t for t in TASKS if t["mode"] == "main"]:
    r = T["res"]; f = r["fits"]; u, v = r["unit"], r["version"]
    sub(f"{u} | {v}: n_actors {r['n_actors']}, n_events {r['n_events']}, dropped_sets {r['dropped_sets']} "
        f"({os.path.relpath(T['fn'], P)})")
    try:
        if v == "nobots":
            rm = r.get("removed")
            say("  removed: " + (str(rm) if rm else "ABSENT (task file before 2026-12-01)"))
        if ok(f.get("pooled_E1")):
            rows = []
            for p in ("pooled_E1", "pooled_E5"):
                if ok(f.get(p)):
                    rows.append([p[-2:] + " beta"] + betarow(f[p]["beta"], G.E5))
                    rows.append([p[-2:] + " se"] + betarow(f[p]["se_naive"], G.E5))
            tab(rows, [""] + G.E5)
            say(f"  loglik E1 {f['pooled_E1']['loglik']:.2f} (cond {f['pooled_E1']['cond']:.0f})"
                + (f"; E5 {f['pooled_E5']['loglik']:.2f} (cond {f['pooled_E5']['cond']:.0f})" if ok(f.get("pooled_E5")) else "")
                + "; se = inverse Hessian, not clustered")
        if ok(f.get("capped")) or ok(f.get("two_stage")):
            rows = []
            if ok(f.get("capped")):
                rows.append(["capped"] + betarow(f["capped"]["beta"], E1))
            ts = f.get("two_stage")
            if ok(ts) and "beta" in ts:
                rows.append(["two-stage"] + betarow(ts["beta"], E1))
                rows.append(["two-st prec-wtd"] + betarow(ts["beta_precision_weighted"], E1))
                rows.append(["two-st slope SD"] + [np.sqrt(ts["slope_var"][n]) for n in E1])
            tab(rows, [""] + E1)
            if ok(f.get("capped")):
                say(f"  capped c = {f['capped']['c']:.1f}")
            if ok(ts):
                say(f"  two-stage: {ts.get('n_actors')} actors with >= 100 events" + (f"; skipped: {ts['skipped']}" if "skipped" in ts else ""))
                pa = ts.get("per_actor")
                if pa:
                    Bk = np.array(pa["beta"]); big = np.abs(Bk) > BIG
                    say(f"  two-stage per-actor fits (ridge {pa['ridge']}, mean equals the stored two-stage mean: "
                        f"{pa['mean_matches_E2']}): {int(big.any(1).sum())} of {len(Bk)} have |slope| > {BIG:g} on at least one column")
                    if not pa["mean_matches_E2"]:
                        problem(f"{u}|{v}: two-stage per-actor refit does not reproduce the stored mean")
        if ok(f.get("subgroup")):
            rows = []
            for g, rec in f["subgroup"].items():
                if not isinstance(rec, dict):
                    continue
                rows.append([g, rec["n_actors"], rec["n_events"], rec.get("skipped", ""), rec.get("cond")]
                            + [(rec.get("beta") or {}).get(n) for n in E1])
            say("  subgroup E1 ('-' = statistic constant in the group, or group skipped: < 400 events or < 2 actors)")
            tab(rows, ["group", "actors", "events", "skipped", "cond"] + E1)
        show_rs(f, u, v)
        show_mixture(T, r, f, u, v)
    except Exception as e:                      # report and go on (L9)
        problem(f"{u}|{v}: section 3 could not read this task file ({type(e).__name__}: {e})")

# =====================================================================================
# 3a. No-bots fits next to the primary ones
# =====================================================================================
hdr("3a. NO-BOTS FITS NEXT TO THE PRIMARY ONES (per unit)")
say("  The nobots version drops choosers flagged any_bot (platform OR login heuristic), plus the manual list when")
say("  one is recorded. The primary partition is restricted to the actors the nobots fit kept; ARI compares it with")
say("  the nobots partition on those actors. Classes are paired by the Hungarian method on squared distance over the")
say("  six statistics (dist = Euclidean); the crosstab rows are primary classes, columns nobots classes (actors).")
from scipy.optimize import linear_sum_assignment          # noqa: E402
any_nb = False
for u in G.UNITS:
    rp, rn = MAIN.get((u, "primary")), MAIN.get((u, "nobots"))
    if not rn:
        continue
    fn_ = rn["fits"]
    if not any(p in fn_ for p in ("random_slope", "random_slope_logn", "mixture")):
        say(f"  {u}: the nobots task file has only {list(fn_)} (written before 2026-12-01, or pieces failed)")
        absent("nobots random-slope and mixture fits (task files before 2026-12-01)")
        continue
    any_nb = True
    sub(f"{u}: primary {rp['n_actors'] if rp else '-'} actors / {rp['n_events'] if rp else '-'} events; "
        f"nobots {rn['n_actors']} actors / {rn['n_events']} events")
    if not rp:
        say("  primary task file absent: nobots shown alone in section 3"); continue
    fp_ = rp["fits"]
    try:
        for p in ("random_slope", "random_slope_logn"):
            a, b = fp_.get(p), fn_.get(p)
            if not (ok(a) and ok(b)):
                say(f"  {p}: primary {'ok' if ok(a) else 'absent/error'}, nobots {'ok' if ok(b) else 'absent/error'}"); continue
            rows = [["primary mean"] + betarow(a["beta"], VARY) + [a["fixed"][c] for c in COMMON] + [a["converged"]],
                    ["nobots mean"] + betarow(b["beta"], VARY) + [b["fixed"][c] for c in COMMON] + [b["converged"]],
                    ["primary SD"] + betarow(a["sd"], VARY) + [None, None, None],
                    ["nobots SD"] + betarow(b["sd"], VARY) + [None, None, None]]
            if "gamma" in a:
                rows += [["primary gamma"] + betarow(a["gamma"], VARY) + [None] * 3,
                         ["nobots gamma"] + betarow(b["gamma"], VARY) + [None] * 3]
            say(f"  {p}")
            tab(rows, [""] + VARY + [f"fixed {c}" for c in COMMON] + ["converged"], ind="    ")
        a, b = fp_.get("mixture"), fn_.get("mixture")
        if not (ok(a) and ok(b)):
            say(f"  mixture: primary {'ok' if ok(a) else 'absent/error'}, nobots {'ok' if ok(b) else 'absent/error'}"); continue
        Ks = [k for k in b if k.isdigit()]
        say(f"  stable K >= 2: primary {[k for k in a if k.isdigit() and k != '1' and a[k]['stable']]}, "
            f"nobots {[k for k in Ks if k != '1' and b[k]['stable']]}")
        pos = {act: i for i, act in enumerate(a["actors"])}
        miss = [act for act in b["actors"] if act not in pos]
        if miss:
            problem(f"{u}: {len(miss)} nobots actors not among the primary actors, e.g. {miss[:3]}")
        idx = np.array([pos[act] for act in b["actors"] if act in pos])
        keep = np.array([act in pos for act in b["actors"]])
        rows = []
        for K in Ks:
            if K not in a:
                continue
            pa_ = np.array(a[K]["partition"])[idx]; pb = np.array(b[K]["partition"])[keep]
            rows.append([K, a[K]["stable"], b[K]["stable"], str(a[K]["sizes"]), str(b[K]["sizes"]),
                         se._ari(pa_, pb) if K != "1" else None, a[K]["ari_min_near"], b[K]["ari_min_near"]])
        tab(rows, ["K", "primary stable", "nobots stable", "primary sizes (all actors)", "nobots sizes",
                   "ARI primary|nonbots vs nobots", "primary ari_min", "nobots ari_min"], ind="    ")
        for K in [k for k in Ks if k != "1" and k in a]:
            ra = np.array([[c[n] for n in VARY] for c in a[K]["beta"]])
            rb = np.array([[c[n] for n in VARY] for c in b[K]["beta"]])
            cost = ((ra[:, None, :] - rb[None, :, :]) ** 2).sum(2)
            ri, ci = linear_sum_assignment(cost)
            say(f"    K = {K} (primary stable {a[K]['stable']}, nobots stable {b[K]['stable']}): paired classes")
            rows = []
            for i, j in zip(ri, ci):
                rows.append([f"primary {i}"] + list(ra[i]) + [a[K]["sizes"][i], None])
                rows.append([f"nobots {j}"] + list(rb[j]) + [b[K]["sizes"][j], float(np.sqrt(cost[i, j]))])
            tab(rows, [""] + VARY + ["actors", "dist"], ind="      ")
            say("      common slopes: primary " + ", ".join(f"{c} {a[K]['common'][c]:.3f}" for c in COMMON)
                + "; nobots " + ", ".join(f"{c} {b[K]['common'][c]:.3f}" for c in COMMON))
            pa_ = np.array(a[K]["partition"])[idx]; pb = np.array(b[K]["partition"])[keep]
            ct = pd.crosstab(pd.Series(pa_, name="primary"), pd.Series(pb, name="nobots"))
            say("      crosstab (non-bot actors): " + " | ".join(
                f"primary {i}: " + " ".join(f"{int(ct.loc[i, j]) if j in ct.columns else 0}" for j in range(int(K)))
                for i in ct.index))
    except Exception as e:
        problem(f"{u}: section 3a could not compare primary and nobots ({type(e).__name__}: {e})")
if not any_nb:
    say("  no nobots task file with random-slope or mixture fits")

# =====================================================================================
# 3b. Effective-sample diagnostic
# =====================================================================================
hdr("3b. EFFECTIVE-SAMPLE DIAGNOSTIC (diag: first-order weights of each actor in the pooled E1 estimate)")
say("  Per statistic: weight share of the top 1% / 5% / 10% of actors, number of actors carrying 50% of the weight,")
say("  weight share of flagged actors (platform_bot, login_bot, any_bot, core; manual_bot and any_bot_ext when stored),")
say("  and the smallest actor weight (negative = an actor pulling against the estimate). Last row: event shares.")
for T in [t for t in TASKS if t["mode"] == "main"]:
    dg = T["res"]["fits"].get("diag")
    if dg is None:
        continue
    u, v = T["unit"], T["x"]
    sub(f"{u} | {v} (n_actors {T['res']['n_actors']})")
    if not ok(dg):
        say(f"  diag: ERROR {dg['error'].strip().splitlines()[-1]}"); continue
    try:
        fl = ["platform_bot", "login_bot", "any_bot", "core"] + list(G.FLAGS_EXT)
        have = [p for p in fl if f"share_{p}" in dg[E1[0]]]
        if len(have) < len(fl):
            absent("diag share_manual_bot / share_any_bot_ext (task files before 2026-12-01)")
        rows = []
        for nm in E1:
            rec = dg[nm]
            rows.append([nm, rec["top1pct_share"], rec["top5pct_share"], rec["top10pct_share"], rec["actors_for_50pct"]]
                        + [rec[f"share_{p}"] for p in have] + [rec["min_actor_weight"]])
        es = dg.get("event_share", {})
        rows.append(["event share", None, None, None, None] + [es.get(p) for p in have] + [None])
        tab(rows, ["statistic", "top1%", "top5%", "top10%", "actors for 50%"] + [f"w {p}" for p in have] + ["min w"], ind="    ")
    except Exception as e:
        problem(f"{u}|{v}: diag could not be read ({type(e).__name__}: {e})")

# =====================================================================================
# 3c. Classes to read by hand
# =====================================================================================
hdr(f"3c. CLASSES TO READ BY HAND: fewer than {SMALL} actors, |class slope| > {BIG:g}, or flagged bots supplying more "
    f"than {BOTHALF:.0%} of the class's events")
say("  Every unit/version/K, stable or not. Members: actor, model-period events, platform_bot, login_bot, manual_bot")
say("  ('-' = not stored), core; the 30 busiest members are listed.")
if not FLAGQ:
    say("  none")
for q in FLAGQ:
    say(f"  {q['unit']} | {q['version']} | K = {q['K']} (stable {q['stable']}) class {q['cls']}: {q['size']} actor(s), "
        f"max |slope| {q['maxabs']:.2f} ({q['argmax']}); listed for: {', '.join(q['why'])}")
    mem = sorted(q["members"], key=lambda t: -t[1])
    tab([list(t) for t in mem[:30]], ["actor", "events", "platform_bot", "login_bot", "manual_bot", "core"], ind="      ")
    if len(mem) > 30:
        say(f"      ... and {len(mem) - 30} more")
sub("stable K >= 2 per unit/version (frame §6.2: a K is reported only if stable)")
rows = [[u, v, f"{len(s)} of {len(a)}", ",".join(s) if s else "none"] for (u, v), (s, a) in STABLE_COUNT.items()]
tab(rows, ["unit", "version", "stable K >= 2", "which"])

# =====================================================================================
# 4. Bootstrap (all chunks of a unit together)
# =====================================================================================
hdr("4. BOOTSTRAP (all chunks of a unit together)")


def spread(full, draws, names, label):
    rows = []
    for n in names:
        v = np.array([d[n] for d in draws if d is not None and n in d], dtype=float)
        if not len(v):
            continue
        rows.append([label, n, full.get(n) if full else None, len(v), v.mean(), v.std(ddof=1) if len(v) > 1 else None,
                     v.min(), v.max()])
    return rows


for mode in ("boot_cheap", "boot_rs", "boot_mix"):
    for u in G.UNITS:
        TT = [T for T in TASKS if T["mode"] == mode and T["unit"] == u]
        if not TT:
            continue
        try:
            boot = [bt for T in TT for bt in T["res"].get("boot", []) if bt]
            fm = (MAIN.get((u, "primary")) or {}).get("fits", {})
            names = G.BOOT_PIECES[mode]
            fails = [(T["x"], b, n) for T in TT for b, bt in enumerate(T["res"].get("boot", []))
                     for n in names if not (bt and ok(bt.get(n)))]
            sub(f"{mode} {u}: chunks {[T['x'] for T in TT]}, {len(boot)} resamples, {len(fails)} failed pieces"
                + (f" {fails[:10]}" if fails else ""))
            if fails:
                problem(f"{mode} {u}: {len(fails)} failed bootstrap pieces")
            if mode == "boot_cheap":
                rows = []
                for p in ("pooled_E1", "pooled_E5", "capped", "two_stage"):
                    cols = G.E5 if p == "pooled_E5" else E1
                    rows += spread((fm.get(p) or {}).get("beta"), [bt[p].get("beta") for bt in boot if ok(bt.get(p))], cols, p)
                tab(rows, ["piece", "stat", "full", "n", "boot mean", "boot SD", "min", "max"])
                sk = sum(1 for bt in boot if ok(bt.get("two_stage")) and "skipped" in bt["two_stage"])
                say(f"  two_stage skipped in {sk} resamples")
                groups = sorted({g for bt in boot if ok(bt.get("subgroup")) for g in bt["subgroup"] if g != "seconds"})
                rows = []
                for g in groups:
                    recs = [bt["subgroup"].get(g) for bt in boot if ok(bt.get("subgroup"))]
                    fit = [x["beta"] for x in recs if isinstance(x, dict) and "beta" in x]
                    sds = [np.std([b[n] for b in fit if n in b], ddof=1) if sum(n in b for b in fit) > 1 else None for n in E1]
                    rows.append([g, len(fit), sum(1 for x in recs if isinstance(x, dict) and "skipped" in x)] + sds)
                say("  subgroup: number of resamples fitted / skipped and the bootstrap SD per statistic")
                tab(rows, ["group", "fitted", "skipped"] + E1)
            elif mode == "boot_rs":
                for p in ("random_slope", "random_slope_logn"):
                    ds = [bt[p] for bt in boot if ok(bt.get(p))]
                    conv = sum(bool(d.get("converged")) for d in ds)
                    say(f"  {p}: {len(ds)} fitted, {conv} converged")
                    fr = fm.get(p) or {}
                    rows = spread(fr.get("beta"), [d["beta"] for d in ds], VARY, "mean")
                    rows += spread(fr.get("fixed"), [d["fixed"] for d in ds], COMMON, "fixed")
                    rows += spread(fr.get("sd"), [d["sd"] for d in ds], VARY, "SD")
                    if p.endswith("logn"):
                        rows += spread(fr.get("gamma"), [d["gamma"] for d in ds], VARY, "gamma")
                    tab(rows, ["", "stat", "full", "n", "boot mean", "boot SD", "min", "max"], ind="    ")
                    if conv < len(ds):
                        problem(f"{mode} {u}: {p} converged in {conv} of {len(ds)} resamples")
            else:
                full = fm.get("mixture") if ok(fm.get("mixture")) else None
                for K in [k for k in mix_ks(TT[0]["res"]) if k != "1"]:
                    ds = [bt["mixture"][K] for bt in boot if ok(bt.get("mixture")) and K in bt["mixture"]]
                    if not ds:
                        continue
                    md = np.array([d["match_dist"] for d in ds])
                    wins = sum(bool(d["warm_start_won"]) for d in ds)
                    say(f"  K = {K}: {len(ds)} resamples; warm start won {wins} of {len(ds)}"
                        + (f"; full-data sizes {full[K]['sizes']}, stable {full[K]['stable']}" if full else ""))
                    rows = []
                    for c in range(int(K)):
                        cl = [d["beta"][c] for d in ds]
                        fb = full[K]["beta"][c] if full else None
                        sd = [np.std([b[n] for b in cl], ddof=1) if len(cl) > 1 else None for n in VARY]
                        rows.append([f"class {c}", np.median(md[:, c]), md[:, c].max(), np.mean([d["pi"][c] for d in ds]),
                                     full[K]["pi"][c] if full else None] + sd
                                    + [max(abs(b[n] - fb[n]) for b in cl for n in VARY) if fb else None])
                    tab(rows, ["", "match dist med", "max", "boot pi mean", "full pi"] + [f"SD {n}" for n in VARY]
                        + ["max |b - full|"], ind="    ")
                    cm = [d["common"] for d in ds]
                    say("    common slopes: " + "; ".join(
                        f"{c} full {full[K]['common'][c] if full else float('nan'):.3f}, boot mean {np.mean([x[c] for x in cm]):.3f}, "
                        f"SD {np.std([x[c] for x in cm], ddof=1) if len(cm) > 1 else float('nan'):.3f}" for c in COMMON))
                    ar = [d["ari_full"] for d in ds if "ari_full" in d]
                    if not ar:
                        say("    partition agreement with the full data: ABSENT (boot_mix files written before 2026-12-01 "
                            "store no ari_full; the pi column above is the only share information)")
                        absent("boot_mix ari_full / sizes / agree_matched (task files before 2026-12-01)")
                        continue
                    q = qtl(ar)
                    ag = [d["agree_matched"] for d in ds if "agree_matched" in d]
                    say(f"    partition agreement with the full data ({len(ar)} resamples with the field): "
                        f"share with ARI >= {ARI_OK:.2f}: {np.mean(np.array(ar) >= ARI_OK):.3f} "
                        f"({int((np.array(ar) >= ARI_OK).sum())} of {len(ar)}); ARI min / q25 / median / q75 / max: "
                        + " / ".join(f"{x:.3f}" for x in q)
                        + (f"; matched-class agreement median {np.median(ag):.3f}, min {np.min(ag):.3f}" if ag else ""))
                    h = np.histogram(ar, bins=[-1, 0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0 + 1e-9])[0]
                    say("    ARI histogram: " + ", ".join(f"{a}: {n}" for a, n in zip(
                        ["<0", "0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-.9", ".9-1"], h)))
                    sz = np.array([d["sizes"] for d in ds if "sizes" in d]); fz = np.array([d["full_sizes"] for d in ds if "full_sizes" in d])
                    es = np.array([d["event_share"] for d in ds if "event_share" in d])
                    rows = [[f"class {c}", full[K]["sizes"][c] if full else None, np.median(fz[:, c]), np.median(sz[:, c]),
                             sz[:, c].min(), sz[:, c].max(), full[K]["event_share"][c] if full else None,
                             np.median(es[:, c])] for c in range(int(K))]
                    tab(rows, ["", "full size", "full size in resample (med)", "resample size (med)", "min", "max",
                               "full event share", "resample event share (med)"], ind="    ")
                say("  match dist = Euclidean distance on the six statistics between a resample's matched class and the full-data class.")
                say("  ARI = the resample's hard partition against the full-data partition of the same (resampled) actors;")
                say("  each copy of a duplicated actor counts once; labels need no matching.")
        except Exception as e:
            problem(f"{mode} {u}: section 4 could not read these chunks ({type(e).__name__}: {e})")

# =====================================================================================
# 5. Cost of the full arrays
# =====================================================================================
hdr("5. COST ESTIMATE FOR THE FULL ARRAYS (gh_main 25, gh_boot_cheap 20, gh_boot_rs 100, gh_boot_mix 100)")
quick = any(T["res"].get("quick") for T in TASKS)
if quick:
    say("  QUICK-mode task files: the figures below only exercise the arithmetic; they are not a cost estimate.")
ev, frac10, fracnb = {}, {}, {}           # events per unit; share of events kept by chooser10 / by nobots
man = set(G.MANUAL["accounts"])
for rp in G.REPOS:
    fn = os.path.join(ROOT, "outputs", "choice_api", G.tag(rp), "actor_meta.csv")
    if os.path.exists(fn):
        mm = pd.read_csv(fn, dtype={"actor": str})
        ev[rp] = float(mm.n_model.sum()); frac10[rp] = mm.n_model[mm.n_model >= 10].sum() / mm.n_model.sum()
        nb = (mm.any_bot == 0) & ~(rp + "|" + mm.actor).isin(list(man))
        fracnb[rp] = mm.n_model[nb].sum() / mm.n_model.sum()
if all(rp in ev for rp in G.REPOS):
    ev["all"] = sum(ev[rp] for rp in G.REPOS)
    frac10["all"] = sum(ev[rp] * frac10[rp] for rp in G.REPOS) / ev["all"]
    fracnb["all"] = sum(ev[rp] * fracnb[rp] for rp in G.REPOS) / ev["all"]
else:
    absent("outputs/choice_api/*/actor_meta.csv (event counts for scaling)")
for (u, v), r in MAIN.items():          # a measured task's n_events takes precedence
    if v == "primary":
        ev[u] = float(r["n_events"])
say("  Basis: each task's measured time (sacct elapsed when present, else seconds_last_run) where it ran.")
say("  Unmeasured tasks: piece times scaled linearly in model-period events (actor_meta n_model; measured n_events where")
say("  a primary task ran). Single-project main tasks use the highest per-event rate among the measured single-project")
say("  primary tasks, per piece; single-project bootstrap chunks use the per-event rate of the measured chunk of 'all'")
say("  (boot_mix: the highest of 'all' and pytorch). chooser10 = the unit's random_slope + random_slope_logn + mixture")
say("  times scaled to the events it keeps; nobots = the unit's two pooled fits plus random_slope + random_slope_logn +")
say("  mixture scaled to the events it keeps; humanhist/butts = the unit's two pooled fits. Linear scaling is an")
say("  assumption: mixture EM cost also depends on iterations to converge, which differs by unit and data version.")
say("  events used: " + ", ".join(f"{short(u)} {ev[u]:.0f} (chooser10 keeps {frac10.get(u, np.nan):.3f}, nobots keeps "
                                  f"{fracnb.get(u, np.nan):.3f})" for u in G.UNITS if u in ev))


def tsec(T):
    r = T["res"]
    if T["elapsed_s"] is not None and r.get("runs") == 1:
        return float(T["elapsed_s"])
    return float(r.get("seconds_last_run") or 0)


meas = {(T["mode"], T["unit"], T["x"]): T for T in TASKS}
rate = {}                                  # per-event rate of each main piece, single-project primary tasks
for (u, v), r in MAIN.items():
    if u != "all" and v == "primary":
        for p, fp in r["fits"].items():
            rate[p] = max(rate.get(p, 0), (fp.get("seconds") or 0) / r["n_events"])


def main_piece_s(u, p):
    r = MAIN.get((u, "primary"))
    if r and p in r["fits"]:
        return r["fits"][p].get("seconds") or 0
    return rate.get(p, np.nan) * ev.get(u, np.nan)


est = {m: [] for m in G.MODES}
RSMIX = ("random_slope", "random_slope_logn", "mixture")
for (u, v) in G.tasks("main"):
    if ("main", u, v) in meas and (v != "nobots" or all(p in meas[("main", u, v)]["res"]["fits"] for p in G.PIECES["nobots"])):
        est["main"].append((u, v, tsec(meas[("main", u, v)]), "measured")); continue
    if v == "primary":
        s = sum(main_piece_s(u, p) for p in G.PIECES["primary"]); how = "scaled"
    elif v == "chooser10":
        s = sum(main_piece_s(u, p) for p in RSMIX) * frac10.get(u, 1.0); how = "from primary"
    elif v == "nobots":
        s = sum(main_piece_s(u, p) for p in ("pooled_E1", "pooled_E5")) + \
            sum(main_piece_s(u, p) for p in RSMIX) * fracnb.get(u, 1.0); how = "from primary"
    else:
        s = sum(main_piece_s(u, p) for p in ("pooled_E1", "pooled_E5")); how = "from primary"
    est["main"].append((u, v, s + 30, how))
for mode in ("boot_cheap", "boot_rs", "boot_mix"):
    refs = [T for T in TASKS if T["mode"] == mode]
    rates = {}
    for T in refs:
        rates[T["unit"]] = max(rates.get(T["unit"], 0), tsec(T) / ev.get(T["unit"], np.nan))
    r_all = max(rates.values()) if mode == "boot_mix" and rates else rates.get("all", np.nan)
    for (u, c) in G.tasks(mode):
        if (mode, u, c) in meas:
            est[mode].append((u, c, tsec(meas[(mode, u, c)]), "measured"))
        elif u in rates:
            est[mode].append((u, c, rates[u] * ev[u], "same unit"))
        else:
            est[mode].append((u, c, r_all * ev.get(u, np.nan), "scaled"))
rows = []
tot = 0
for mode in G.MODES:
    e = est[mode]; s = np.array([x[2] for x in e], dtype=float)
    mx = e[int(np.nanargmax(s))] if len(s) and np.isfinite(s).any() else None
    tot += np.nansum(s)
    rows.append([mode, len(e), sum(x[3] == "measured" for x in e), np.nansum(s) / 3600, (mx[2] / 3600) if mx else None,
                 f"{short(mx[0])} {mx[1]}" if mx else "-", LIMIT_H[mode],
                 "yes" if mx and mx[2] * SLOW_NODE / 3600 > LIMIT_H[mode] else "no"])
    if mx and mx[2] / 3600 > 0.8 * LIMIT_H[mode]:
        problem(f"cost: largest {mode} task estimated {mx[2] / 3600:.1f} h against a {LIMIT_H[mode]} h limit")
tab(rows, ["array", "tasks", "measured", "core-hours", "largest task h", "largest task", "limit h",
           f"over limit at {SLOW_NODE}x slow node"])
mm = max((x[2] for x in est["main"] if np.isfinite(x[2])), default=0)
bm = max((x[2] for x in est["boot_mix"] if np.isfinite(x[2])), default=0)
say(f"  total about {tot / 3600:.0f} core-hours. Wall time with every task running at once (no queue wait): the largest")
say(f"  main task ({mm / 3600:.1f} h) plus the largest boot_mix task ({bm / 3600:.1f} h), which waits for main: about "
    f"{(mm + bm) / 3600:.1f} h; boot_cheap and boot_rs run alongside main.")
sub("per-task estimates (main)")
tab([[short(u), v, s / 3600, how] for u, v, s, how in est["main"]], ["unit", "version", "hours", "basis"])

# =====================================================================================
hdr("6. ABSENT FIELDS, PROBLEMS AND FLAGS")
say("  absent (not a failure; the files were written before the field existed, or the folder lacks the file):")
for t in ABSENT or ["none"]:
    say("  - " + t)
say("  problems:")
if not PROBLEMS:
    say("  none")
for t in PROBLEMS:
    say("  - " + t)
