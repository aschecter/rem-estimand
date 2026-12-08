"""Target random-intercept refit (frame §6.1 robustness): Python side.

  export   write one unit's table for R (gzip CSV), the Python pooled E1 / E5 fits and counts
  status   complete / failed / missing / exhausted for the 10 fits (unit x specification)

Data version: primary only (all choosers, every action in history, log scaling). Units: the four
projects and "all" (the four stacked, statistics standardized within project, target identity
project|target). Events whose choice set is not exactly 8 rows are dropped, as in gh_fits.

The loading lines are COPIED from gh_fits.load (version "primary", GH_QUICK off; read 2026-12-01).
gh_fits is not imported because it is being edited. What is copied: the per-project read, the
sort, the drop of sets with != 8 rows, scaled(df, "log"), is_pr / own_target as floats, the
chosen-first assertion, and the column lists E1 / E5. Two deliberate differences, neither of which
changes a value: the sort is stable (so the exported file is byte-identical on every run), and the
events are kept in project / event order instead of being regrouped by actor (the conditional
logit does not depend on the order of events).

Files per unit, in <out>/export/ (tag = owner__repo, or "all"):
  <tag>.csv.gz       set, chosen, target, project, then the 9 E5 columns (%.17g). gzip mtime = 0,
                     so the bytes are deterministic. set = 1..S (stratum), target = 1..q
                     (project|target code), project = 1..4 (index in REPOS).
  <tag>.json         counts, checksums, Python pooled fits (full data and the QUICK subsample),
                     target appearance distribution, versions, seconds
  <tag>.python.csv   the same numbers R needs, as section,name,value (R reads it without jsonlite).
                     Written last: its presence with a matching md5 means the export is complete.

QUICK subsample (shared with refit_fit.R; must stay identical): k = ceil(S / 400); keep the
strata with (set - 1) %% k == 0.

  python refit_export.py export --unit scikit-learn/scikit-learn --out /scratch/$USER/ormr_out
  python refit_export.py status /scratch/$USER/ormr_out
"""
import argparse, gzip, hashlib, io, json, math, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_estimators as se                      # read-only: the project's conditional logit (_clogit)
from profile_choice_stats import scaled          # read-only: the frozen log scaling

# Data root: the project's outputs/choice_api (laptop) or the bundle's copy (cluster); both sit at
# ../outputs/choice_api relative to this file.
ROOT = os.path.join(HERE, "..", "outputs", "choice_api")
REPOS = ["pytorch/pytorch", "home-assistant/core", "scikit-learn/scikit-learn", "rust-lang/rust"]
UNITS = REPOS + ["all"]
SPECS = ["E1", "E5"]
E1 = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response", "is_pr", "own_target"]
E5 = E1 + ["out_in"]
QUICK_STRATA = 400
MAX_ATTEMPTS = 3


def tag(u):
    return u.replace("/", "__")


def quick_keep(S):
    """Strata (1-based ids) kept in QUICK mode; refit_fit.R uses the same rule."""
    k = math.ceil(S / QUICK_STRATA)
    return (np.arange(1, S + 1) - 1) % k == 0, k


# ---------------------------------------------------------------------
# Data (copied from gh_fits.load, primary version; see the module docstring)
# ---------------------------------------------------------------------

def load_unit(unit, root=ROOT):
    """Returns the long table (one row per alternative, 8 rows per set, chosen row first),
    X (S, 8, 9) in E5 order, and per-project drop counts."""
    repos = REPOS if unit == "all" else [unit]
    parts, Xs, dropped = [], [], {}
    s0 = 0
    for pi, r in enumerate(REPOS):
        if r not in repos:
            continue
        df = pd.read_parquet(os.path.join(root, tag(r), "choice_rows.parquet"))
        df = df.sort_values(["event_id", "chosen"], ascending=[True, False], kind="stable")
        sizes = df.groupby("event_id").size()
        dropped[r] = int((sizes != 8).sum())
        df = df[df.event_id.isin(sizes[sizes == 8].index)].reset_index(drop=True)
        x = scaled(df, "log")                                   # standardized within project
        x["is_pr"] = df.is_pr.values.astype(float); x["own_target"] = df.own_target.values.astype(float)
        M = len(df) // 8
        ch = df.chosen.values.astype(np.int64)
        assert (ch.reshape(M, 8)[:, 0] == 1).all() and ch.sum() == M, f"{r}: chosen row is not first / not one per set"
        assert (df.event_id.values.reshape(M, 8) == df.event_id.values.reshape(M, 8)[:, :1]).all(), f"{r}: set rows not contiguous"
        Xs.append(x[E5].values.reshape(M, 8, len(E5)))
        # object arrays: pandas 3 returns Arrow-backed strings (lessons log L19)
        tkey = np.asarray(np.asarray([r + "|"], dtype=object) + df.target.astype(np.int64).astype(str).to_numpy(dtype=object),
                          dtype=object)
        part = pd.DataFrame({"set": s0 + np.repeat(np.arange(1, M + 1), 8), "chosen": ch,
                             "tkey": tkey, "project": pi + 1})
        for c in E5:
            part[c] = x[c].values.astype(float)
        parts.append(part)
        s0 += M
    long = pd.concat(parts, ignore_index=True)
    codes, uniq = pd.factorize(np.asarray(long["tkey"], dtype=object))
    long.insert(2, "target", codes.astype(np.int64) + 1)
    X = np.concatenate(Xs)
    return long, X, dropped, np.asarray(uniq, dtype=object)


def pooled_fit(X, names):
    """The project's conditional logit; the chosen row is first in every set (y = 0)."""
    idx = [E5.index(c) for c in names]
    y = np.zeros(X.shape[0], dtype=int)
    b, H, ll = se._clogit(X[:, :, idx], y)
    return {"beta": {c: float(v) for c, v in zip(names, b)},
            "se_naive": {c: float(v) for c, v in zip(names, np.sqrt(np.diag(np.linalg.inv(H))))},
            "loglik": float(ll), "cond": float(np.linalg.cond(H))}


def appearance(long):
    a = long.groupby("target").size().to_numpy()
    c = long[long.chosen == 1].groupby("target").size().to_numpy()
    q = lambda v: {f"p{p}": float(np.percentile(v, p)) for p in (50, 75, 90, 99)} | {"max": int(v.max()), "mean": float(v.mean())}
    return {"targets": int(a.size), "ever_chosen": int(c.size), "never_chosen": int(a.size - c.size),
            "appearances": q(a), "share_appearing_once": float(np.mean(a == 1)),
            "chosen_among_ever_chosen": q(c), "share_chosen_once": float(np.mean(c == 1))}


# ---------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------

def _atomic_write(fn, data):
    tmp = f"{fn}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    for i in range(5):
        try:
            os.replace(tmp, fn); return
        except PermissionError:          # Windows / Dropbox only
            if i == 4:
                raise
            time.sleep(0.3)


def csv_bytes(long):
    buf = io.StringIO()
    long[["set", "chosen", "target", "project"] + E5].to_csv(buf, index=False, float_format="%.17g", lineterminator="\n")
    return buf.getvalue().encode("ascii")


def gz_bytes(raw):
    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, compresslevel=6, mtime=0) as g:
        g.write(raw)
    return out.getvalue()


def paths(out, unit):
    d = os.path.join(out, "export")
    t = tag(unit)
    return d, os.path.join(d, t + ".csv.gz"), os.path.join(d, t + ".json"), os.path.join(d, t + ".python.csv")


def md5_file(fn):
    h = hashlib.md5()
    with open(fn, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def export_ok(out, unit):
    """True if the unit's export is complete: python.csv present and the gz md5 matches it."""
    _, fgz, fjs, fpy = paths(out, unit)
    if not (os.path.exists(fgz) and os.path.exists(fjs) and os.path.exists(fpy)):
        return False
    ref = pd.read_csv(fpy, dtype=str, keep_default_na=False)
    m = ref[(ref.section == "md5") & (ref.name == "csv_gz")]
    return len(m) == 1 and m.value.iloc[0] == md5_file(fgz)


def export(unit, out, root=ROOT, force=False, refit_from_file=True):
    d, fgz, fjs, fpy = paths(out, unit)
    os.makedirs(d, exist_ok=True)
    if not force and export_ok(out, unit):
        print("export complete (skipped):", fpy); return json.load(open(fjs, encoding="utf-8"))
    t0 = time.time()
    long, X, dropped, uniq = load_unit(unit, root)
    return write_export(unit, out, long, X, dropped, t0, refit_from_file)


def write_export(unit, out, long, X, dropped, t0, refit_from_file=True, extra=None):
    """Write <tag>.csv.gz, <tag>.json, <tag>.python.csv for a loaded unit (also used for the
    simulated test unit in refit_reference.py). `dropped`: {project: sets dropped}."""
    d, fgz, fjs, fpy = paths(out, unit)
    os.makedirs(d, exist_ok=True)
    t_load = time.time() - t0
    S, N, q = X.shape[0], len(long), int(long.target.max())
    assert N == 8 * S and long.target.nunique() == q and long.target.min() == 1
    fits = {s: pooled_fit(X, E1 if s == "E1" else E5) for s in SPECS}
    keep, k = quick_keep(S)
    Xq = X[keep]
    fits_q = {s: pooled_fit(Xq, E1 if s == "E1" else E5) for s in SPECS}
    t_fit = time.time() - t0 - t_load
    raw = csv_bytes(long)
    gz = gz_bytes(raw)
    sha_csv = hashlib.sha256(raw).hexdigest(); md5_gz = hashlib.md5(gz).hexdigest()
    _atomic_write(fgz, gz)
    del raw
    t_write = time.time() - t0 - t_load - t_fit
    check = None
    if refit_from_file:                       # the fitted numbers come from the file R will read
        back = pd.read_csv(fgz, compression="gzip")
        Xb = back[E5].to_numpy(dtype=float).reshape(S, 8, len(E5))
        assert (back.chosen.to_numpy().reshape(S, 8)[:, 0] == 1).all()
        ff = {s: pooled_fit(Xb, E1 if s == "E1" else E5)["beta"] for s in SPECS}
        check = {"max_abs_diff_beta_file_vs_memory": max(abs(ff[s][c] - fits[s]["beta"][c]) for s in SPECS for c in ff[s]),
                 "max_abs_diff_X_file_vs_memory": float(np.abs(Xb - X).max())}
        if check["max_abs_diff_beta_file_vs_memory"] > 1e-8:
            raise SystemExit(f"export {unit}: fit on the written file differs from the fit in memory: {check}")
    per_project = {}
    for pi, r in enumerate(REPOS):
        s = long.project == pi + 1
        if s.any():
            lab = r if r in dropped else f"project{pi + 1}"          # test units have no repository
            per_project[lab] = {"rows": int(s.sum()), "strata": int(s.sum() // 8), "targets": int(long.target[s].nunique()),
                                "dropped_sets": dropped.get(r, 0)}
    info = {"unit": unit, "data_version": "primary (all choosers, log scaling)", "columns": ["set", "chosen", "target", "project"] + E5,
            "E1": E1, "E5": E5, "rows": N, "strata": S, "targets": q, "per_project": per_project,
            "dropped_sets": int(sum(dropped.values())), "md5_csv_gz": md5_gz, "sha256_csv": sha_csv,
            "csv_gz_bytes": len(gz), "quick": {"every_k": int(k), "strata": int(keep.sum()), "rule": "(set - 1) % k == 0"},
            "pooled": fits, "pooled_quick": fits_q, "file_check": check, "appearance": appearance(long),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
            "seconds": {"load": round(t_load, 1), "fits": round(t_fit, 1), "write": round(t_write, 1),
                        "total": round(time.time() - t0, 1)}}
    if extra:
        info.update(extra)
    _atomic_write(fjs, json.dumps(info, indent=1).encode("utf-8"))
    rows = [("unit", "name", unit), ("md5", "csv_gz", md5_gz), ("sha256", "csv", sha_csv),
            ("count", "rows", N), ("count", "strata", S), ("count", "targets", q),
            ("quick", "every_k", int(k)), ("quick", "strata", int(keep.sum())),
            ("columns", "E1", ";".join(E1)), ("columns", "E5", ";".join(E5))]
    for lab, F in (("", fits), ("_quick", fits_q)):
        for s in SPECS:
            for c, v in F[s]["beta"].items():
                rows.append((f"{s}_beta{lab}", c, repr(v)))
            for c, v in F[s]["se_naive"].items():
                rows.append((f"{s}_se{lab}", c, repr(v)))
            rows.append((f"{s}_loglik{lab}", "loglik", repr(F[s]["loglik"])))
    buf = io.StringIO()
    pd.DataFrame(rows, columns=["section", "name", "value"]).to_csv(buf, index=False, lineterminator="\n")
    _atomic_write(fpy, buf.getvalue().encode("utf-8"))
    print(f"export {unit}: rows {N}, strata {S}, targets {q}, dropped sets {info['dropped_sets']}, "
          f"{len(gz) / 1e6:.1f} MB, md5 {md5_gz}, {info['seconds']['total']} s -> {fgz}")
    return info


# ---------------------------------------------------------------------
# Status (what the R script left behind; see refit_fit.R for the file names)
# ---------------------------------------------------------------------

def result_files(out, unit, spec, quick=False):
    base = os.path.join(out, "fits", f"{tag(unit)}__{spec}{'__quick' if quick else ''}")
    return {"result": base + ".result.csv", "failed": base + ".failed.txt", "attempts": base + ".attempts",
            "rds": base + ".coxme.rds"}


def read_result(fn):
    r = pd.read_csv(fn, dtype=str, keep_default_na=False)
    if list(r.columns) != ["section", "name", "value"]:
        raise ValueError(f"{fn}: unexpected columns {list(r.columns)}")
    return r


def status_rows(out, quick=False):
    rows = []
    for u in UNITS:
        for s in SPECS:
            f = result_files(out, u, s, quick)
            att = int(open(f["attempts"]).read().strip() or 0) if os.path.exists(f["attempts"]) else 0
            st, note = "missing", ""
            if os.path.exists(f["result"]):
                try:
                    r = read_result(f["result"])
                    v = r[(r.section == "status") & (r.name == "status")].value
                    st = "complete" if len(v) == 1 and v.iloc[0] == "complete" else "unreadable"
                    w = r[(r.section == "flag")]
                    note = ";".join(f"{a}={b}" for a, b in zip(w.name, w.value) if b not in ("FALSE", "0", ""))
                except Exception as e:                      # noqa: BLE001
                    st, note = "unreadable", str(e)[:200]
            elif os.path.exists(f["failed"]):
                st = "exhausted" if att >= MAX_ATTEMPTS else "failed"
                note = open(f["failed"], encoding="utf-8", errors="replace").read().strip().splitlines()[0][:200]
            elif att > 0:
                st = "exhausted" if att >= MAX_ATTEMPTS else "killed_or_running"
                note = "attempt started, no result and no failure record (time limit, out of memory, or still running)"
            rows.append({"unit": u, "spec": s, "status": st, "attempts": att, "checkpoint_rds": os.path.exists(f["rds"]),
                         "note": note})
    return rows


def status(a):
    rows = status_rows(a.out, a.quick)
    for r in rows:
        print(f"{r['unit']:>27} {r['spec']}  {r['status']:<18} attempts {r['attempts']}  rds {str(r['checkpoint_rds']):<5} {r['note']}")
    n = {k: sum(r["status"] == k for r in rows) for k in ("complete", "failed", "exhausted", "killed_or_running", "missing", "unreadable")}
    print(f"fits: {n['complete']}/{len(rows)} complete, {n['failed']} failed, {n['exhausted']} exhausted, "
          f"{n['killed_or_running']} killed_or_running, {n['missing']} missing, {n['unreadable']} unreadable")
    ex = [u for u in UNITS if os.path.exists(paths(a.out, u)[3])]
    print(f"exports present: {len(ex)}/5 ({', '.join(tag(u) for u in ex)})")
    print("ALL COMPLETE" if n["complete"] == len(rows) else "NOT COMPLETE")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export"); p.add_argument("--unit", required=True, choices=UNITS + [tag(u) for u in UNITS])
    p.add_argument("--out", required=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("status"); p.add_argument("out"); p.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.cmd == "export":
        u = {tag(x): x for x in UNITS}.get(a.unit, a.unit)
        export(u, a.out, force=a.force)
    else:
        status(a)


if __name__ == "__main__":
    main()
