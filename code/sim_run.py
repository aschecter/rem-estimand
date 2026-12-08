"""
sim_run.py: work plan 2.5, cluster runner for the Phase 2 simulation (G2 design,
2026-11-10; failure handling revised 2026-11-11 after the audit).

Tasks are enumerated deterministically, so a Slurm array index picks one.

  main        one task per (cell, replication): one world, all estimators,
              exact truths, and the 2.7 concentration diagnostics.
              10 generating cells x 100 replications = 1,000 tasks.
              Mixture: 20 starts; K = 1-4 in S2 (S5 = the S2 worlds' mixture output),
              K = 1-3 in S1 and S3 (G2, 2026-11-10).
  boot_cheap  S2 and S3 cells, replications 0-49: actor bootstrap (B = 100) of
              pooled, interacted, capped, subgroup. 9 x 50 = 450 tasks.
  boot_rs     cells 5 (S2 SD 1, r2 0.5), 6 (S2 SD 1, r2 0.9) and 8 (S3 rho 0.5),
              replications 0-19: actor bootstrap (B = 50) of random_slope and
              random_slope_logn, in chunks of 10. 3 x 20 x 5 = 300 tasks (G2).

Failure handling (lessons log L9; audit 2026-11-11):
  - Each task writes one JSON file to <out>/<mode>/, checkpointed after every
    estimator (main) or resample (bootstrap), so a timeout loses one piece.
  - A file is "complete" only when every estimator succeeded and (main) the
    diagnostics were computed. Otherwise it is "partial".
  - Resubmitting resumes: finished pieces are kept; failed or missing pieces are
    rerun, at most MAX_ATTEMPTS times each. A task that is still partial exits
    with code 3, so it shows as FAILED in sacct.
  - Unconverged fits are results, not failures: they are recorded, counted by
    status_sim.py and carried by collect_sim.py, but not rerun (a rerun is
    deterministic and would not change them).

Usage:
  python sim_run.py --mode main --task 7 --out /scratch/$USER/ormsim
  python sim_run.py --mode main --list                         # task count
  python sim_run.py --mode main --tasks-file pilot_main.txt    # array index -> listed task id
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
import numpy as np

import sim_semisynth as ss
import sim_estimators as se

REPS = 100
BOOT_CHEAP_REPS, BOOT_RS_REPS, B_CHEAP, B_RS, RS_CHUNK = 50, 20, 100, 50, 10
BOOT_RS_CELLS = (5, 6, 8)
MAX_ATTEMPTS = 3
QUICK = os.environ.get("ORMSIM_QUICK") == "1"       # laptop wiring test only: tiny settings
if QUICK:
    B_CHEAP, RS_CHUNK = 2, 1
CHEAP = ("pooled", "interacted", "capped", "subgroup")
RS = ("random_slope", "random_slope_logn")
FAIL_TEST = os.environ.get("ORMSIM_FAIL")           # wiring test: name of an estimator to force-fail once


def cells():
    out = []
    for cell, grid in ss.SIM_GRID.items():
        for j, pars in enumerate(grid):
            out.append((len(out), cell, pars))
    return out          # 0: S1, 1-6: S2, 7-9: S3


def tasks(mode):
    C = cells()
    if mode == "main":
        return [(ci, r, None) for ci, _, _ in C for r in range(REPS)]
    boot_cells = [ci for ci, cell, _ in C if cell in ("S2", "S3")]
    if mode == "boot_cheap":
        return [(ci, r, None) for ci in boot_cells for r in range(BOOT_CHEAP_REPS)]
    if mode == "boot_rs":
        return [(ci, r, ch) for ci in BOOT_RS_CELLS for r in range(BOOT_RS_REPS) for ch in range(B_RS // RS_CHUNK)]
    raise ValueError(mode)


def task_file(mode, ci, r, chunk):
    return f"c{ci:02d}_r{r:03d}" + ("" if chunk is None else f"_k{chunk:02d}") + ".json"


def world_seed(ci, r):
    return 1_000_003 * (ci + 1) + r


def _arr(v):
    return np.round(v, 5).tolist() if isinstance(v, np.ndarray) else v


def _extra(nm, cell=None):
    if nm == "mixture":
        if QUICK:
            return {"Ks": (1, 2), "starts": 2}
        return {"Ks": (1, 2, 3, 4) if cell == "S2" else (1, 2, 3), "starts": 20}
    if nm.startswith("random_slope") and QUICK:
        return {"max_iter": 2, "S": 16}
    return {}


def fit_one(nm, X, y, actor, w_actor, label_actor, seed=0, cell=None):
    """One estimator. Never raises: an error is returned in the result (lessons log L9)."""
    t = time.time()
    try:
        if FAIL_TEST == nm and not os.environ.get("_ORMSIM_FAILED"):
            os.environ["_ORMSIM_FAILED"] = "1"
            raise RuntimeError("forced failure (ORMSIM_FAIL wiring test)")
        r = se.ESTIMATORS[nm](X=X, y=y, actor=actor, w_actor=w_actor, label_actor=label_actor,
                              seed=seed, **_extra(nm, cell))
        if nm == "mixture":
            r = {str(K): {"beta": _arr(v["beta"]), "pi": _arr(v["pi"]), "loglik": v["loglik"],
                          "bic": v["bic"], "n_near": v["n_near"], "ari_min_near": v["ari_min_near"],
                          "class_weighted_mean": _arr(v["class_weighted_mean"]),
                          "partition": v["partition"].tolist()} for K, v in r.items()}
        else:
            r = {k: _arr(v) for k, v in r.items()}
    except Exception:
        r = {"error": traceback.format_exc(limit=3)}
    r["seconds"] = round(time.time() - t, 1)
    return r


def run_estimators(names, X, y, actor, w_actor, label_actor, seed=0, cell=None):
    return {nm: fit_one(nm, X, y, actor, w_actor, label_actor, seed, cell) for nm in names}


def resample(base, world, rng):
    """Actor bootstrap: draw actors with replacement; duplicates become new actors."""
    D = len(base.n)
    pick = rng.integers(0, D, D)
    bounds = np.searchsorted(base.actor, np.arange(D + 1))
    idx = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in pick])
    new_actor = np.repeat(np.arange(D), base.n[pick])
    return base.X[idx], world["y"][idx], new_actor, base.w[pick], world["label"][pick]


def diagnostics(base, world, e1):
    """Work plan 2.7: first-order vs. exact actor weights at the true E1 (frame §3 remark)."""
    from phase1_numcheck import approximations
    th, act = world["theta"], base.actor
    e1 = np.asarray(e1, float)
    ap = approximations(base.X, th[act], act, e1)
    D, P = len(base.n), len(e1)
    W = {"first": ap["W"].reindex(range(D)).fillna(0.0), "exact": ap["W_exact"].reindex(range(D)).fillna(0.0)}
    out = {"first_order_minus_E1": _arr(ap["first"] - e1),
           "second_order_minus_E1": _arr(ap["second"] - e1),
           "exact_identity_minus_E1": _arr(ap["exact"] - e1),
           "weight_corr_first_exact": [float(np.corrcoef(W["first"][j], W["exact"][j])[0, 1]) for j in range(P)]}
    for tag, Wt in W.items():
        for q in (0.01, 0.05, 0.10):
            k = max(1, int(round(q * D)))
            out[f"top{int(q * 100)}pct_share_{tag}"] = [float(np.sort(Wt[j].values)[::-1][:k].sum()) for j in range(P)]
        out[f"actors_for_50pct_{tag}"] = [int((np.cumsum(np.sort(Wt[j].values)[::-1]) < 0.5).sum() + 1) for j in range(P)]
        out[f"label1_share_{tag}"] = [float(Wt[j].values[world["label"] == 1].sum()) for j in range(P)]
        if world["cls"].std() > 0:
            out[f"classB_share_{tag}"] = [float(Wt[j].values[world["cls"] == 1].sum()) for j in range(P)]
    return out


def _save(res, fn):
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, fn)


def _boot_ok(bt, names):
    return bt is not None and all(n in bt and "error" not in bt[n] for n in names)


def status_of(res):
    """'complete' only if every required piece succeeded."""
    mode = res["mode"]
    if mode == "main":
        est = res.get("est", {})
        ok = (all(n in est and "error" not in est[n] for n in se.ESTIMATORS)
              and "truth" in res and "diag" in res and "error" not in res["diag"])
    else:
        names = CHEAP if mode == "boot_cheap" else RS
        B = B_CHEAP if mode == "boot_cheap" else RS_CHUNK
        boot = res.get("boot", [])
        ok = len(boot) == B and all(_boot_ok(bt, names) for bt in boot)
    return "complete" if ok else "partial"


def _yhash(y):
    v = np.asarray(y[:20000], dtype=np.int64)
    return int((v * np.arange(1, len(v) + 1)).sum() % 1_000_000_007)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "boot_cheap", "boot_rs"], required=True)
    ap.add_argument("--task", type=int, default=None, help="0-based; default $SLURM_ARRAY_TASK_ID - 1")
    ap.add_argument("--tasks-file", default=None, help="file of 0-based task ids; the array index picks a line")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "sim"))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    T = tasks(a.mode)
    if a.list:
        print(len(T)); return
    k = a.task if a.task is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]) - 1
    if a.tasks_file:
        k = [int(x) for x in open(a.tasks_file).read().split()][k]
    ci, r, chunk = T[k]
    _, cell, pars = cells()[ci]
    odir = os.path.join(a.out, a.mode); os.makedirs(odir, exist_ok=True)
    fn = os.path.join(odir, task_file(a.mode, ci, r, chunk))
    res = json.load(open(fn)) if os.path.exists(fn) else None
    if res is not None and res.get("status") == "complete":
        print("complete", fn); return
    t0 = time.time()
    base = ss.load_base()
    world = ss.make_world(base, cell, pars, world_seed(ci, r))
    yh = _yhash(world["y"])
    if res is None or res.get("y_hash") != yh:      # new task, or the world changed under it: start over
        res = {"mode": a.mode, "cell_index": ci, "cell": cell, "pars": pars, "rep": r, "chunk": chunk,
               "seed": world_seed(ci, r), "y_hash": yh, "describe": ss.describe(base, world),
               "attempts": {}, "status": "partial"}
    res["runs"] = res.get("runs", 0) + 1
    if a.mode == "main":
        if "truth" not in res:
            res["truth"] = {kk: _arr(v) for kk, v in ss.truths(base, world).items()}
            res["true_class"] = world["cls"].tolist(); res["label"] = world["label"].tolist()
            _save(res, fn)
        if "diag" not in res or "error" in res["diag"]:
            try:
                res["diag"] = diagnostics(base, world, res["truth"]["E1"])
            except Exception:
                res["diag"] = {"error": traceback.format_exc(limit=3)}
            _save(res, fn)
        est = res.setdefault("est", {})
        for nm in se.ESTIMATORS:
            if nm in est and "error" not in est[nm]:
                continue
            n_att = res["attempts"].get(nm, 0)
            if n_att >= MAX_ATTEMPTS:
                continue
            est[nm] = fit_one(nm, base.X, world["y"], base.actor, base.w, world["label"], seed=r, cell=cell)
            res["attempts"][nm] = n_att + 1
            _save(res, fn)                                  # checkpoint after every estimator
    else:
        names, B = (CHEAP, B_CHEAP) if a.mode == "boot_cheap" else (RS, RS_CHUNK)
        boot = res.setdefault("boot", [None] * B)
        for b in range(B):
            if _boot_ok(boot[b], names):
                continue
            key = str(b); n_att = res["attempts"].get(key, 0)
            if n_att >= MAX_ATTEMPTS:
                continue
            rng = np.random.default_rng([world_seed(ci, r), 7, 0 if chunk is None else chunk + 1, b])
            Xb, yb, ab, wb, lb = resample(base, world, rng)
            boot[b] = run_estimators(names, Xb, yb, ab, wb, lb, seed=b)
            res["attempts"][key] = n_att + 1
            _save(res, fn)                                  # checkpoint after every resample
    res["status"] = status_of(res)
    res["seconds_last_run"] = round(time.time() - t0, 1)
    _save(res, fn)
    print(res["status"], fn, res["seconds_last_run"], "s")
    if res["status"] != "complete":
        sys.exit(3)


if __name__ == "__main__":
    main()
