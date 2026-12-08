"""
sim_confirm.py: ORM confirmation round C (2026-11-30). Confirms at scale the single-world
diagnosis of random_slope_logn's E2 bias in the S2 cells (diagnose_logn.py; ledger A028).

In S2 the generator ties each focal slope to w = standardized log BURN-IN activity; the
estimator `random_slope_logn` adjusts for z = standardized log MODEL-PERIOD event count.
corr(z, w) = 0.81 and E[w | z] is convex, so the estimator is misspecified there. On one world,
giving the estimator w removed the bias. This round repeats that on 25 replications per cell.

Cells (indices as in sim_run.cells()): 2, 3, 5, 6 (S2 with r2 > 0) and 4 (S2 sd 1, r2 0: a null,
where the z-world equals the round A world). Replications 0-24, with round A's world seeds
(sim_run.world_seed) and fit seed = replication. 5 x 25 = 125 tasks.

Worlds per task:
  A  the round A world: ss.make_world(base, cell, pars, world_seed(ci, r)).
  Z  the "z-world": the same seed and draws, generator moderator z (std. log model-period count,
     over all actors, ddof 0, as diagnose_logn.py) in place of w.
Pieces per task (each checkpointed; a task is complete only when every piece succeeded):
  B_logn_w     world A; random_slope_logn with moderator w (= base.w, used as given)
  C_logn_z     world Z; default random_slope_logn (moderator z)
  C_rs         world Z; default random_slope
  D_logn_long  world A, replications 0-9 only; default random_slope_logn run on to 120
               iterations, par_tol 1e-5, objective stop off (diagnose_logn.py's long run)
Variant A (default random_slope_logn on world A) is not refit: it is in round A's est.csv
(estimator random_slope_logn, same cell_index and rep). Each task stores world A's seed and
y hash (sim_run._yhash) to line it up.

Per world the task stores: seed, y hash, n actors, n events, the true E2 (mean true theta per
statistic), and the oracle OLS of true theta on z and on w for the two focal statistics
(intercept, slope, residual SD with ddof 0). Per fit: E2, gamma, sd, converged, iterations (None
for random_slope, which does not report them), seconds.

Failure handling as sim_s4.py / gh_fits.py (lessons log L9, L17): checkpoint after every piece;
resubmitting resumes partial tasks (failed or missing pieces rerun, at most MAX_ATTEMPTS each); a
task still partial exits with code 3. Unconverged fits are results, not failures. D_logn_long is
expected to report converged False (it runs to the 120-iteration cap unless par_tol 1e-5 is met).

  python sim_confirm.py run --task 7 --out /scratch/$USER/ormc_out    (default task: $SLURM_ARRAY_TASK_ID - 1)
  python sim_confirm.py run --tasks-file ../pilot_tasks.txt --out ...  (array index picks a listed task id)
  python sim_confirm.py status <out>
  python sim_confirm.py collect <out> <dest> [--present-only]

Environment: CONFIRM_QUICK=1 (wiring test: tiny iteration counts and draws),
CONFIRM_FAIL=<piece> (force that piece to fail once per process).
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sim_semisynth as ss
import sim_estimators as se
import sim_run as sr

QUICK = os.environ.get("CONFIRM_QUICK") == "1"
FAIL_TEST = os.environ.get("CONFIRM_FAIL")
CELLS = (2, 3, 4, 5, 6)
REPS = 25
LONG_REPS = 10
MAX_ATTEMPTS = 3
STATS = ss.STATS
FOC = [STATS.index(s) for s in ss.FOCAL]           # prior_edge, popularity
ALL_PIECES = ("B_logn_w", "C_logn_z", "C_rs", "D_logn_long")
LONG = dict(max_iter=120, par_tol=1e-5, use_obj_stop=False)


def tasks():
    return [(ci, r) for ci in CELLS for r in range(REPS)]


def pieces(r):
    return list(ALL_PIECES) if r < LONG_REPS else list(ALL_PIECES[:3])


def task_file(ci, r):
    return f"c{ci:02d}_r{r:03d}.json"


def _cell(ci):
    _, cell, pars = sr.cells()[ci]
    return cell, pars


def _list(v):
    return None if v is None else np.asarray(v, dtype=float).tolist()


def log_count_z(base):
    """z = standardized log model-period event count over all actors (ddof 0), as diagnose_logn.py.
    Every base actor has events, so this equals random_slope_logn's internal z bit for bit."""
    if (base.n <= 0).any():
        raise RuntimeError("base has actors without events; z convention would differ from the estimator's")
    z = np.log(base.n)
    return (z - z.mean()) / z.std()


# ---------------------------------------------------------------------
# Worlds and fits
# ---------------------------------------------------------------------

def world_info(base, world, z, w):
    th = world["theta"]
    D = len(base.n)
    out = {"seed": int(world["seed"]), "y_hash": int(sr._yhash(world["y"])), "n_actors": int(D),
           "n_events": int(len(world["y"])), "true_E2": _list(th.mean(0))}
    for lab, m in (("z", z), ("w", w)):
        Zm = np.column_stack([np.ones(D), m])
        c = np.linalg.lstsq(Zm, th, rcond=None)[0]
        res = th - Zm @ c
        out[f"ols_{lab}"] = {"intercept": _list(c[0][FOC]), "slope": _list(c[1][FOC]),
                             "resid_sd": _list(res.std(0)[FOC])}
    return out


def _quick(piece):
    if not QUICK:
        return LONG if piece == "D_logn_long" else {}
    return {"S": 16, "max_iter": 3, "par_tol": 1e-5, "use_obj_stop": False} if piece == "D_logn_long" \
        else {"S": 16, "max_iter": 2}


def fit_piece(piece, ctx):
    """One piece. Never raises: an error is returned in the result (lessons log L9)."""
    base, r = ctx["base"], ctx["rep"]
    t0 = time.time()
    try:
        if FAIL_TEST == piece and not os.environ.get("_CONFIRM_FAILED"):
            os.environ["_CONFIRM_FAILED"] = "1"
            raise RuntimeError("forced failure (CONFIRM_FAIL wiring test)")
        kw = _quick(piece)
        if piece == "B_logn_w":
            f = se.random_slope_logn(base.X, ctx["yA"], base.actor, seed=r, z=base.w, report_iters=True, **kw)
        elif piece == "C_logn_z":
            f = se.random_slope_logn(base.X, ctx["yZ"], base.actor, seed=r, report_iters=True, **kw)
        elif piece == "D_logn_long":
            f = se.random_slope_logn(base.X, ctx["yA"], base.actor, seed=r, report_iters=True, **kw)
        elif piece == "C_rs":
            f = se.random_slope(base.X, ctx["yZ"], base.actor, seed=r, **kw)
        else:
            raise ValueError(piece)
        if piece == "C_rs":
            out = {"E2": _list(f["E2"]), "gamma": None, "sd": _list(f["random_slope_sd"]),
                   "converged": bool(f["random_slope_converged"]), "iters": None}
        else:
            out = {"E2": _list(f["E2"]), "gamma": _list(f["random_slope_logn_gamma"]),
                   "sd": _list(f["random_slope_logn_sd"]), "converged": bool(f["random_slope_logn_converged"]),
                   "iters": int(f["random_slope_logn_iters"])}
        out["settings"] = {k: v for k, v in kw.items()}
    except Exception:
        out = {"error": traceback.format_exc(limit=4)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _save(res, fn):
    tmp = fn + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    for i in range(5):                                   # Windows can hold the old file briefly
        try:
            os.replace(tmp, fn); return
        except PermissionError:
            if i == 4:
                raise
            time.sleep(0.2)


def _load(fn):
    with open(fn, encoding="utf-8") as f:
        return json.load(f)


def _ok(fit):
    return fit is not None and "error" not in fit


def status_of(res):
    fits = res.get("fits", {})
    return "complete" if all(_ok(fits.get(p)) for p in pieces(res["rep"])) else "partial"


def run(a):
    T = tasks()
    k = a.task if a.task is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]) - 1
    if a.tasks_file:
        with open(a.tasks_file) as f:
            k = [int(x) for x in f.read().split()][k]
    ci, r = T[k]
    cell, pars = _cell(ci)
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, task_file(ci, r))
    res = _load(fn) if os.path.exists(fn) else None
    if res is not None and bool(res.get("quick")) != QUICK:
        print("task file written in the other mode (CONFIRM_QUICK); starting it over:", fn)
        res = None
    if res is not None and res.get("status") == "complete":
        print("complete", fn); return
    t0 = time.time()
    base = ss.load_base()
    z = log_count_z(base)
    seed = sr.world_seed(ci, r)
    WA = ss.make_world(base, cell, pars, seed)
    WZ = ss.make_world(base, cell, pars, seed, moderator=z)
    infoA, infoZ = world_info(base, WA, z, base.w), world_info(base, WZ, z, base.w)
    if res is None or res.get("worlds", {}).get("A", {}).get("y_hash") != infoA["y_hash"] \
            or res.get("worlds", {}).get("Z", {}).get("y_hash") != infoZ["y_hash"]:
        # new task, or a world changed under it: start over
        res = {"task": k, "cell_index": ci, "cell": cell, "pars": pars, "rep": r, "fit_seed": r,
               "quick": QUICK, "lineup": {"round_a_estimator": "random_slope_logn", "cell_index": ci, "rep": r,
                                         "world_seed": seed, "y_hash": infoA["y_hash"]},
               "worlds": {"A": infoA, "Z": infoZ}, "attempts": {}, "fits": {}, "status": "partial"}
        _save(res, fn)
    res["runs"] = res.get("runs", 0) + 1
    ctx = dict(base=base, rep=r, yA=WA["y"], yZ=WZ["y"])
    for piece in pieces(r):
        if _ok(res["fits"].get(piece)):
            continue
        n_att = res["attempts"].get(piece, 0)
        if n_att >= MAX_ATTEMPTS:
            continue
        res["fits"][piece] = fit_piece(piece, ctx)
        res["attempts"][piece] = n_att + 1
        _save(res, fn)                                   # checkpoint after every piece
        print(f"  {piece}: {'error' if 'error' in res['fits'][piece] else 'ok'} "
              f"{res['fits'][piece]['seconds']} s", flush=True)
    res["status"] = status_of(res)
    res["seconds_last_run"] = round(time.time() - t0, 1)
    _save(res, fn)
    print(res["status"], fn, res["seconds_last_run"], "s")
    if res["status"] != "complete":
        sys.exit(3)


# ---------------------------------------------------------------------
# Status and collection ("all files present" is not done: lessons log L17)
# ---------------------------------------------------------------------

def scan(out):
    rows = []
    for k, (ci, r) in enumerate(tasks()):
        fn = os.path.join(out, task_file(ci, r))
        row = dict(task=k, cell_index=ci, rep=r, res=None, failed=[])
        if not os.path.exists(fn):
            rows.append(dict(row, status="missing")); continue
        try:
            res = _load(fn)
        except Exception:
            rows.append(dict(row, status="unreadable")); continue
        st = status_of(res)
        failed = [p for p in pieces(r) if not _ok(res["fits"].get(p))]
        if st == "partial" and failed and all(res["attempts"].get(p, 0) >= MAX_ATTEMPTS for p in failed):
            st = "exhausted"
        rows.append(dict(row, status=st, res=res, failed=failed))
    return rows


def summary_lines(rows):
    n = {s: sum(x["status"] == s for x in rows) for s in ("complete", "partial", "exhausted", "missing", "unreadable")}
    unconv, quick = {}, 0
    for x in rows:
        res = x["res"] or {}
        quick += bool(res.get("quick"))
        for p, f in res.get("fits", {}).items():
            if _ok(f) and not f.get("converged", True):
                unconv[p] = unconv.get(p, 0) + 1
    lines = [f"confirm: {n['complete']}/{len(rows)} complete, {n['partial']} partial, {n['exhausted']} exhausted, "
             f"{n['missing']} missing, {n['unreadable']} unreadable",
             f"unconverged fits by piece {unconv} (D_logn_long is expected to be unconverged: it runs to the "
             f"120-iteration cap unless par_tol 1e-5 is met)"]
    if quick:
        lines.append(f"WARNING: {quick} task files were written in CONFIRM_QUICK wiring-test mode")
    for x in rows:
        if x["status"] in ("partial", "exhausted"):
            tag = "EXHAUSTED" if x["status"] == "exhausted" else "retryable"
            lines.append(f"   {tag}: {task_file(x['cell_index'], x['rep'])} (task {x['task']}) {x['failed']}")
        elif x["status"] == "unreadable":
            lines.append(f"   unreadable: {task_file(x['cell_index'], x['rep'])} (task {x['task']})")
    lines.append("ALL COMPLETE" if n["complete"] == len(rows) else
                 "NOT COMPLETE: resubmit the array to fill partial/missing tasks")
    return lines


def status(a):
    print("\n".join(summary_lines(scan(a.out))))


def collect(a):
    rows = scan(a.out)
    if a.present_only:
        rows = [x for x in rows if x["status"] != "missing"]
    os.makedirs(a.dest, exist_ok=True)
    head = ["cell_index", "cell", "pars", "rep"]

    def h(res):
        return [res["cell_index"], res["cell"], json.dumps(res["pars"]), res["rep"]]

    with open(os.path.join(a.dest, "status.csv"), "w", newline="", encoding="utf-8") as fs, \
            open(os.path.join(a.dest, "est.csv"), "w", newline="", encoding="utf-8") as fe, \
            open(os.path.join(a.dest, "worlds.csv"), "w", newline="", encoding="utf-8") as fw, \
            open(os.path.join(a.dest, "errors.csv"), "w", newline="", encoding="utf-8") as fr:
        ws, we, ww, wr = csv.writer(fs), csv.writer(fe), csv.writer(fw), csv.writer(fr)
        ws.writerow(["task", "cell_index", "rep", "status", "runs", "seconds_last_run", "attempts", "failed", "quick"])
        we.writerow(head + ["piece", "key", "stat", "value"])
        ww.writerow(head + ["world", "key", "stat", "value"])
        wr.writerow(["cell_index", "rep", "piece", "attempts", "error"])
        for x in rows:
            res = x["res"] or {}
            ws.writerow([x["task"], x["cell_index"], x["rep"], x["status"], res.get("runs"),
                         res.get("seconds_last_run"), json.dumps(res.get("attempts", {})), " ".join(x["failed"]),
                         int(bool(res.get("quick")))])
            if not res:
                continue
            for wk, info in res.get("worlds", {}).items():
                for key in ("seed", "y_hash", "n_actors", "n_events"):
                    ww.writerow(h(res) + [wk, key, "", info[key]])
                for j, v in enumerate(info["true_E2"]):
                    ww.writerow(h(res) + [wk, "true_E2", STATS[j], v])
                for lab in ("z", "w"):
                    for part, vals in info[f"ols_{lab}"].items():
                        for j, v in zip(FOC, vals):
                            ww.writerow(h(res) + [wk, f"ols_{lab}_{part}", STATS[j], v])
            for p in ALL_PIECES:
                fit = res.get("fits", {}).get(p)
                if fit is None:
                    continue
                if "error" in fit:
                    wr.writerow([res["cell_index"], res["rep"], p, res["attempts"].get(p), fit["error"]]); continue
                for key in ("E2", "gamma", "sd"):
                    if fit.get(key) is not None:
                        for j, v in enumerate(fit[key]):
                            we.writerow(h(res) + [p, key, STATS[j], v])
                we.writerow(h(res) + [p, "converged", "", int(bool(fit["converged"]))])
                we.writerow(h(res) + [p, "iters", "", "" if fit.get("iters") is None else fit["iters"]])
                we.writerow(h(res) + [p, "seconds", "", fit["seconds"]])
    lines = summary_lines(scan(a.out))
    with open(os.path.join(a.dest, "problems.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("collected into", a.dest)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--task", type=int, default=None)
    p.add_argument("--tasks-file", default=None); p.add_argument("--out", required=True); p.set_defaults(fn=run)
    p = sub.add_parser("status"); p.add_argument("out"); p.set_defaults(fn=status)
    p = sub.add_parser("collect"); p.add_argument("out"); p.add_argument("dest")
    p.add_argument("--present-only", action="store_true"); p.set_defaults(fn=collect)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
