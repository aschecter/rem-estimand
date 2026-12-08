"""S4 (frame §5; work plan 2.6): baseline-rate differences only, equal slopes.

Initiation side. Actors differ ONLY in baseline rate (world W3 adds a slope on
recent activity that is common to every actor). The true slope on an actor's
cumulative activity is zero for everyone. Two estimator families are fit:

  naive      focal-actor conditional logit mixture (mrem_core), built as in the
             earlier pipeline: risk set = initiator + up to 7 actors active in
             the past 30 days; statistics log1p(prior total), log1p(prior 7 days)
  intensity  actor-intensity mixture (mrem_intensity): class baseline, with and
             without gamma frailty

Generator and builders follow Data and Analysis/sim_rate_heterogeneity.py and
sim_intensity_validation.py (2026-10-21), at GitHub-like scale: 553 actors,
122 days (the Mar-Jun 2024 modeled period), and, in W2 and W3, the real events-
per-actor of the pytorch + home-assistant choosers (outputs/s4_base/n_events.csv).

Worlds (100 replications each):
  W0  equal rates (control: both families should report nothing)
  W1  three rate classes, shares .75/.20/.05, expected events 40/160/640
  W2  continuous rates with the real activity skew
  W3  W2 plus a common self-excitation slope of 0.5 on log1p(7-day count)

Each task = one world x replication. It checkpoints after every piece (one
estimator family at one K). A task is complete only when every piece succeeded;
resubmitting resumes it (MAX_ATTEMPTS per piece). Lessons log L9, L17.

  python sim_s4.py run --task 7 --out /scratch/$USER/orms4
  python sim_s4.py status  <out>
  python sim_s4.py collect <out> <dest> [--present-only]
"""
import argparse, csv, json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..", "Data and Analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
import mrem_core as mc
import mrem_intensity as mi

QUICK = os.environ.get("S4_QUICK") == "1"          # laptop wiring test only
FAIL_TEST = os.environ.get("S4_FAIL")              # wiring test: piece name to force-fail once
REPS = 100
DAYS = 122.0
BINS_PER_DAY = 96
RECENT_DAYS, ACTIVE_DAYS, N_ALT, MIN_EVENTS = 7.0, 30.0, 7, 30
K_MAX = 2 if QUICK else 4
NAIVE_STARTS = 2 if QUICK else 10
INT_STARTS = 2 if QUICK else 6
MAX_ATTEMPTS = 3
BASE_SEED = 20261116
WORLDS = [
    ("W0", dict(kind="equal", delta=0.0)),
    ("W1", dict(kind="classes", shares=[0.75, 0.20, 0.05], events=[40, 160, 640], delta=0.0)),
    ("W2", dict(kind="skew", delta=0.0)),
    ("W3", dict(kind="skew", delta=0.5)),
]
FAMILIES = ("naive", "int_nf", "int_fr")
PIECES = [f"{f}_K{K}" for f in FAMILIES for K in range(1, K_MAX + 1)]


def real_counts():
    fn = os.path.join(HERE, "..", "outputs", "s4_base", "n_events.csv")
    n = np.loadtxt(fn, dtype=float, skiprows=1)
    return n[:60] if QUICK else n


def tasks():
    return [(wi, r) for wi in range(len(WORLDS)) for r in range(REPS)]


def world_seed(wi, r):
    return BASE_SEED + 1000 * wi + r


# ---------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------

def make_world(wi, r):
    """Returns event times (days), actor ids, true class, log expected events."""
    name, cfg = WORLDS[wi]
    rng = np.random.default_rng(world_seed(wi, r))
    n_real = real_counts()
    D = len(n_real)
    days = 30.0 if QUICK else DAYS
    cls = np.zeros(D, dtype=int)
    if cfg["kind"] == "equal":
        target = np.full(D, n_real.mean())
    elif cfg["kind"] == "classes":
        cls = rng.choice(len(cfg["shares"]), size=D, p=cfg["shares"])
        target = np.asarray(cfg["events"], float)[cls]
    else:
        target = rng.permutation(n_real)
    rate = target / DAYS                                   # events per day at stationarity
    delta = cfg["delta"]
    base = rate / (1.0 + RECENT_DAYS * rate) ** delta      # so that rate ~ base * (1 + n7)^delta
    n_bins = int(days * BINS_PER_DAY)
    win = int(RECENT_DAYS * BINS_PER_DAY)
    ring = np.zeros((win, D), dtype=np.int64)
    recent = np.zeros(D, dtype=np.int64)
    lam0 = base / BINS_PER_DAY
    times, actors = [], []
    for b in range(n_bins):
        lam = lam0 * (1.0 + recent) ** delta if delta else lam0
        n = rng.poisson(lam)
        nz = np.nonzero(n)[0]
        if len(nz):
            a = np.repeat(nz, n[nz])
            times.append((b + rng.random(len(a))) / BINS_PER_DAY)
            actors.append(a)
        slot = b % win
        recent -= ring[slot]; ring[slot] = n; recent += n
    times = np.concatenate(times); actors = np.concatenate(actors)
    o = np.argsort(times, kind="mergesort")
    return dict(times=times[o], actors=actors[o], cls=cls, log_target=np.log(target), D=D, days=days,
                delta=delta, name=name)


def keep_actors(world):
    """Same actor set for both estimator families: at least MIN_EVENTS events."""
    counts = np.bincount(world["actors"], minlength=world["D"])
    keep = np.nonzero(counts >= (5 if QUICK else MIN_EVENTS))[0]
    remap = -np.ones(world["D"], dtype=int); remap[keep] = np.arange(len(keep))
    m = remap[world["actors"]] >= 0
    return keep, world["times"][m], remap[world["actors"][m]], counts[keep]


# ---------------------------------------------------------------------
# Naive focal-actor data (as sim_rate_heterogeneity.build_init; raw scale kept)
# ---------------------------------------------------------------------

def build_naive(t, a, Dk, rng):
    M = len(t)
    tot = np.zeros((M, Dk), dtype=np.int32); rec = np.zeros((M, Dk), dtype=np.int32)
    act = np.zeros((M, Dk), dtype=bool)
    for i in range(Dk):
        ti = t[a == i]
        hi = np.searchsorted(ti, t, side="left")           # events strictly before t
        tot[:, i] = hi
        rec[:, i] = hi - np.searchsorted(ti, t - RECENT_DAYS, side="left")
        act[:, i] = (hi - np.searchsorted(ti, t - ACTIVE_DAYS, side="left")) > 0
    rows, chosen, dev, offsets = [], [], [], [0]
    for m in range(M):
        f = a[m]
        cand = np.flatnonzero(act[m]); cand = cand[cand != f]
        if len(cand) == 0:
            continue
        if len(cand) > N_ALT:
            cand = rng.choice(cand, N_ALT, replace=False)
        mem = np.concatenate(([f], cand))
        rows.append(np.column_stack([np.log1p(tot[m, mem]), np.log1p(rec[m, mem])]))
        chosen.append(offsets[-1]); dev.append(f); offsets.append(offsets[-1] + len(mem))
    X = np.vstack(rows)
    scale = X.std(axis=0)
    X = (X - X.mean(axis=0)) / scale
    init = mc.CondLogitData(X=X, offsets=np.asarray(offsets), chosen_idx=np.asarray(chosen),
                            group_dev=np.asarray(dev), n_groups=len(chosen), n_predictors=2,
                            n_devs=Dk, predictor_names=["z_log_total", "z_log_recent"])
    Z = np.zeros((2 * Dk, 1)); off = np.arange(0, 2 * Dk + 1, 2)      # null choice side
    choice = mc.CondLogitData(X=Z, offsets=off, chosen_idx=off[:-1].copy(), group_dev=np.arange(Dk),
                              n_groups=Dk, n_predictors=1, n_devs=Dk, predictor_names=["null"])
    return init, choice, scale


def _spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else None


def _class_rows(resp, n_events, cls):
    hard = resp.argmax(axis=1); K = resp.shape[1]
    return dict(sizes=np.bincount(hard, minlength=K).tolist(),
                median_events=[float(np.median(n_events[hard == k])) if (hard == k).any() else None
                               for k in range(K)],
                ari_vs_class=(mi.ari(cls, hard) if K > 1 and len(np.unique(cls)) > 1 else None))


def fit_naive(K, ctx):
    init, choice, scale, pa = ctx["init"], ctx["choice"], ctx["scale"], ctx["pooled_alpha"]
    out = {}
    if K == 1:
        al = pa[None, :]; resp = np.ones((init.D, 1)); ll = None; conv = True; pi = [1.0]
        ll = float(mc.cond_logit_loglik_per_group(pa, init.X, init.offsets, init.chosen_idx).sum())
        if len(np.unique(ctx["cls"])) > 1:           # true labels as hard responsibilities
            out["true_label_alpha_raw"] = {
                int(k): (mc.fit_class_mstep(init.X, init.offsets, init.chosen_idx, init.group_dev,
                                            (ctx["cls"] == k).astype(float), pa.copy()) / scale).tolist()
                for k in np.unique(ctx["cls"])}
    else:
        fit = mc.run_em_multistart(choice, init, K, np.zeros(1), pa, n_starts=NAIVE_STARTS,
                                   seed=ctx["seed"] + K, verbose=False)
        al = fit.alphas.T; resp = fit.responsibilities; ll = float(fit.obs_loglik)
        conv = bool(fit.converged); pi = fit.pi.tolist()
    n_par = K * 2 + (K - 1)
    out.update(K=K, loglik=ll, bic=-2 * ll + np.log(init.D) * n_par, pi=pi, converged=conv,
               alpha_total=(al[:, 0] / scale[0]).tolist(), alpha_recent=(al[:, 1] / scale[1]).tolist(),
               spearman_lograte_alpha_total=(_spearman(ctx["log_target"], resp @ (al[:, 0] / scale[0]))
                                             if K > 1 else None),
               **_class_rows(resp, ctx["n_events"], ctx["cls"]))
    return out


def fit_intensity(K, frailty, ctx):
    data = ctx["idata"]
    pooled = ctx.setdefault(f"pooled_{frailty}", mi.pooled_start(data, frailty))
    fit = mi.run_em(None, data, K, frailty=frailty, n_starts=INT_STARTS, seed=ctx["seed"] + K,
                    pooled=pooled, keep_all=True)
    p = fit.init_params
    rep = mi.reproducibility(fit.starts)
    return dict(K=K, loglik=float(fit.obs_loglik), bic=float(mi.bic(fit, data.D)), pi=fit.pi.tolist(),
                converged=bool(fit.converged), n_unconverged_starts=int(rep["n_unconverged"]),
                n_near=int(rep["n_near"]), ari_min_near=float(rep["min_ari"]),
                gamma=p[:, 0].tolist(), alpha_total=p[:, 1].tolist(), alpha_recent=p[:, 2].tolist(),
                theta=(np.exp(p[:, 3]).tolist() if frailty else None),
                spearman_lograte_alpha_total=(_spearman(ctx["log_target"], fit.responsibilities @ p[:, 1])
                                              if K > 1 else None),
                **_class_rows(fit.responsibilities, ctx["n_events"], ctx["cls"]))


def fit_piece(piece, ctx):
    fam, K = piece.rsplit("_K", 1); K = int(K)
    t0 = time.time()
    try:
        if FAIL_TEST == piece and not os.environ.get("_S4_FAILED"):
            os.environ["_S4_FAILED"] = "1"; raise RuntimeError("forced failure (wiring test)")
        if fam == "naive":
            if "init" not in ctx:
                ctx["init"], ctx["choice"], ctx["scale"] = build_naive(ctx["t"], ctx["a"], ctx["Dk"],
                                                                      np.random.default_rng(ctx["seed"] + 99))
                _, ctx["pooled_alpha"] = mc.fit_pooled_init(ctx["choice"], ctx["init"])
            out = fit_naive(K, ctx)
        else:
            if "idata" not in ctx:
                ctx["idata"] = mi.build_intensity_data(ctx["t"], ctx["a"], ctx["Dk"], t_end=ctx["days"],
                                                       entry=0.0, standardize=False)
            out = fit_intensity(K, fam == "int_fr", ctx)
    except Exception:
        out = {"error": traceback.format_exc(limit=4)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _save(res, fn):
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    for i in range(5):                                   # Windows can hold the old file briefly
        try:
            os.replace(tmp, fn); return
        except PermissionError:
            if i == 4:
                raise
            time.sleep(0.2)


def status_of(res):
    fits = res.get("fits", {})
    return "complete" if all(p in fits and "error" not in fits[p] for p in PIECES) else "partial"


def task_file(wi, r):
    return f"w{wi}_r{r:03d}.json"


def run(a):
    T = tasks()
    k = a.task if a.task is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]) - 1
    if a.tasks_file:
        k = [int(x) for x in open(a.tasks_file).read().split()][k]
    wi, r = T[k]
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, task_file(wi, r))
    res = json.load(open(fn)) if os.path.exists(fn) else None
    if res is not None and res.get("status") == "complete":
        print("complete", fn); return
    t0 = time.time()
    w = make_world(wi, r)
    keep, t, act, n_events = keep_actors(w)
    whash = int(round(float(w["times"][:20000].sum()) * 1e6)) % 1_000_000_007
    if res is None or res.get("world_hash") != whash:
        res = {"world": w["name"], "world_index": wi, "rep": r, "seed": world_seed(wi, r), "world_hash": whash,
               "delta": w["delta"], "n_actors_all": int(w["D"]), "n_events_all": int(len(w["times"])),
               "n_actors": int(len(keep)), "n_events": int(len(t)),
               "events_per_actor_median": float(np.median(n_events)), "events_per_actor_max": int(n_events.max()),
               "top5pct_event_share": float(np.sort(n_events)[::-1][:max(1, len(keep) // 20)].sum() / n_events.sum()),
               "true_class_sizes": np.bincount(w["cls"][keep]).tolist(),
               "attempts": {}, "fits": {}, "status": "partial"}
        _save(res, fn)
    res["runs"] = res.get("runs", 0) + 1
    ctx = dict(t=t, a=act, Dk=len(keep), days=w["days"], seed=world_seed(wi, r), cls=w["cls"][keep],
               log_target=w["log_target"][keep], n_events=n_events)
    for piece in PIECES:
        if piece in res["fits"] and "error" not in res["fits"][piece]:
            continue
        n_att = res["attempts"].get(piece, 0)
        if n_att >= MAX_ATTEMPTS:
            continue
        res["fits"][piece] = fit_piece(piece, ctx)
        res["attempts"][piece] = n_att + 1
        _save(res, fn)                                   # checkpoint after every piece
    res["status"] = status_of(res)
    res["seconds_last_run"] = round(time.time() - t0, 1)
    _save(res, fn)
    print(res["status"], fn, res["seconds_last_run"], "s")
    if res["status"] != "complete":
        sys.exit(3)


# ---------------------------------------------------------------------
# Status and collection ("all files present" is not done: L17)
# ---------------------------------------------------------------------

def scan(out):
    rows = []
    for wi, r in tasks():
        fn = os.path.join(out, task_file(wi, r))
        if not os.path.exists(fn):
            rows.append(dict(world_index=wi, rep=r, status="missing", res=None)); continue
        try:
            res = json.load(open(fn))
        except Exception:
            rows.append(dict(world_index=wi, rep=r, status="unreadable", res=None)); continue
        st = status_of(res)
        if st == "partial" and all(res["attempts"].get(p, 0) >= MAX_ATTEMPTS for p in PIECES
                                   if p not in res["fits"] or "error" in res["fits"][p]):
            st = "exhausted"
        rows.append(dict(world_index=wi, rep=r, status=st, res=res))
    return rows


def summary_lines(rows):
    n = {s: sum(x["status"] == s for x in rows) for s in ("complete", "partial", "exhausted", "missing", "unreadable")}
    unconv = {}
    for x in rows:
        for p, f in (x["res"] or {}).get("fits", {}).items():
            if "error" not in f and (not f.get("converged", True) or f.get("n_unconverged_starts", 0) > 0):
                unconv[p] = unconv.get(p, 0) + 1
    lines = [f"s4: {n['complete']}/{len(rows)} complete, {n['partial']} partial, {n['exhausted']} exhausted, "
             f"{n['missing']} missing, {n['unreadable']} unreadable; fits with an unconverged start {unconv}"]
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
    with open(os.path.join(a.dest, "status.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["world_index", "rep", "status", "runs", "seconds_last_run"])
        for x in rows:
            r = x["res"] or {}
            w.writerow([x["world_index"], x["rep"], x["status"], r.get("runs"), r.get("seconds_last_run")])
    wcols = ["world", "world_index", "rep", "seed", "delta", "n_actors_all", "n_events_all", "n_actors", "n_events",
             "events_per_actor_median", "events_per_actor_max", "top5pct_event_share", "true_class_sizes"]
    fcols = ["world", "rep", "family", "K", "class", "pi", "size", "median_events", "gamma", "alpha_total",
             "alpha_recent", "theta", "loglik", "bic", "converged", "n_unconverged_starts", "n_near",
             "ari_min_near", "ari_vs_class", "spearman_lograte_alpha_total", "seconds"]
    with open(os.path.join(a.dest, "worlds.csv"), "w", newline="") as fw, \
            open(os.path.join(a.dest, "fits.csv"), "w", newline="") as ff, \
            open(os.path.join(a.dest, "errors.csv"), "w", newline="") as fe, \
            open(os.path.join(a.dest, "true_label.csv"), "w", newline="") as ft:
        ww, wf, we, wt = csv.writer(fw), csv.writer(ff), csv.writer(fe), csv.writer(ft)
        ww.writerow(wcols); wf.writerow(fcols); we.writerow(["world", "rep", "piece", "attempts", "error"])
        wt.writerow(["world", "rep", "true_class", "alpha_total", "alpha_recent"])
        for x in rows:
            res = x["res"]
            if not res:
                continue
            ww.writerow([json.dumps(res[c]) if isinstance(res.get(c), list) else res.get(c) for c in wcols])
            for p, fit in res.get("fits", {}).items():
                if "error" in fit:
                    we.writerow([res["world"], res["rep"], p, res["attempts"].get(p), fit["error"]]); continue
                fam = p.rsplit("_K", 1)[0]
                for k, al in (fit.get("true_label_alpha_raw") or {}).items():
                    wt.writerow([res["world"], res["rep"], k, al[0], al[1]])
                for c in range(fit["K"]):
                    g = lambda key: None if fit.get(key) is None else fit[key][c]
                    wf.writerow([res["world"], res["rep"], fam, fit["K"], c, g("pi"), g("sizes"), g("median_events"),
                                 g("gamma"), g("alpha_total"), g("alpha_recent"), g("theta"), fit["loglik"],
                                 fit["bic"], int(fit["converged"]), fit.get("n_unconverged_starts"),
                                 fit.get("n_near"), fit.get("ari_min_near"), fit.get("ari_vs_class"),
                                 fit.get("spearman_lograte_alpha_total"), fit["seconds"]])
    lines = summary_lines(scan(a.out))
    open(os.path.join(a.dest, "problems.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--task", type=int, default=None)
    p.add_argument("--tasks-file", default=None); p.add_argument("--out", required=True); p.set_defaults(fn=run)
    p = sub.add_parser("status"); p.add_argument("out"); p.set_defaults(fn=status)
    p = sub.add_parser("collect"); p.add_argument("out"); p.add_argument("dest")
    p.add_argument("--present-only", action="store_true"); p.set_defaults(fn=collect)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
