"""Within-tier heterogeneity check (laptop, small). Usage:
  PYTHONUTF8=1 OMP_NUM_THREADS=1 python gh_within_tier.py UNIT [--logn] [--tiers 1,2,3,all]
Fits, per tier of d.meta['activity_tier'] and for the whole unit: pooled E1 (gh_fits.p_pooled) and the
plain random slope (gh_fits.p_random_slope(d, False, seed0)); optionally the logn version.
Results are appended to outputs/round_b/full/within_tier/raw/<unit>__<tier>__<est>.json (one file per fit)."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gh_fits as G

OUT = os.path.join(HERE, "..", "outputs", "round_b", "full", "within_tier", "raw")


def subset(d, actor_idx):
    """Data object for a set of actors, each once, actor codes re-sorted 0..k-1."""
    actor_idx = np.sort(np.asarray(actor_idx))
    bounds = np.searchsorted(d.actor, np.arange(len(d.n) + 1))
    idx = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in actor_idx])
    b = G.Data()
    b.X, b.y = d.X[idx], d.y[idx]
    b.n = d.n[actor_idx]
    b.actor = np.repeat(np.arange(len(actor_idx)), b.n)
    b.meta = d.meta.iloc[actor_idx]; b.project = d.project[actor_idx]
    b.actors = [d.actors[i] for i in actor_idx]
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("unit"); ap.add_argument("--logn", action="store_true")
    ap.add_argument("--tiers", default="all,1,2,3"); ap.add_argument("--skip-rs", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seed0 = 20261116 + 1000 * G.UNITS.index(a.unit)
    d = G.load(a.unit, "primary")
    lab = np.asarray(d.meta["activity_tier"].values)
    for t in a.tiers.split(","):
        sub = d if t == "all" else subset(d, np.flatnonzero(lab == int(t)))
        ests = [] if a.skip_rs else [("pooled_E1", None), ("random_slope", False)]
        if a.skip_rs:
            ests = [("pooled_E1", None)]
        if a.logn:
            ests.append(("random_slope_logn", True))
        for est, logn in ests:
            fn = os.path.join(OUT, f"{G.tag(a.unit)}__{t}__{est}.json")
            if os.path.exists(fn):
                print("have", fn); continue
            t0 = time.time()
            try:
                r = G.p_pooled(sub, G.E1) if logn is None else G.p_random_slope(sub, logn, seed0)
            except Exception:
                import traceback; r = {"error": traceback.format_exc(limit=4)}
            r["seconds"] = round(time.time() - t0, 1)
            r.update(unit=a.unit, tier=t, estimator=est, n_actors=len(sub.n), n_events=int(sub.n.sum()), seed=seed0)
            json.dump(r, open(fn, "w"))
            print(a.unit, t, est, len(sub.n), int(sub.n.sum()), r["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
