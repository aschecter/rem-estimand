"""
sim_smoke.py: work plan 2.3, standing checks and a one-cell smoke world.

  null   S1 (homogeneous): every estimator should agree with the single slope,
         random-slope SDs should be near 0, BIC should prefer K = 1, and
         label subgroups should not differ (lessons log L0, L13)
  smoke  S3 at rho = 0.5: each estimator should land on its own estimand
  s2     S2 at sd = 1, r2 = 0.5: E1 != E2; capped / random slopes move toward E2

Usage: python sim_smoke.py [--repos pytorch__pytorch] [--starts 5] [--skip-random-slope]
Writes outputs/sim_smoke/<world>.json and a summary table.
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np

import sim_semisynth as ss
import sim_estimators as se

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs", "sim_smoke")


def run_world(base, cell, pars, seed, starts, skip_rs):
    t0 = time.time()
    w = ss.make_world(base, cell, pars, seed)
    tr = ss.truths(base, w)
    res = {"cell": cell, "pars": pars, "seed": seed, "describe": ss.describe(base, w),
           "truth": {k: np.round(v, 4).tolist() for k, v in tr.items()}, "est": {}, "seconds": {}}
    args = dict(X=base.X, y=w["y"], actor=base.actor, w_actor=base.w, label_actor=w["label"])
    for name, fn in se.ESTIMATORS.items():
        if skip_rs and name == "random_slope":
            continue
        t = time.time()
        try:
            r = fn(**args, **({"starts": starts, "Ks": (1, 2, 3)} if name == "mixture" else {}))
        except Exception as e:            # record, do not die (lessons log L9)
            r = {"error": repr(e)}
        res["seconds"][name] = round(time.time() - t, 1)
        if name == "mixture" and "error" not in r:
            r = {K: {"beta": np.round(v["beta"], 3).tolist(), "pi": np.round(v["pi"], 3).tolist(),
                     "bic": round(v["bic"], 1), "loglik": round(v["loglik"], 1),
                     "ari_min_near": round(v["ari_min_near"], 3), "n_near": v["n_near"],
                     "ari_vs_class": round(se._ari(v["partition"], w["cls"]), 3) if w["cls"].std() > 0 else None,
                     "ari_vs_label": round(se._ari(v["partition"], w["label"]), 3)}
                 for K, v in r.items()}
        else:
            r = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
        res["est"][name] = r
        print(f"  {cell} {name}: {res['seconds'][name]}s", flush=True)
    res["seconds"]["total"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=["pytorch__pytorch"])
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--skip-random-slope", action="store_true")
    ap.add_argument("--worlds", nargs="+", default=["null", "smoke", "s2"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    base = ss.load_base(tuple(a.repos))
    print(f"base: {len(base.n)} actors, {base.n.sum():,} events, repos {a.repos}", flush=True)
    spec = {"null": ("S1", {}), "smoke": ("S3", {"rho": 0.5}), "s2": ("S2", {"sd": 1.0, "r2": 0.5})}
    for wname in a.worlds:
        cell, pars = spec[wname]
        res = run_world(base, cell, pars, 20261109, a.starts, a.skip_random_slope)
        json.dump(res, open(os.path.join(OUT, f"{wname}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
