"""Collect raw within-tier fits into within_tier.csv / .json / .md (reads only the raw folder)."""
import csv, glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "..", "outputs", "round_b", "full", "within_tier")
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(W, "raw", "*.json")))]
units = []
for r in R:
    if r["unit"] not in units: units.append(r["unit"])
rec = {(r["unit"], r["tier"], r["estimator"]): r for r in R}
with open(os.path.join(W, "within_tier.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["unit", "tier", "n_actors", "n_events", "estimator", "stat", "value"])
    for r in R:
        h = [r["unit"], r["tier"], r["n_actors"], r["n_events"], r["estimator"]]
        if "error" in r: w.writerow(h + ["error", 1]); continue
        for k in ("beta", "sd", "fixed", "gamma"):
            for s, v in (r.get(k) or {}).items():
                nm = "pooled_beta" if (k == "beta" and r["estimator"] == "pooled_E1") else {"beta": "rs_mean", "sd": "rs_sd", "fixed": "rs_fixed", "gamma": "rs_gamma"}[k]
                w.writerow(h + [f"{nm}:{s}", v])
        w.writerow(h + ["converged", r.get("converged", "")]); w.writerow(h + ["seconds", r["seconds"]])
json.dump(R, open(os.path.join(W, "within_tier.json"), "w"))
STATS = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response"]
L = ["# Within-tier check (activity_tier)\n", "Gap = random-slope mean minus pooled E1 slope. Random slope = plain (logn=False), is_pr and own_target fixed.\n"]
summ = {}
for u in units:
    tiers = [t for t in ("all", "1", "2", "3") if (u, t, "random_slope") in rec and "error" not in rec[(u, t, "random_slope")]]
    L += [f"\n## {u}\n", "| tier | actors | events | pooled prior_edge | RS mean | RS SD | gap | converged |", "|---|---|---|---|---|---|---|---|"]
    gap = {}
    for t in tiers:
        p, s = rec[(u, t, "pooled_E1")], rec[(u, t, "random_slope")]
        gap[t] = s["beta"]["prior_edge"] - p["beta"]["prior_edge"]
        L.append(f"| {'whole' if t=='all' else t} | {s['n_actors']} | {s['n_events']} | {p['beta']['prior_edge']:.3f} | {s['beta']['prior_edge']:.3f} | {s['sd']['prior_edge']:.3f} | {gap[t]:.3f} | {s['converged']} |")
    ts = [t for t in tiers if t != "all"]
    if ts and "all" in gap:
        ne = np.array([rec[(u, t, "random_slope")]["n_events"] for t in ts], float); na = np.array([rec[(u, t, "random_slope")]["n_actors"] for t in ts], float)
        g = np.array([gap[t] for t in ts])
        ew, aw = (g * ne).sum() / ne.sum(), (g * na).sum() / na.sum()
        summ[u] = (ew, aw, gap["all"])
        L.append(f"\nWhole-unit gap {gap['all']:.3f}; within-tier gap event-weighted {ew:.3f} ({ew/gap['all']:.0%}), actor-weighted {aw:.3f} ({aw/gap['all']:.0%}).\n")
    L.append("\nOther statistics (pooled / RS mean / RS SD / gap), flagged where |gap| > 0.2 or sign differs:\n")
    for st in STATS[1:]:
        for t in tiers:
            p, s = rec[(u, t, "pooled_E1")]["beta"][st], rec[(u, t, "random_slope")]["beta"][st]
            if abs(s - p) > 0.2 or np.sign(s) != np.sign(p):
                L.append(f"- {st}, tier {'whole' if t=='all' else t}: pooled {p:.3f}, RS mean {s:.3f}, RS SD {rec[(u,t,'random_slope')]['sd'][st]:.3f}, gap {s-p:.3f}")
    L.append("\nFixed (is_pr, own_target): pooled / RS fixed")
    for t in tiers:
        p, s = rec[(u, t, "pooled_E1")]["beta"], rec[(u, t, "random_slope")]["fixed"]
        L.append(f"- tier {'whole' if t=='all' else t}: is_pr {p['is_pr']:.3f}/{s['is_pr']:.3f}, own_target {p['own_target']:.3f}/{s['own_target']:.3f}")
L.append("\nNot run: logn (volume-adjusted) fits; scikit-learn.")
open(os.path.join(W, "within_tier.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
