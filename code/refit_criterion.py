"""Frame 6.1 criterion for the target random-intercept refit: does a core coefficient change sign,
or shift by more than its actor-bootstrap CI half-width (from the full GitHub run)?
  python code/refit_criterion.py outputs/refit_full/ormr_collected outputs/round_b/full/tables/divergence_long.csv outputs/refit_full/refit_criterion.csv
"""
import csv, glob, os, sys
fits, boot, out = sys.argv[1:4]
UNIT = {"all": "all", "pytorch__pytorch": "pytorch/pytorch", "home-assistant__core": "home-assistant/core",
        "scikit-learn__scikit-learn": "scikit-learn/scikit-learn", "rust-lang__rust": "rust-lang/rust"}
hw = {}
for r in csv.DictReader(open(boot, encoding="utf-8")):
    if r["piece"] in ("pooled_E1", "pooled_E5") and r["key"] == "beta" and r["ci_lo"]:
        hw[(r["unit"], r["piece"][-2:], r["stat"])] = ((float(r["ci_hi"]) - float(r["ci_lo"])) / 2, float(r["estimate"]), float(r["boot_se"]))
rows = []
for f in sorted(glob.glob(os.path.join(fits, "fits", "*.result.csv"))):
    tag, spec = os.path.basename(f).replace(".result.csv", "").rsplit("__", 1)
    d = {}
    for r in csv.DictReader(open(f, encoding="utf-8")):
        d.setdefault(r["section"], {})[r["name"]] = r["value"]
    u = UNIT[tag]
    for s in d["plain_beta"]:
        p, m = float(d["plain_beta"][s]), float(d["me_beta"][s])
        h, est, se = hw[(u, spec, s)]
        assert abs(est - p) < 1e-3, (u, spec, s, est, p)
        rows.append(dict(unit=u, spec=spec, stat=s, plain=round(p, 4), random_intercept=round(m, 4), shift=round(m - p, 4),
                         boot_half_width=round(h, 4), shift_over_half_width=round(abs(m - p) / h, 2),
                         exceeds_half_width=abs(m - p) > h, sign_change=(p * m < 0),
                         ri_sd=round(float(d["me"]["sigma2"]) ** 0.5, 3) if "sigma2" in d["me"] else "",
                         profile_not_max=d["flag"].get("profile_not_max", "")))
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
print("me keys:", sorted(d["me"])[:18])
for (u, spec), g in __import__("itertools").groupby(rows, key=lambda r: (r["unit"], r["spec"])):
    g = list(g)
    print(f"\n{u} {spec}: flagged {sum(r['exceeds_half_width'] or r['sign_change'] for r in g)} of {len(g)}")
    for r in g:
        mark = ("SIGN " if r["sign_change"] else "") + ("EXCEEDS" if r["exceeds_half_width"] else "")
        print(f"  {r['stat']:14s} {r['plain']:8.3f} -> {r['random_intercept']:8.3f}  shift {r['shift']:+.3f}  half-width {r['boot_half_width']:.3f}  ratio {r['shift_over_half_width']:.2f}  {mark}")
