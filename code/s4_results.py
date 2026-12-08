"""
s4_results.py: work plan 2.6, results tables for the S4 simulation (frame §5, corollary b).

Pure tabulation of the collected CSVs and raw task JSONs written by code/sim_s4.py; no model
fitting, nothing imported from the results folder.

  PYTHONUTF8=1 python -I code/s4_results.py <s4_full_dir> <out_dir>

<s4_full_dir> holds s4_collected/ (fits.csv, worlds.csv, true_label.csv, status.csv, errors.csv,
problems.txt), s4/ (400 raw task JSONs w{wi}_r{rep:03d}.json) and s4_sacct.txt.
Writes <out_dir>/tables/*.csv and <out_dir>/summary.md. Text in summary.md between the NOTES
markers is kept when the file is regenerated (hand-written reading of the tables).

Field meanings (sim_s4.py):
  fits.csv one row per (world, rep, family, K, class). alpha_total / alpha_recent are the class
    slopes on log1p(prior total events) and log1p(events in the past 7 days), raw log1p scale
    (naive: standardized fit divided by the column SD). gamma = class log baseline (intensity
    only); theta = exp(log frailty shape), bounded at 1e4 by mrem_intensity.LOG_THETA_BOUNDS.
    size / median_events: hard (argmax) class size and the median realized event count of those
    actors. converged: the best start (naive K = 1 is the pooled fit, always 1).
    n_unconverged_starts / n_near / ari_min_near: intensity only (mrem_intensity.reproducibility:
    n_near = DISTINCT modes other than the best within 50 nats). ari_vs_class: W1 only.
    spearman_lograte_alpha_total: actor-level, between the actor's log expected events and its
    posterior-mean cumulative slope (resp @ class slopes); ranks by double argsort (no tie
    averaging). In W0 the expected events are constant, so the ranks are the actor index order.
    loglik: naive K = 1 is the focal-actor (initiation) log-likelihood only; naive K >= 2 is
    mrem_core.run_em obs_loglik, which also contains the null choice side (one 2-alternative group
    per actor with X = 0, i.e. -n_actors*ln 2). This script adds n_actors*ln 2 back for the naive
    K >= 2 rows where log-likelihoods are compared across K (columns *_corr).
"""
from __future__ import annotations
import argparse, csv, json, os, re, site, sys
sys.path.append(site.getusersitepackages())        # -I drops user site; pandas lives there
import numpy as np
import pandas as pd

WORLDS = ["W0", "W1", "W2", "W3"]
DELTA = {"W0": 0.0, "W1": 0.0, "W2": 0.0, "W3": 0.5}
FAMILIES = ["naive", "int_nf", "int_fr"]
KS = [1, 2, 3, 4]
PIECES = [f"{f}_K{K}" for f in FAMILIES for K in KS]
REPS = 100
DAYS = 122.0
W1_EVENTS = [40.0, 160.0, 640.0]
STATS = {"total": "alpha_total", "recent": "alpha_recent"}
THETA_BOUND = 1e4
CS = [0.05, 0.1, 0.5, 1.0]             # opposing-slope margins (raw log1p scale)
C_MAIN = 0.1
MIN_SIZE = 5                            # classes with at least this many hard-assigned actors
LN2 = np.log(2.0)


def truth(world, stat):
    return 0.0 if stat == "total" else DELTA[world]


def q(x, p):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.quantile(x, p)) if len(x) else np.nan


# ---------------------------------------------------------------------
# 1. Integrity
# ---------------------------------------------------------------------

def expected_fit_rows(res):
    """Rows exactly as sim_s4.collect writes them (strings, csv.writer conventions)."""
    s = lambda v: "" if v is None else str(v)
    rows = []
    for p, fit in res.get("fits", {}).items():
        if "error" in fit:
            continue
        fam = p.rsplit("_K", 1)[0]
        for c in range(fit["K"]):
            g = lambda key: None if fit.get(key) is None else fit[key][c]
            rows.append([s(v) for v in [res["world"], res["rep"], fam, fit["K"], c, g("pi"), g("sizes"),
                                        g("median_events"), g("gamma"), g("alpha_total"), g("alpha_recent"),
                                        g("theta"), fit["loglik"], fit["bic"], int(fit["converged"]),
                                        fit.get("n_unconverged_starts"), fit.get("n_near"),
                                        fit.get("ari_min_near"), fit.get("ari_vs_class"),
                                        fit.get("spearman_lograte_alpha_total"), fit["seconds"]]])
    return rows


def integrity(base, raw, out):
    col = os.path.join(base, "s4_collected")
    checks = []
    add = lambda name, value, ok, src: checks.append(dict(check=name, value=value, ok=ok, source=src))

    files = sorted(f for f in os.listdir(os.path.join(base, "s4")) if f.endswith(".json"))
    exp = [f"w{wi}_r{r:03d}.json" for wi in range(4) for r in range(REPS)]
    add("raw task JSONs present", len(files), files == exp, "s4/*.json vs w{0-3}_r{000-099}")
    keys = [(res["world_index"], res["rep"]) for res in raw.values()]
    add("each world x rep once (JSON headers)", len(set(keys)), len(set(keys)) == 400 and len(keys) == 400,
        "s4/*.json world_index, rep")
    st = [res.get("status") for res in raw.values()]
    add("JSON status == complete", sum(x == "complete" for x in st), all(x == "complete" for x in st), "s4/*.json status")
    ok_pieces = sum(all(p in res["fits"] and "error" not in res["fits"][p] for p in PIECES) for res in raw.values())
    add("tasks with all 12 pieces present and error-free", ok_pieces, ok_pieces == 400, "s4/*.json fits")
    att = sorted({v for res in raw.values() for v in res["attempts"].values()})
    add("attempt values per piece", ",".join(map(str, att)), att == [1], "s4/*.json attempts")
    runs = sorted({res.get("runs") for res in raw.values()})
    add("runs per task", ",".join(map(str, runs)), runs == [1], "s4/*.json runs")
    hdr_ok = all(res["world"] == WORLDS[res["world_index"]] and res["delta"] == DELTA[res["world"]]
                 and res["seed"] == 20261116 + 1000 * res["world_index"] + res["rep"] for res in raw.values())
    add("world name, delta and seed match sim_s4 WORLDS/world_seed", 400 if hdr_ok else "mismatch", hdr_ok,
        "s4/*.json world, delta, seed")

    # fits.csv: full string-level comparison, row by row, in collect order
    with open(os.path.join(col, "fits.csv"), newline="") as f:
        rd = list(csv.reader(f))
    body = rd[1:]
    expected = [row for wi in range(4) for r in range(REPS) for row in expected_fit_rows(raw[(wi, r)])]
    n_match = sum(a == b for a, b in zip(body, expected))
    add("fits.csv rows", len(body), len(body) == 12000, "s4_collected/fits.csv")
    add("fits.csv rows identical (string level, every column) to rows rebuilt from JSON", n_match,
        n_match == len(expected) == len(body), "fits.csv vs s4/*.json (FULL check)")

    # worlds.csv
    wcols = ["world", "world_index", "rep", "seed", "delta", "n_actors_all", "n_events_all", "n_actors", "n_events",
             "events_per_actor_median", "events_per_actor_max", "top5pct_event_share", "true_class_sizes"]
    with open(os.path.join(col, "worlds.csv"), newline="") as f:
        wr = list(csv.reader(f))
    wexp = [[json.dumps(raw[(wi, r)][c]) if isinstance(raw[(wi, r)].get(c), list) else str(raw[(wi, r)].get(c))
             for c in wcols] for wi in range(4) for r in range(REPS)]
    nm = sum(a == b for a, b in zip(wr[1:], wexp))
    add("worlds.csv rows identical to JSON headers", nm, nm == 400 and wr[0] == wcols, "worlds.csv vs s4/*.json (FULL)")

    # true_label.csv
    with open(os.path.join(col, "true_label.csv"), newline="") as f:
        tl = list(csv.reader(f))[1:]
    texp = [[res["world"], str(res["rep"]), k, str(al[0]), str(al[1])]
            for wi in range(4) for r in range(REPS) for res in [raw[(wi, r)]]
            for p, fit in res["fits"].items() for k, al in (fit.get("true_label_alpha_raw") or {}).items()]
    nm = sum(a == b for a, b in zip(tl, texp))
    add("true_label.csv rows identical to JSON naive_K1.true_label_alpha_raw", nm,
        nm == len(texp) == len(tl) == 300, "true_label.csv vs s4/*.json (FULL)")
    tl_worlds = sorted({r[0] for r in tl})
    add("worlds with true-label rows", ",".join(tl_worlds), tl_worlds == ["W1"], "true_label.csv world")

    # status.csv
    with open(os.path.join(col, "status.csv"), newline="") as f:
        sr = list(csv.reader(f))[1:]
    sexp = [[str(wi), str(r), raw[(wi, r)]["status"], str(raw[(wi, r)]["runs"]), str(raw[(wi, r)]["seconds_last_run"])]
            for wi in range(4) for r in range(REPS)]
    nm = sum(a == b for a, b in zip(sr, sexp))
    add("status.csv rows identical to JSON (status, runs, seconds_last_run)", nm, nm == 400, "status.csv vs s4/*.json")
    with open(os.path.join(col, "errors.csv"), newline="") as f:
        er = list(csv.reader(f))
    add("errors.csv data rows", len(er) - 1, len(er) == 1, "s4_collected/errors.csv")
    prob = open(os.path.join(col, "problems.txt"), encoding="utf-8").read().strip().replace("\n", " | ")
    add("problems.txt", prob, "ALL COMPLETE" in prob, "s4_collected/problems.txt")

    # recompute problems.txt's unconverged dict from the JSONs
    unconv = {}
    for res in raw.values():
        for p, fit in res["fits"].items():
            if not fit.get("converged", True) or (fit.get("n_unconverged_starts") or 0) > 0:
                unconv[p] = unconv.get(p, 0) + 1
    add("fits with >= 1 unconverged start, recomputed from JSON", json.dumps(dict(sorted(unconv.items()))),
        True, "s4/*.json n_unconverged_starts, converged")

    # BIC recomputation
    fits = pd.read_csv(os.path.join(col, "fits.csv"))
    worlds = pd.read_csv(os.path.join(col, "worlds.csv"))
    f1 = fits[fits["class"] == 0].merge(worlds[["world", "rep", "n_actors"]], on=["world", "rep"])
    npar = np.where(f1.family == "naive", 3 * f1.K - 1,
                    np.where(f1.family == "int_fr", 2 * f1.K + 2 * f1.K + f1.K - 1, f1.K + 2 * f1.K + f1.K - 1))
    err = np.abs(f1.bic - (-2 * f1.loglik + np.log(f1.n_actors) * npar))
    add("max |stored BIC - (-2 loglik + log(n_actors) * n_par)|", f"{err.max():.2e}", err.max() < 1e-6,
        "fits.csv bic, loglik; worlds.csv n_actors; n_par naive 3K-1, int_nf 4K-1, int_fr 5K-1")
    ps = fits.groupby(["world", "rep", "family", "K"]).agg(pi=("pi", "sum"), size=("size", "sum"))
    ps = ps.reset_index().merge(worlds[["world", "rep", "n_actors"]], on=["world", "rep"])
    add("max |sum pi - 1| per fit", f"{np.abs(ps.pi - 1).max():.2e}", np.abs(ps.pi - 1).max() < 1e-8, "fits.csv pi")
    add("fits whose hard sizes sum to n_actors", int((ps["size"] == ps.n_actors).sum()),
        bool((ps["size"] == ps.n_actors).all()), "fits.csv size; worlds.csv n_actors")
    pd.DataFrame(checks).to_csv(os.path.join(out, "integrity_checks.csv"), index=False)
    return pd.DataFrame(checks)


def world_table(worlds, out):
    rows = []
    for w in WORLDS:
        d = worlds[worlds.world == w]
        row = dict(world=w, reps=len(d), delta=d.delta.iloc[0])
        for c in ["n_actors_all", "n_events_all", "n_actors", "n_events", "events_per_actor_median",
                  "events_per_actor_max", "top5pct_event_share"]:
            row[f"{c}_min"] = d[c].min(); row[f"{c}_mean"] = round(d[c].mean(), 3); row[f"{c}_max"] = d[c].max()
        row["dropped_below_30_mean"] = round((d.n_actors_all - d.n_actors).mean(), 2)
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, "design_worlds.csv"), index=False)
    # W1 kept true-class sizes
    d = worlds[worlds.world == "W1"].copy()
    cs = np.array([json.loads(x) for x in d.true_class_sizes])
    w1 = pd.DataFrame(dict(true_class=[0, 1, 2], expected_events=W1_EVENTS,
                           expected_size_of_553=[0.75 * 553, 0.20 * 553, 0.05 * 553],
                           kept_size_mean=cs.mean(0).round(2), kept_size_min=cs.min(0), kept_size_max=cs.max(0)))
    w1.to_csv(os.path.join(out, "design_w1_true_class_sizes.csv"), index=False)
    return t, w1


# ---------------------------------------------------------------------
# Per-fit summaries
# ---------------------------------------------------------------------

def order_classes(fits):
    """Rank classes within (world, rep, family, K) by median_events (NaN last), then gamma, then index."""
    f = fits.copy()
    f["_me"] = f.median_events.fillna(np.inf)
    f["_g"] = f.gamma.fillna(0.0)
    f = f.sort_values(["world", "rep", "family", "K", "_me", "_g", "class"])
    f["rank"] = f.groupby(["world", "rep", "family", "K"]).cumcount()
    return f.drop(columns=["_me", "_g"])


def spearman(x, y):
    x = pd.Series(x).rank().values; y = pd.Series(y).rank().values
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def per_fit(fits, worlds):
    """One row per (world, rep, family, K)."""
    nact = worlds.set_index(["world", "rep"]).n_actors
    rows = []
    for (w, r, fam, K), g in fits.groupby(["world", "rep", "family", "K"], sort=False):
        row = dict(world=w, rep=r, family=fam, K=K, loglik=g.loglik.iloc[0], bic=g.bic.iloc[0],
                   converged=g.converged.iloc[0], n_unconverged_starts=g.n_unconverged_starts.iloc[0],
                   n_near=g.n_near.iloc[0], ari_min_near=g.ari_min_near.iloc[0], ari_vs_class=g.ari_vs_class.iloc[0],
                   spearman_stored=g.spearman_lograte_alpha_total.iloc[0], seconds=g.seconds.iloc[0],
                   n_actors=nact[(w, r)])
        row["loglik_corr"] = row["loglik"] + (row["n_actors"] * LN2 if fam == "naive" and K > 1 else 0.0)
        npar = 3 * K - 1 if fam == "naive" else (5 * K - 1 if fam == "int_fr" else 4 * K - 1)
        row["bic_corr"] = -2 * row["loglik_corr"] + np.log(row["n_actors"]) * npar
        big = g[g["size"] >= MIN_SIZE]
        for s, colname in STATS.items():
            tr = truth(w, s)
            v = g[colname].values; vb = big[colname].values
            row[f"wmean_{s}"] = float((g.pi * g[colname]).sum())
            row[f"range_{s}"] = float(v.max() - v.min())
            row[f"range5_{s}"] = float(vb.max() - vb.min()) if len(vb) else np.nan
            row[f"min_{s}"] = float(v.min()); row[f"max_{s}"] = float(v.max())
            for c in CS:
                row[f"opp_{s}_{c}"] = bool(v.max() > tr + c and v.min() < tr - c)
                row[f"opp5_{s}_{c}"] = bool(len(vb) and vb.max() > tr + c and vb.min() < tr - c)
                row[f"dev5_{s}_{c}"] = bool(len(vb) and np.abs(vb - tr).max() > c)
        gg = g[g["size"] > 0]
        row["classlevel_spearman_total_vs_median_events"] = spearman(gg.alpha_total, gg.median_events) if K > 1 else np.nan
        row["n_classes_ge5"] = int((g["size"] >= MIN_SIZE).sum())
        row["theta_at_bound_classes"] = int((g.theta >= THETA_BOUND - 1).sum()) if fam == "int_fr" else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------

def k1_bias(pf, out):
    rows = []
    for w in WORLDS:
        for fam in FAMILIES:
            d = pf[(pf.world == w) & (pf.family == fam) & (pf.K == 1)]
            for s in STATS:
                x = d[f"wmean_{s}"].values; tr = truth(w, s); n = len(x)
                rows.append(dict(world=w, family=fam, stat=s, truth=tr, n=n, mean=x.mean(), mc_sd=x.std(ddof=1),
                                 bias=x.mean() - tr, rmse=np.sqrt(np.mean((x - tr) ** 2)),
                                 mcse_bias=x.std(ddof=1) / np.sqrt(n), min=x.min(), max=x.max()))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, "k1_bias.csv"), index=False)
    return t


def class_tables(fo, pf, out):
    rows = []
    for (w, fam, K, rk), g in fo[fo.K > 1].groupby(["world", "family", "K", "rank"]):
        row = dict(world=w, family=fam, K=K, rank=rk, n=len(g), pi_mean=g.pi.mean(), size_mean=g["size"].mean(),
                   size_min=g["size"].min(), size_max=g["size"].max(), n_empty=int((g["size"] == 0).sum()),
                   median_events_median=g.median_events.median())
        for s, c in STATS.items():
            x = g[c].values
            row.update({f"{s}_mean": x.mean(), f"{s}_sd": x.std(ddof=1), f"{s}_q05": q(x, .05),
                        f"{s}_q50": q(x, .5), f"{s}_q95": q(x, .95)})
        rows.append(row)
    ct = pd.DataFrame(rows); ct.to_csv(os.path.join(out, "class_slopes_by_rank.csv"), index=False)

    rows = []
    for (w, fam, K), d in pf[pf.K > 1].groupby(["world", "family", "K"]):
        row = dict(world=w, family=fam, K=K, n=len(d), classes_ge5_mean=d.n_classes_ge5.mean())
        for s in STATS:
            tr = truth(w, s)
            r = d[f"range_{s}"]; r5 = d[f"range5_{s}"]
            row.update({f"range_{s}_mean": r.mean(), f"range_{s}_q50": r.median(), f"range_{s}_q90": q(r, .9),
                        f"range_{s}_max": r.max(), f"range5_{s}_mean": r5.mean(), f"range5_{s}_q50": r5.median(),
                        f"wmean_{s}_bias": d[f"wmean_{s}"].mean() - tr,
                        f"wmean_{s}_rmse": np.sqrt(np.mean((d[f"wmean_{s}"] - tr) ** 2))})
            for c in CS:
                row[f"opp_{s}_{c}"] = d[f"opp_{s}_{c}"].mean()
                row[f"opp5_{s}_{c}"] = d[f"opp5_{s}_{c}"].mean()
                row[f"dev5_{s}_{c}"] = d[f"dev5_{s}_{c}"].mean()
        rows.append(row)
    rt = pd.DataFrame(rows); rt.to_csv(os.path.join(out, "class_range_opposing.csv"), index=False)

    rows = []
    for (w, fam, K), d in pf[pf.K > 1].groupby(["world", "family", "K"]):
        cl = d.classlevel_spearman_total_vs_median_events
        rows.append(dict(world=w, family=fam, K=K, n=len(d),
                         stored_actor_spearman_mean=d.spearman_stored.mean(),
                         stored_actor_spearman_q05=q(d.spearman_stored, .05),
                         stored_actor_spearman_q95=q(d.spearman_stored, .95),
                         classlevel_spearman_mean=cl.mean(), classlevel_eq_plus1=(cl > 0.999).mean(),
                         classlevel_eq_minus1=(cl < -0.999).mean(), classlevel_nan=cl.isna().mean()))
    ot = pd.DataFrame(rows); ot.to_csv(os.path.join(out, "slope_rate_ordering.csv"), index=False)
    return ct, rt, ot


def w0_tables(fo, pf, worlds, out):
    d = fo[(fo.world == "W0") & (fo.family == "naive") & (fo.K > 1)]
    rows = []
    for (K, rk), g in d.groupby(["K", "rank"]):
        rows.append(dict(K=K, rank=rk, size_mean=g["size"].mean(), size_min=g["size"].min(), size_max=g["size"].max(),
                         pi_mean=g.pi.mean(), median_events_mean=g.median_events.mean(),
                         median_events_min=g.median_events.min(), median_events_max=g.median_events.max(),
                         total_mean=g.alpha_total.mean(), total_q05=q(g.alpha_total, .05), total_q95=q(g.alpha_total, .95),
                         recent_mean=g.alpha_recent.mean(), recent_q05=q(g.alpha_recent, .05),
                         recent_q95=q(g.alpha_recent, .95)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "w0_naive_classes.csv"), index=False)
    # within-replication relation between class slope and class median events
    rows = []
    for (K, r), g in d.groupby(["K", "rep"]):
        g = g[g["size"] > 0]
        x = g.median_events.values; y = g.alpha_total.values; z = g.alpha_recent.values
        b = np.polyfit(x, y, 1)[0] if np.ptp(x) > 0 else np.nan
        rows.append(dict(K=K, rep=r, median_events_spread=np.ptp(x), slope_total_per_event=b,
                         spearman_total=spearman(y, x), spearman_recent=spearman(z, x),
                         corr_total_recent=spearman(y, z), min_size=g["size"].min()))
    rel = pd.DataFrame(rows)
    rs = rel.groupby("K").agg(reps=("rep", "size"), median_events_spread_mean=("median_events_spread", "mean"),
                              median_events_spread_max=("median_events_spread", "max"),
                              slope_total_per_event_mean=("slope_total_per_event", "mean"),
                              slope_total_per_event_q05=("slope_total_per_event", lambda x: q(x, .05)),
                              slope_total_per_event_q95=("slope_total_per_event", lambda x: q(x, .95)),
                              spearman_total_eq_plus1=("spearman_total", lambda x: (x > 0.999).mean()),
                              spearman_total_mean=("spearman_total", "mean"),
                              spearman_recent_mean=("spearman_recent", "mean"),
                              spearman_total_vs_recent_mean=("corr_total_recent", "mean"),
                              min_class_size_min=("min_size", "min")).reset_index()
    rs.to_csv(os.path.join(out, "w0_naive_slope_vs_events.csv"), index=False)
    # control summary per family
    rows = []
    for fam in FAMILIES:
        p = pf[(pf.world == "W0") & (pf.family == fam)]
        k1 = p[p.K == 1]
        for K in KS:
            pk = p[p.K == K]
            rows.append(dict(family=fam, K=K, n=len(pk), wmean_total_mean=pk.wmean_total.mean(),
                             wmean_recent_mean=pk.wmean_recent.mean(),
                             max_abs_class_total=np.abs(np.r_[pk.min_total, pk.max_total]).max(),
                             max_abs_class_recent=np.abs(np.r_[pk.min_recent, pk.max_recent]).max(),
                             range_total_mean=pk.range_total.mean(), range_total_max=pk.range_total.max(),
                             range_recent_max=pk.range_recent.max(),
                             loglik_gain_corr_mean=(pk.loglik_corr.values - k1.loglik_corr.values).mean(),
                             loglik_gain_corr_max=(pk.loglik_corr.values - k1.loglik_corr.values).max()))
    w0c = pd.DataFrame(rows); w0c.to_csv(os.path.join(out, "w0_control.csv"), index=False)
    return pd.DataFrame(rows), rs


def w1_tables(fo, pf, tl, out):
    ari = pf[(pf.world == "W1") & (pf.K > 1)].groupby(["family", "K"]).ari_vs_class.agg(
        n="size", mean="mean", min="min", q05=lambda x: q(x, .05), q50="median",
        ge_0_9=lambda x: (x >= 0.9).mean()).reset_index()
    ari.to_csv(os.path.join(out, "w1_ari.csv"), index=False)
    t = tl.groupby("true_class").agg(n=("rep", "size"), total_mean=("alpha_total", "mean"),
                                    total_sd=("alpha_total", "std"), total_min=("alpha_total", "min"),
                                    total_max=("alpha_total", "max"), recent_mean=("alpha_recent", "mean"),
                                    recent_sd=("alpha_recent", "std")).reset_index()
    t.insert(1, "expected_events", W1_EVENTS)
    t.to_csv(os.path.join(out, "w1_true_label_naive.csv"), index=False)
    # true-label opposing slopes per rep
    tw = tl.pivot(index="rep", columns="true_class", values="alpha_total")
    tl_opp = dict(reps=len(tw), opposing_0_1=float(((tw.max(1) > C_MAIN) & (tw.min(1) < -C_MAIN)).mean()),
                  ordered_0_lt_1_lt_2=float(((tw[0] < tw[1]) & (tw[1] < tw[2])).mean()),
                  range_mean=float((tw.max(1) - tw.min(1)).mean()))
    pd.DataFrame([tl_opp]).to_csv(os.path.join(out, "w1_true_label_opposing.csv"), index=False)
    # intensity families at K = 3: baseline recovery (classes ranked by median events)
    rows = []
    tlog = np.log(np.array(W1_EVENTS) / DAYS)
    for fam in ["int_nf", "int_fr"]:
        d = fo[(fo.world == "W1") & (fo.family == fam) & (fo.K == 3)]
        for rk, g in d.groupby("rank"):
            rows.append(dict(family=fam, rank=rk, true_log_rate=tlog[rk], gamma_mean=g.gamma.mean(),
                             gamma_sd=g.gamma.std(), gamma_minus_true_mean=g.gamma.mean() - tlog[rk],
                             median_events_mean=g.median_events.mean(), expected_events=W1_EVENTS[rk],
                             size_mean=g["size"].mean(), pi_mean=g.pi.mean(),
                             total_mean=g.alpha_total.mean(), recent_mean=g.alpha_recent.mean()))
    rr = pd.DataFrame(rows); rr.to_csv(os.path.join(out, "w1_intensity_K3_baselines.csv"), index=False)
    # naive K = 3 fitted classes next to the true-label slopes
    d = fo[(fo.world == "W1") & (fo.family == "naive") & (fo.K == 3)]
    nk = d.groupby("rank").agg(total_mean=("alpha_total", "mean"), total_sd=("alpha_total", "std"),
                               recent_mean=("alpha_recent", "mean"), size_mean=("size", "mean"),
                               median_events_mean=("median_events", "mean")).reset_index()
    nk.to_csv(os.path.join(out, "w1_naive_K3_classes.csv"), index=False)
    return ari, t, tl_opp, rr, nk


def w3_table(pf, out):
    rows = []
    for (fam, K), d in pf[pf.world == "W3"].groupby(["family", "K"]):
        rows.append(dict(family=fam, K=K, n=len(d),
                         recent_wmean_mean=d.wmean_recent.mean(), recent_wmean_bias=d.wmean_recent.mean() - 0.5,
                         recent_wmean_rmse=np.sqrt(np.mean((d.wmean_recent - 0.5) ** 2)),
                         recent_class_min_mean=d.min_recent.mean(), recent_class_max_mean=d.max_recent.mean(),
                         recent_all_classes_within_0_1=((d.min_recent > 0.4) & (d.max_recent < 0.6)).mean(),
                         total_wmean_mean=d.wmean_total.mean(), total_range_mean=d.range_total.mean(),
                         total_opp_0_1=d["opp_total_0.1"].mean()))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, "w3_delta.csv"), index=False)
    return t


def selection_tables(pf, out):
    rows = []
    for (w, fam, r), d in pf.groupby(["world", "family", "rep"]):
        rows.append(dict(world=w, family=fam, rep=r, K_bic=int(d.loc[d.bic.idxmin(), "K"]),
                         K_bic_corr=int(d.loc[d.bic_corr.idxmin(), "K"])))
    ch = pd.DataFrame(rows)
    rows = []
    for (w, fam), d in ch.groupby(["world", "family"]):
        row = dict(world=w, family=fam, n=len(d))
        for K in KS:
            row[f"K{K}"] = int((d.K_bic == K).sum())
        for K in KS:
            row[f"K{K}_corr"] = int((d.K_bic_corr == K).sum())
        row["reps_where_corr_changes_choice"] = int((d.K_bic != d.K_bic_corr).sum())
        rows.append(row)
    bt = pd.DataFrame(rows); bt.to_csv(os.path.join(out, "bic_choice.csv"), index=False)
    rows = []
    k1 = pf[pf.K == 1].set_index(["world", "family", "rep"])
    for (w, fam, K), d in pf[pf.K > 1].groupby(["world", "family", "K"]):
        base = k1.loc[[(w, fam, r) for r in d.rep]]
        gain = d.loglik_corr.values - base.loglik_corr.values
        dbic = d.bic_corr.values - base.bic_corr.values
        rows.append(dict(world=w, family=fam, K=K, n=len(d), gain_mean=gain.mean(), gain_q50=np.median(gain),
                         gain_min=gain.min(), gain_max=gain.max(), dbic_corr_mean=dbic.mean(),
                         gain_stored_mean=(d.loglik.values - base.loglik.values).mean()))
    gt = pd.DataFrame(rows); gt.to_csv(os.path.join(out, "loglik_gain.csv"), index=False)
    rows = []
    for (w, fam, K), d in pf[(pf.K > 1) & (pf.family != "naive")].groupby(["world", "family", "K"]):
        rows.append(dict(world=w, family=fam, K=K, n=len(d), n_near_mean=d.n_near.mean(),
                         n_near_eq0=(d.n_near == 0).mean(), ari_min_near_mean=d.ari_min_near.mean(),
                         ari_min_near_q05=q(d.ari_min_near, .05),
                         unstable_share=((d.n_near > 0) & (d.ari_min_near < 0.80)).mean()))
    stt = pd.DataFrame(rows); stt.to_csv(os.path.join(out, "stability_intensity.csv"), index=False)
    return bt, gt, stt


def convergence_tables(pf, fo, out):
    rows = []
    for (w, fam, K), d in pf.groupby(["world", "family", "K"]):
        u = d.n_unconverged_starts.fillna(0) > 0
        rows.append(dict(world=w, family=fam, K=K, n=len(d), fits_with_unconv_start=int(u.sum()),
                         unconv_starts_total=int(d.n_unconverged_starts.fillna(0).sum()),
                         unconv_starts_max=int(d.n_unconverged_starts.fillna(0).max()),
                         best_start_unconverged=int((d.converged == 0).sum()),
                         best_unconverged_among_affected=int(((d.converged == 0) & u).sum())))
    ct = pd.DataFrame(rows); ct.to_csv(os.path.join(out, "convergence.csv"), index=False)
    rows = []
    for (w, fam, K), d in pf[(pf.family != "naive") & (pf.K > 1)].groupby(["world", "family", "K"]):
        u = d.n_unconverged_starts > 0
        for lab, dd in (("with_unconv", d[u]), ("without", d[~u])):
            if not len(dd):
                continue
            rows.append(dict(world=w, family=fam, K=K, group=lab, n=len(dd),
                             range_total_mean=dd.range_total.mean(), range_recent_mean=dd.range_recent.mean(),
                             wmean_total_bias=dd.wmean_total.mean() - 0.0,
                             wmean_recent_bias=dd.wmean_recent.mean() - DELTA[w],
                             opp_total_0_1=dd["opp_total_0.1"].mean(), opp_recent_0_1=dd["opp_recent_0.1"].mean(),
                             theta_bound_classes_mean=dd.theta_at_bound_classes.mean(),
                             seconds_mean=dd.seconds.mean()))
    cc = pd.DataFrame(rows); cc.to_csv(os.path.join(out, "convergence_compare.csv"), index=False)
    fr = fo[fo.family == "int_fr"]
    rows = []
    for (w, K), d in fr.groupby(["world", "K"]):
        th = d.theta.values; b = th >= THETA_BOUND - 1
        rows.append(dict(world=w, K=K, classes=len(d), at_bound=int(b.sum()), at_bound_share=b.mean(),
                         fits_any_at_bound=int(d.groupby("rep").theta.apply(lambda x: (x >= THETA_BOUND - 1).any()).sum()),
                         fits_all_at_bound=int(d.groupby("rep").theta.apply(lambda x: (x >= THETA_BOUND - 1).all()).sum()),
                         theta_q05_below_bound=q(th[~b], .05), theta_q50_below_bound=q(th[~b], .5),
                         theta_q95_below_bound=q(th[~b], .95), theta_max_below_bound=th[~b].max() if (~b).any() else np.nan))
    tt = pd.DataFrame(rows); tt.to_csv(os.path.join(out, "theta.csv"), index=False)
    return ct, cc, tt


def parse_elapsed(s):
    d = 0
    if "-" in s:
        d, s = s.split("-"); d = int(d)
    p = [int(x) for x in s.split(":")]
    while len(p) < 3:
        p.insert(0, 0)
    return d * 86400 + p[0] * 3600 + p[1] * 60 + p[2]


def parse_rss(s):
    m = re.match(r"^([\d.]+)([KMG]?)$", s)
    if not m:
        return np.nan
    return float(m.group(1)) * {"": 1 / 1024, "K": 1 / 1024, "M": 1.0, "G": 1024.0}[m.group(2)]  # MiB


def sacct_tables(base, raw, out):
    lines = open(os.path.join(base, "s4_sacct.txt"), encoding="utf-8").read().splitlines()
    alloc, batch = {}, {}
    for ln in lines[2:]:
        t = ln.split()
        if not t:
            continue
        jid = t[0]
        if jid.endswith(".batch"):
            batch[jid[:-6]] = dict(state=t[2], exit=t[3], elapsed=t[4], maxrss=t[5] if len(t) == 7 else "", node=t[-1])
        elif "." not in jid:
            alloc[jid] = dict(state=t[2], exit=t[3], elapsed=t[4], node=t[-1], ntok=len(t))
    rows = []
    for jid, a in alloc.items():
        idx = int(jid.split("_")[1]); k = idx - 1; wi, r = k // REPS, k % REPS
        b = batch.get(jid, {})
        res = raw[(wi, r)]
        rows.append(dict(jobid=jid, array_index=idx, world=WORLDS[wi], rep=r, state=a["state"], exit=a["exit"],
                         elapsed_s=parse_elapsed(a["elapsed"]), node=a["node"],
                         maxrss_mib=parse_rss(b.get("maxrss", "")), batch_state=b.get("state"),
                         seconds_last_run=res["seconds_last_run"]))
    sj = pd.DataFrame(rows).sort_values("array_index")
    sj["elapsed_minus_run_s"] = sj.elapsed_s - sj.seconds_last_run
    sj["ratio_to_world_median"] = sj.elapsed_s / sj.groupby("world").elapsed_s.transform("median")
    sj.to_csv(os.path.join(out, "sacct_tasks.csv"), index=False)
    st = sj.groupby(["state", "exit"]).size().reset_index(name="tasks")
    st.to_csv(os.path.join(out, "sacct_states.csv"), index=False)
    rows = []
    for w, d in sj.groupby("world"):
        e = d.elapsed_s / 60
        rows.append(dict(world=w, tasks=len(d), min_min=e.min(), q25_min=q(e, .25), median_min=e.median(),
                         mean_min=e.mean(), q75_min=q(e, .75), max_min=e.max(), core_hours=d.elapsed_s.sum() / 3600,
                         maxrss_mib_median=d.maxrss_mib.median(), maxrss_mib_max=d.maxrss_mib.max()))
    rows.append(dict(world="all", tasks=len(sj), min_min=sj.elapsed_s.min() / 60, q25_min=q(sj.elapsed_s / 60, .25),
                     median_min=sj.elapsed_s.median() / 60, mean_min=sj.elapsed_s.mean() / 60,
                     q75_min=q(sj.elapsed_s / 60, .75), max_min=sj.elapsed_s.max() / 60,
                     core_hours=sj.elapsed_s.sum() / 3600, maxrss_mib_median=sj.maxrss_mib.median(),
                     maxrss_mib_max=sj.maxrss_mib.max()))
    et = pd.DataFrame(rows); et.to_csv(os.path.join(out, "sacct_elapsed_by_world.csv"), index=False)
    nt = sj.groupby("node").agg(tasks=("jobid", "size"), ratio_median=("ratio_to_world_median", "median"),
                                ratio_min=("ratio_to_world_median", "min"), ratio_max=("ratio_to_world_median", "max"),
                                core_hours=("elapsed_s", lambda x: x.sum() / 3600)).reset_index()
    nt = nt.sort_values("ratio_median", ascending=False)
    nt.to_csv(os.path.join(out, "sacct_nodes.csv"), index=False)
    return sj, st, et, nt


def piece_seconds(pf, out):
    t = pf.groupby(["world", "family", "K"]).seconds.agg(median="median", mean="mean", max="max").reset_index()
    t.to_csv(os.path.join(out, "piece_seconds.csv"), index=False)
    return t


# ---------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------

def md(df, digits=3):
    def f(v):
        if isinstance(v, (bool, np.bool_)):
            return str(bool(v))
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "-"
            if float(v).is_integer() and abs(v) < 1e7:
                return str(int(v))
            return f"{v:.{digits}f}"
        return str(v)
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


NOTES_START, NOTES_END = "<!-- BEGIN NOTES -->", "<!-- END NOTES -->"


def write_summary(path, parts):
    notes = f"{NOTES_START}\n## Reading\n\n(not yet written)\n{NOTES_END}"
    if os.path.exists(path):
        old = open(path, encoding="utf-8").read()
        m = re.search(re.escape(NOTES_START) + ".*?" + re.escape(NOTES_END), old, re.S)
        if m:
            notes = m.group(0)
    head = ("# S4 simulation results (work plan 2.6; frame §5 S4, corollary b)\n\n"
            "Generated by `code/s4_results.py` from `s4_collected/`, `s4/*.json` and `s4_sacct.txt`. Every number "
            "below is in a CSV under `tables/`; the table name is given with each section. Truth: slope on "
            "cumulative activity (log1p prior total) = 0 in every world; slope on recent activity (log1p 7-day "
            "count) = delta (0 in W0-W2, 0.5 in W3). Classes are ranked within each fit by class median events "
            "(rank 0 = least active; empty classes last). 'opp' = share of replications whose class slopes lie on "
            "both sides of the truth by more than c (max > truth + c and min < truth - c); 'opp5' uses only classes "
            f"with at least {MIN_SIZE} hard-assigned actors. Naive log-likelihoods at K >= 2 have n_actors*ln 2 "
            "added back (the null choice side; see the script docstring) wherever K is compared.\n\n")
    open(path, "w", encoding="utf-8").write(head + notes + "\n\n" + "\n\n".join(parts) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("s4_full"); ap.add_argument("out")
    a = ap.parse_args()
    base = a.s4_full
    tdir = os.path.join(a.out, "tables"); os.makedirs(tdir, exist_ok=True)
    col = os.path.join(base, "s4_collected")
    raw = {}
    for fn in sorted(os.listdir(os.path.join(base, "s4"))):
        if fn.endswith(".json"):
            res = json.load(open(os.path.join(base, "s4", fn), encoding="utf-8"))
            raw[(res["world_index"], res["rep"])] = res
    fits = pd.read_csv(os.path.join(col, "fits.csv"))
    worlds = pd.read_csv(os.path.join(col, "worlds.csv"))
    tl = pd.read_csv(os.path.join(col, "true_label.csv"))

    chk = integrity(base, raw, tdir)
    wt, w1s = world_table(worlds, tdir)
    fo = order_classes(fits)
    fo.to_csv(os.path.join(tdir, "fits_ranked.csv"), index=False)
    pf = per_fit(fo, worlds)
    pf.to_csv(os.path.join(tdir, "per_fit.csv"), index=False)
    kb = k1_bias(pf, tdir)
    ct, rt, ot = class_tables(fo, pf, tdir)
    w0c, w0r = w0_tables(fo, pf, worlds, tdir)
    ari, tlt, tlo, rr, nk = w1_tables(fo, pf, tl, tdir)
    w3 = w3_table(pf, tdir)
    bt, gt, stt = selection_tables(pf, tdir)
    cv, cc, th = convergence_tables(pf, fo, tdir)
    sj, sst, se, sn = sacct_tables(base, raw, tdir)
    ps = piece_seconds(pf, tdir)
    uc = pf.groupby(["world", "rep"]).n_unconverged_starts.sum().rename("unconv_starts_task").reset_index()
    sj2 = sj.merge(uc, on=["world", "rep"])
    eu = pd.DataFrame([dict(world=w, tasks=len(d), corr_elapsed_unconv=np.corrcoef(d.elapsed_s, d.unconv_starts_task)[0, 1]
                            if d.unconv_starts_task.std() > 0 else np.nan,
                            elapsed_min_tasks_with_unconv=d[d.unconv_starts_task > 0].elapsed_s.median() / 60,
                            elapsed_min_tasks_without=d[d.unconv_starts_task == 0].elapsed_s.median() / 60)
                       for w, d in sj2.groupby("world")])
    eu.to_csv(os.path.join(tdir, "sacct_elapsed_vs_unconv.csv"), index=False)

    P = []
    P.append("## 1. Integrity (`integrity_checks.csv`, `design_worlds.csv`, `design_w1_true_class_sizes.csv`)\n\n"
             + md(chk) + "\n\nActors and events per world across the 100 replications (n_actors = actors with at "
             "least 30 events, the fitted set):\n\n"
             + md(wt[["world", "reps", "delta", "n_actors_all_mean", "n_events_all_min", "n_events_all_mean",
                      "n_events_all_max", "n_actors_min", "n_actors_mean", "n_actors_max", "n_events_mean",
                      "events_per_actor_median_mean", "events_per_actor_max_mean", "top5pct_event_share_mean",
                      "dropped_below_30_mean"]]) + "\n\nW1 true classes among kept actors:\n\n" + md(w1s, 2))
    kbs = kb.copy()
    P.append("## 2. K = 1 (pooled) slopes: the bias table (`k1_bias.csv`)\n\nmean, MC SD and min/max over 100 "
             "replications; bias = mean - truth; MCSE = MC SD / 10.\n\n" + md(kbs))
    comp = rt[["world", "family", "K", "classes_ge5_mean", "range_total_mean", "range_total_q50", "range_total_q90",
               "opp5_total_0.1", "opp5_total_0.5", "opp_total_0.1", "dev5_total_0.1", "wmean_total_bias",
               "range_recent_mean", "opp5_recent_0.1", "dev5_recent_0.1", "wmean_recent_bias"]]
    P.append("## 3. K = 2-4 class slopes\n\n### 3a. Range and opposing slopes (`class_range_opposing.csv`)\n\n"
             "range = max - min class slope per replication (all classes); wmean = pi-weighted class slope; "
             f"dev5 = share of replications with at least one class of >= {MIN_SIZE} actors more than c from the "
             "truth (either sign). The CSV also has c = 0.05, 0.5, 1.0 for opp, opp5 and dev5.\n\n"
             + md(comp)
             + "\n\n### 3b. Class slopes by rank (`class_slopes_by_rank.csv`)\n\n"
             + md(ct[["world", "family", "K", "rank", "pi_mean", "size_mean", "n_empty", "median_events_median",
                      "total_mean", "total_q05", "total_q95", "recent_mean", "recent_q05", "recent_q95"]])
             + "\n\n### 3c. Class slope vs class activity (`slope_rate_ordering.csv`)\n\nstored = the stored "
             "actor-level Spearman (meaningless in W0, see docstring); classlevel = Spearman over classes (size > 0) "
             "of cumulative slope vs class median events, computed here.\n\n" + md(ot))
    P.append("## 4. W0 control (`w0_control.csv`, `w0_naive_classes.csv`, `w0_naive_slope_vs_events.csv`)\n\n"
             + md(w0c) + "\n\nNaive family, W0, classes by rank:\n\n"
             + md(pd.read_csv(os.path.join(tdir, "w0_naive_classes.csv"))) + "\n\nWithin-replication relation "
             "(classes with size > 0): slope_total_per_event = OLS slope of class cumulative slope on class median "
             "events.\n\n" + md(w0r))
    P.append("## 5. W1 (`w1_ari.csv`, `w1_true_label_naive.csv`, `w1_true_label_opposing.csv`, "
             "`w1_naive_K3_classes.csv`, `w1_intensity_K3_baselines.csv`)\n\nARI against the true classes:\n\n"
             + md(ari) + "\n\nNaive model fitted with the TRUE labels (true_label.csv):\n\n" + md(tlt)
             + "\n\n" + md(pd.DataFrame([tlo])) + "\n\nNaive K = 3 fitted classes (by rank):\n\n" + md(nk)
             + "\n\nIntensity K = 3 baselines (true log rate = log(expected events / 122 days)):\n\n" + md(rr))
    P.append("## 6. W3: delta = 0.5 on recent activity (`w3_delta.csv`)\n\n" + md(w3))
    P.append("## 7. Model selection and stability (`bic_choice.csv`, `loglik_gain.csv`, `stability_intensity.csv`)\n\n"
             "K chosen by stored BIC (K1-K4) and by BIC with the naive null-choice offset removed (_corr):\n\n"
             + md(bt) + "\n\nLog-likelihood gain over K = 1 (corrected; gain_stored_mean uses the stored values):\n\n"
             + md(gt, 1) + "\n\nIntensity near-mode stability (n_near = distinct modes other than the best within "
             "50 nats; unstable = n_near > 0 and ari_min_near < 0.80). The naive family stores neither.\n\n" + md(stt))
    P.append("## 8. Convergence (`convergence.csv`, `convergence_compare.csv`, `theta.csv`)\n\n"
             + md(cv[cv.fits_with_unconv_start + cv.best_start_unconverged > 0]) + "\n\nAll other world x family x K "
             "cells: 0 fits with an unconverged start and 0 unconverged best starts.\n\nFits with vs without an "
             "unconverged start (descriptive; not randomized):\n\n" + md(cc)
             + f"\n\nFrailty shape theta (int_fr); at_bound = theta >= {THETA_BOUND - 1:.0f} "
             "(upper bound exp(log 1e4), mrem_intensity.LOG_THETA_BOUNDS):\n\n" + md(th))
    P.append("## 9. Run accounting (`sacct_states.csv`, `sacct_elapsed_by_world.csv`, `sacct_nodes.csv`, "
             "`sacct_tasks.csv`, `piece_seconds.csv`)\n\n" + md(sst) + "\n\nElapsed (minutes) by world, core-hours "
             "at 1 CPU per task, MaxRSS of the .batch step (MiB):\n\n" + md(se, 1)
             + "\n\nNodes by median elapsed relative to the world median:\n\n" + md(sn, 2)
             + f"\n\nmax |elapsed - seconds_last_run| = {sj.elapsed_minus_run_s.abs().max():.1f} s.\n\n"
             "Elapsed against the task's total unconverged intensity starts (`sacct_elapsed_vs_unconv.csv`; "
             "median minutes):\n\n" + md(eu, 2) + "\n\n"
             "Median seconds per piece:\n\n"
             + md(ps.pivot_table(index=["world", "family"], columns="K", values="median").reset_index(), 1))
    write_summary(os.path.join(a.out, "summary.md"), P)
    print("wrote", tdir, "and summary.md")


if __name__ == "__main__":
    main()
