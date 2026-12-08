"""
sim_results.py: work plan 2.7, results tables for the round A choice-side simulation.

Pure tabulation of the collected CSVs (code/collect_sim.py output); no model fitting.

  python -I code/sim_results.py <collected_dir> <out_dir> [--sacct <full_sacct.txt>]

Writes <out_dir>/tables/*.csv and <out_dir>/summary.md. Any text in summary.md between
the NOTES markers is kept when the file is regenerated (hand-written reading of the tables).

Column meanings in the inputs (collect_sim.py, sim_run.py):
  est.csv     one row per (cell_index, rep, estimator, key, stat); value = estimate
  truth.csv   one row per (cell_index, rep, key, stat); value = exact per-world estimand
  diag.csv    one row per (cell_index, rep, key, stat); first-order vs exact weight diagnostics
  mixture.csv one row per (cell_index, rep, K); best of 20 starts, BIC, near-mode stability
  boot.csv    one row per (cell_index, rep, estimator, key, stat); actor-bootstrap SD and
              2.5%/97.5% percentiles (boot_rs: the 5 chunks of 10 resamples pooled, B = 50)
  status.csv  one row per expected task
"""
from __future__ import annotations
import argparse, json, os, re, site, sys
sys.path.append(site.getusersitepackages())        # -I drops user site; pandas lives there
from itertools import permutations
import numpy as np
import pandas as pd

STATS = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response"]
FOCAL = ["prior_edge", "popularity"]
EXPECT_REPS = 100
BOOT_CHEAP_CELLS, BOOT_CHEAP_REPS, B_CHEAP = list(range(1, 10)), 50, 100
BOOT_RS_CELLS, BOOT_RS_REPS, B_RS = [5, 6, 8], 20, 50
FLAG_ABS, FLAG_MCSE = 0.05, 2.0
STABLE_ARI = 0.80

# estimator output -> the estimand it is meant to recover (frame §3; sim_estimators docstrings;
# two_stage -> E2_n100 per frame §3 E2 row; mixture class-weighted mean -> E2 per frame §5 S5)
TARGET = [
    ("pooled", "E1", "E1"),
    ("interacted", "E5_intercept", "E5_intercept"),
    ("interacted", "E5_slope_w", "E5_slope_w"),
    ("capped", "E2", "E2"),
    ("subgroup", "E3_label0", "E3_label0"),
    ("subgroup", "E3_label1", "E3_label1"),
    ("random_slope", "E2", "E2"),
    ("random_slope_logn", "E2", "E2"),
    ("two_stage", "E2", "E2_n100"),
    ("two_stage", "E2_precision_weighted", "E2_n100"),
    ("mixture_K1", "class_weighted_mean", "E2"),
    ("mixture_K2", "class_weighted_mean", "E2"),
    ("mixture_K3", "class_weighted_mean", "E2"),
    ("mixture_K4", "class_weighted_mean", "E2"),
]
OVERALL = ["E1", "E2", "E2_n100", "E5_intercept"]     # estimands an overall slope can be read against
CROSS = {(e, k): OVERALL for e, k, _ in TARGET if k not in ("E5_slope_w",) and not k.startswith("E3")}
CROSS[("subgroup", "E3_label0")] = ["E3_label0", "E3_label1", "E4_class0", "E1", "E2"]
CROSS[("subgroup", "E3_label1")] = ["E3_label1", "E3_label0", "E4_class1", "E1", "E2"]
CROSS[("interacted", "E5_slope_w")] = ["E5_slope_w"]


def cell_names(truth):
    c = truth.drop_duplicates("cell_index").set_index("cell_index")
    out = {}
    for ci, r in c.iterrows():
        p = json.loads(r["pars"])
        out[ci] = r["cell"] + ("" if not p else " " + " ".join(f"{k}={v}" for k, v in p.items()))
    return out


def summarize(err, est, tru):
    R = len(err)
    sd_err = err.std(ddof=1) if R > 1 else np.nan
    return dict(n_reps=R, truth_mean=tru.mean(), truth_sd=tru.std(ddof=1), est_mean=est.mean(),
                bias=err.mean(), mc_sd_est=est.std(ddof=1), mc_sd_err=sd_err,
                rmse=float(np.sqrt((err ** 2).mean())), mcse_bias=sd_err / np.sqrt(R))


def recovery(E, T, pairs, names):
    """pairs: list of (estimator, key, estimand). One row per cell x pair x stat."""
    rows = []
    Ti = T.set_index(["cell_index", "rep", "key", "stat"])["value"]
    for est, key, tk in pairs:
        s = E[(E.estimator == est) & (E.key == key)]
        if s.empty:
            continue
        idx = pd.MultiIndex.from_arrays([s.cell_index, s.rep, [tk] * len(s), s.stat])
        tv = Ti.reindex(idx).values
        g = s.assign(truth=tv).dropna(subset=["truth"])
        for (ci, st), h in g.groupby(["cell_index", "stat"]):
            d = summarize(h.value - h.truth, h.value, h.truth)
            rows.append(dict(cell_index=ci, cell=names[ci], estimator=est, key=key, estimand=tk, stat=st, **d))
    R = pd.DataFrame(rows)
    if R.empty:
        return R
    R["flag"] = (R.bias.abs() > FLAG_ABS) & (R.bias.abs() > FLAG_MCSE * R.mcse_bias)
    R["stat"] = pd.Categorical(R.stat, STATS, ordered=True)
    return R.sort_values(["estimator", "key", "estimand", "cell_index", "stat"]).reset_index(drop=True)


def design(E, T, S, M, names, out):
    lines = []
    st = S.groupby(["mode", "status"]).size().rename("tasks").reset_index()
    st.to_csv(os.path.join(out, "design_status.csv"), index=False)
    main = S[S["mode"] == "main"]
    per = main.groupby("cell_index").agg(reps=("rep", "nunique"), rows=("rep", "size"),
                                         complete=("status", lambda v: (v == "complete").sum()),
                                         max_runs=("runs", "max")).reset_index()
    per.insert(1, "cell", per.cell_index.map(names))
    ests = E.groupby("cell_index").estimator.apply(lambda v: ",".join(sorted(v.unique())))
    per["estimators"] = per.cell_index.map(ests)
    per["est_reps_min"] = per.cell_index.map(E.groupby(["cell_index", "estimator"]).rep.nunique().groupby("cell_index").min())
    per["truth_reps"] = per.cell_index.map(T.groupby("cell_index").rep.nunique())
    per["mixture_K"] = per.cell_index.map(M.groupby("cell_index").K.apply(lambda v: ",".join(map(str, sorted(v.unique())))))
    per["mixture_reps"] = per.cell_index.map(M.groupby("cell_index").rep.nunique())
    for mode in ("boot_cheap", "boot_rs"):
        b = S[S["mode"] == mode]
        per[f"{mode}_reps"] = per.cell_index.map(b.groupby("cell_index").rep.nunique()).fillna(0).astype(int)
        per[f"{mode}_tasks"] = per.cell_index.map(b.groupby("cell_index").size()).fillna(0).astype(int)
    per.to_csv(os.path.join(out, "design_cells.csv"), index=False)
    # duplicate checks
    dup = dict(
        status_dup=int(S.duplicated(["mode", "cell_index", "rep", "chunk"]).sum()),
        est_dup=int(E.duplicated(["cell_index", "rep", "estimator", "key", "stat"]).sum()),
        truth_dup=int(T.duplicated(["cell_index", "rep", "key", "stat"]).sum()),
        mixture_dup=int(M.duplicated(["cell_index", "rep", "K"]).sum()),
        main_cells_x_reps_ok=bool((per.reps == EXPECT_REPS).all() and (per.rows == EXPECT_REPS).all()),
        est_status_values=",".join(sorted(E.status.unique())),
        runs_values=",".join(map(str, sorted(S.runs.dropna().unique()))))
    pd.DataFrame([dup]).to_csv(os.path.join(out, "design_checks.csv"), index=False)
    return per, st, dup


def mixture_tables(M, T, E, names, out):
    M = M.copy()
    M["unstable"] = M.ari_min_near < STABLE_ARI
    best = M.loc[M.groupby(["cell_index", "rep"]).bic.idxmin(), ["cell_index", "rep", "K"]].rename(columns={"K": "K_bic"})
    bic = best.groupby(["cell_index", "K_bic"]).size().unstack(fill_value=0)
    bic.columns = [f"bic_picks_K{k}" for k in bic.columns]
    bic = bic.reset_index(); bic.insert(1, "cell", bic.cell_index.map(names))
    bic.to_csv(os.path.join(out, "mixture_bic_choice.csv"), index=False)

    stab = M.groupby(["cell_index", "K"]).agg(reps=("rep", "size"), unstable=("unstable", "sum"),
                                              ari_min_near_median=("ari_min_near", "median"),
                                              ari_min_near_p10=("ari_min_near", lambda v: v.quantile(.1)),
                                              n_near_median=("n_near", "median"),
                                              ari_vs_class_mean=("ari_vs_class", "mean"),
                                              ari_vs_class_min=("ari_vs_class", "min"),
                                              ari_vs_label_mean=("ari_vs_label", "mean")).reset_index()
    stab.insert(1, "cell", stab.cell_index.map(names))
    stab.to_csv(os.path.join(out, "mixture_stability.csv"), index=False)

    MB = M.merge(best, on=["cell_index", "rep"])
    atb = MB[MB.K == MB.K_bic].groupby("cell_index").agg(
        reps=("rep", "size"), unstable_at_bic_K=("unstable", "sum"),
        ari_vs_class_at_bic_K=("ari_vs_class", "mean"), ari_vs_label_at_bic_K=("ari_vs_label", "mean")).reset_index()
    atb.insert(1, "cell", atb.cell_index.map(names))
    atb.to_csv(os.path.join(out, "mixture_at_bic_K.csv"), index=False)

    # class-slope recovery: S3 cells, K = 2 (and K = 3 matched to the two true classes is not defined)
    Ti = T.set_index(["cell_index", "rep", "key", "stat"])["value"]
    rows, prow = [], []
    for _, r in M[(M.K == 2) & M.cell_index.isin(T[T.key == "E4_class0"].cell_index.unique())].iterrows():
        beta = np.array(json.loads(r["beta"])); pi = np.array(json.loads(r["pi"]))
        tr = np.array([[Ti[(r.cell_index, r.rep, f"E4_class{c}", s)] for s in STATS] for c in (0, 1)])
        perm = min(permutations(range(2)), key=lambda p: np.abs(beta[list(p)] - tr).sum())
        b = beta[list(perm)]; pp = pi[list(perm)]
        prow.append(dict(cell_index=r.cell_index, rep=r.rep, pi_class1=pp[1], ari_vs_class=r.ari_vs_class))
        for c in (0, 1):
            for j, s in enumerate(STATS):
                rows.append(dict(cell_index=r.cell_index, rep=r.rep, cls=c, stat=s, truth=tr[c, j], est=b[c, j]))
    C = pd.DataFrame(rows)
    rec = []
    for (ci, c, s), h in C.groupby(["cell_index", "cls", "stat"]):
        rec.append(dict(cell_index=ci, cell=names[ci], estimand=f"E4_class{c}", K=2, stat=s,
                        **summarize(h.est - h.truth, h.est, h.truth)))
    rec = pd.DataFrame(rec)
    rec["flag"] = (rec.bias.abs() > FLAG_ABS) & (rec.bias.abs() > FLAG_MCSE * rec.mcse_bias)
    rec["stat"] = pd.Categorical(rec.stat, STATS, ordered=True)
    rec = rec.sort_values(["cell_index", "estimand", "stat"])
    rec.to_csv(os.path.join(out, "mixture_class_recovery_S3_K2.csv"), index=False)
    P = pd.DataFrame(prow).groupby("cell_index").agg(pi_class1_mean=("pi_class1", "mean"),
                                                     pi_class1_sd=("pi_class1", "std"),
                                                     ari_vs_class_mean=("ari_vs_class", "mean"),
                                                     ari_vs_class_min=("ari_vs_class", "min")).reset_index()
    P.insert(1, "cell", P.cell_index.map(names))
    P.to_csv(os.path.join(out, "mixture_class_share_S3_K2.csv"), index=False)
    return bic, stab, atb, rec, P, M


def diag_tables(Dg, T, names, out):
    W = Dg.pivot_table(index=["cell_index", "rep", "stat"], columns="key", values="value").reset_index()
    Ti = T[T.key.isin(["E1", "E2"])].pivot_table(index=["cell_index", "rep", "stat"], columns="key", values="value").reset_index()
    W = W.merge(Ti, on=["cell_index", "rep", "stat"], how="left")
    W["E1_minus_E2"] = W.E1 - W.E2
    for q in ("top1pct", "top5pct", "top10pct"):
        W[f"{q}_gap"] = W[f"{q}_share_first"] - W[f"{q}_share_exact"]
    W["actors50_gap"] = W.actors_for_50pct_first - W.actors_for_50pct_exact
    W["label1_gap"] = W.label1_share_first - W.label1_share_exact
    if "classB_share_first" in W:
        W["classB_gap"] = W.classB_share_first - W.classB_share_exact
    W.to_csv(os.path.join(out, "diag_long_wide.csv"), index=False)

    agg = {}
    for c in ["exact_identity_minus_E1", "first_order_minus_E1", "second_order_minus_E1", "E1_minus_E2"]:
        agg[c + "_mean"] = (c, "mean")
        agg[c + "_maxabs"] = (c, lambda v: v.abs().max())
    agg["weight_corr_min"] = ("weight_corr_first_exact", "min")
    agg["weight_corr_median"] = ("weight_corr_first_exact", "median")
    for g in ("top1pct_gap", "top5pct_gap", "top10pct_gap", "actors50_gap", "label1_gap"):
        agg[g + "_mean"] = (g, "mean")
        agg[g + "_maxabs"] = (g, lambda v: v.abs().max())
    for q in ("top5pct_share_first", "top5pct_share_exact"):
        agg[q + "_mean"] = (q, "mean")
    byc = W.groupby(["cell_index", "stat"]).agg(**agg).reset_index()
    byc.insert(1, "cell", byc.cell_index.map(names))
    byc["first_order_err_over_gap"] = byc.first_order_minus_E1_maxabs / byc.E1_minus_E2_maxabs.replace(0, np.nan)
    byc["stat"] = pd.Categorical(byc.stat, STATS, ordered=True)
    byc = byc.sort_values(["cell_index", "stat"])
    byc.to_csv(os.path.join(out, "diag_by_cell_stat.csv"), index=False)

    # distribution of the concentration gaps over all reps x cells x stats
    rows = []
    for g in ["top1pct_gap", "top5pct_gap", "top10pct_gap", "actors50_gap", "label1_gap"] + \
             (["classB_gap"] if "classB_gap" in W else []):
        for scope, h in [("all cells", W)] + [(names[ci], hh) for ci, hh in W.groupby("cell_index")]:
            v = h[g].dropna()
            if v.empty:
                continue
            a = v.abs()
            rows.append(dict(gap=g, scope=scope, n=len(v), mean=v.mean(), median=v.median(), sd=v.std(),
                             p05=v.quantile(.05), p95=v.quantile(.95), maxabs=a.max(),
                             share_abs_le_0p05=(a <= .05).mean(), share_abs_le_0p13=(a <= .13).mean(),
                             argmax=str(h.loc[a.idxmax(), ["cell_index", "rep", "stat"]].tolist())))
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(out, "diag_gap_distribution.csv"), index=False)
    return W, byc, G


def boot_tables(B, E, T, names, out):
    Ti = T.set_index(["cell_index", "rep", "key", "stat"])["value"]
    Tm = T.groupby(["cell_index", "key", "stat"]).value.mean()
    Ei = E.set_index(["cell_index", "rep", "estimator", "key", "stat"])["value"]
    pairs = [(e, k, t) for e, k, t in TARGET if not e.startswith("mixture")] + \
            [("pooled", "E1", "E2"), ("capped", "E2", "E1"), ("random_slope", "E2", "E1"),
             ("random_slope_logn", "E2", "E1"), ("subgroup", "E3_label1", "E4_class1"),
             ("subgroup", "E3_label0", "E4_class0"), ("interacted", "E5_intercept", "E2")]
    rows = []
    for est, key, tk in pairs:
        b = B[(B.estimator == est) & (B.key == key)].copy()
        if b.empty:
            continue
        b["truth"] = Ti.reindex(pd.MultiIndex.from_arrays([b.cell_index, b.rep, [tk] * len(b), b.stat])).values
        b = b.dropna(subset=["truth"])
        if b.empty:
            continue
        b["truth_cellmean"] = Tm.reindex(pd.MultiIndex.from_arrays([b.cell_index, [tk] * len(b), b.stat])).values
        b["est"] = Ei.reindex(pd.MultiIndex.from_arrays([b.cell_index, b.rep, [est] * len(b), [key] * len(b), b.stat])).values
        b["cov_pct"] = (b.lo95 <= b.truth) & (b.truth <= b.hi95)
        b["cov_pct_cellmean"] = (b.lo95 <= b.truth_cellmean) & (b.truth_cellmean <= b.hi95)
        b["cov_wald"] = (b.est - 1.96 * b.boot_sd <= b.truth) & (b.truth <= b.est + 1.96 * b.boot_sd)
        b["width"] = b.hi95 - b.lo95
        for (ci, st), h in b.groupby(["cell_index", "stat"]):
            allm = E[(E.cell_index == ci) & (E.estimator == est) & (E.key == key) & (E.stat == st)]
            allm = allm.merge(T[(T.cell_index == ci) & (T.key == tk) & (T.stat == st)][["rep", "value"]],
                              on="rep", suffixes=("", "_t"))
            sub = allm[allm.rep.isin(h.rep)]
            rows.append(dict(cell_index=ci, cell=names[ci], estimator=est, key=key, estimand=tk, stat=st,
                             reps=len(h), n_boot_min=int(h.n_boot.min()), n_failed=int(h.n_failed.sum()),
                             coverage_pct=h.cov_pct.mean(), coverage_wald=h.cov_wald.mean(),
                             coverage_pct_vs_cellmean_truth=h.cov_pct_cellmean.mean(),
                             width_mean=h.width.mean(), boot_sd_mean=h.boot_sd.mean(),
                             mc_sd_est_all100=allm.value.std(ddof=1),
                             mc_sd_truth_all100=allm.value_t.std(ddof=1),
                             mc_sd_err_all100=(allm.value - allm.value_t).std(ddof=1),
                             mc_sd_est_bootreps=sub.value.std(ddof=1),
                             mc_sd_err_bootreps=(sub.value - sub.value_t).std(ddof=1),
                             bias_bootreps=(sub.value - sub.value_t).mean()))
    R = pd.DataFrame(rows)
    R["bootsd_over_mcsd_est"] = R.boot_sd_mean / R.mc_sd_est_all100
    R["bootsd_over_mcsd_err"] = R.boot_sd_mean / R.mc_sd_err_all100
    R["stat"] = pd.Categorical(R.stat, STATS, ordered=True)
    R = R.sort_values(["estimator", "key", "estimand", "cell_index", "stat"]).reset_index(drop=True)
    R.to_csv(os.path.join(out, "boot_coverage.csv"), index=False)
    cov = B.groupby(["estimator", "cell_index"]).agg(reps=("rep", "nunique"), n_boot_min=("n_boot", "min"),
                                                     n_boot_max=("n_boot", "max"), n_failed=("n_failed", "sum")).reset_index()
    cov.insert(2, "cell", cov.cell_index.map(names))
    cov.to_csv(os.path.join(out, "boot_availability.csv"), index=False)
    return R, cov


# ---------------------------------------------------------------- sacct
def _secs(s):
    d = 0
    if "-" in s:
        d, s = s.split("-"); d = int(d)
    p = [int(x) for x in s.split(":")]
    while len(p) < 3:
        p.insert(0, 0)
    return d * 86400 + p[0] * 3600 + p[1] * 60 + p[2]


def _rss_mb(s):
    if not s or s == "0":
        return 0.0
    u = s[-1].upper(); v = float(s[:-1]) if u.isalpha() else float(s)
    return v * {"K": 1 / 1024, "M": 1, "G": 1024}.get(u, 1 / 1024 ** 2)


def sacct_tables(path, out):
    # sacct truncates JobID to 12 characters ("50258451_10+" is index 1000; step IDs such as
    # "50258451_1.+"), so steps are attached to the parent line above them, not matched by ID.
    rows, steps, cur = [], [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    for ln in lines[2:]:
        tok = ln.split()
        if len(tok) < 6:
            continue
        jid, name, state, code, el = tok[:5]
        rss, node = (tok[5], tok[6]) if len(tok) >= 7 else ("", tok[5])
        if name in ("batch", "extern"):
            if cur is not None:
                steps.append(dict(parent=cur, step=name, state=state, rss_mb=_rss_mb(rss)))
            continue
        cur = len(rows)
        rows.append(dict(row=cur, jobid=jid, name=name, state=state, exit=code, elapsed_s=_secs(el),
                         node=node))
    par = pd.DataFrame(rows)
    St = pd.DataFrame(steps)
    par["rss_mb"] = par.row.map(St.groupby("parent").rss_mb.max())
    par["step_states"] = par.row.map(St.groupby("parent").state.apply(lambda v: ";".join(sorted(set(v)))))
    par["array_job"] = par.jobid.str.split("_").str[0]
    par["array_idx"] = par.jobid.str.split("_").str[1]
    par["truncated_id"] = par.array_idx.str.endswith("+")
    for aj, g in par.groupby("array_job"):          # recover a truncated index if exactly one is missing
        tr = g[g.truncated_id]
        known = set(pd.to_numeric(g.loc[~g.truncated_id, "array_idx"], errors="coerce").dropna().astype(int))
        lo = min(known) if known else 0
        missing = [k for k in range(lo, lo + len(g)) if k not in known]
        if len(tr) == len(missing):
            par.loc[tr.index, "array_idx"] = [str(k) for k in missing]
    par["hours"] = par.elapsed_s / 3600
    # cell of each orm task (sim_run.tasks ordering; array index is 1-based)
    def cell_of(r):
        try:
            k = int(r.array_idx) - 1
        except ValueError:
            return np.nan
        if r["name"] == "orm_main":
            return k // EXPECT_REPS
        if r["name"] == "orm_boot_cheap":
            return BOOT_CHEAP_CELLS[k // BOOT_CHEAP_REPS]
        if r["name"] == "orm_boot_rs":
            return BOOT_RS_CELLS[k // (BOOT_RS_REPS * (B_RS // 10))]
        return np.nan
    par["cell_index"] = par.apply(cell_of, axis=1)
    acc = par.groupby(["name", "array_job"]).agg(
        tasks=("jobid", "size"), distinct_idx=("array_idx", "nunique"),
        states=("state", lambda v: ";".join(f"{k}:{n}" for k, n in v.value_counts().items())),
        nonzero_exit=("exit", lambda v: int((v != "0:0").sum())),
        elapsed_min_h=("hours", "min"), elapsed_p25_h=("hours", lambda v: v.quantile(.25)),
        elapsed_median_h=("hours", "median"), elapsed_p75_h=("hours", lambda v: v.quantile(.75)),
        elapsed_p95_h=("hours", lambda v: v.quantile(.95)), elapsed_max_h=("hours", "max"),
        core_hours=("hours", "sum"), maxrss_max_mb=("rss_mb", "max"), nodes=("node", "nunique"),
        truncated_ids=("truncated_id", "sum"),
        step_states=("step_states", lambda v: ";".join(sorted(set(";".join(v.dropna()).split(";")))))).reset_index()
    acc["retries"] = acc.tasks - acc.distinct_idx
    acc.to_csv(os.path.join(out, "sacct_arrays.csv"), index=False)
    orm = par[par["name"].isin(["orm_main", "orm_boot_cheap", "orm_boot_rs"])].copy()
    orm["cell_median_h"] = orm.groupby(["name", "cell_index"]).hours.transform("median")
    orm["ratio_to_cell_median"] = orm.hours / orm.cell_median_h
    orm.to_csv(os.path.join(out, "sacct_orm_tasks.csv"), index=False)
    bycell = orm.groupby(["name", "cell_index"]).hours.describe().reset_index()
    bycell.to_csv(os.path.join(out, "sacct_elapsed_by_cell.csv"), index=False)
    nodes = orm.groupby("node").agg(tasks=("jobid", "size"), ratio_median=("ratio_to_cell_median", "median"),
                                    ratio_max=("ratio_to_cell_median", "max"),
                                    hours=("hours", "sum")).reset_index().sort_values("ratio_median", ascending=False)
    nodes["slow_flag"] = (nodes.ratio_median > 1.5) & (nodes.tasks >= 3)
    nodes.to_csv(os.path.join(out, "sacct_nodes.csv"), index=False)
    slow_tasks = orm[orm.ratio_to_cell_median > 2.0].sort_values("ratio_to_cell_median", ascending=False)
    slow_tasks.to_csv(os.path.join(out, "sacct_slow_tasks.csv"), index=False)
    return acc, nodes, slow_tasks, orm


# ---------------------------------------------------------------- markdown helpers
def md(df, cols=None, fmt="{:.3f}", maxrows=400):
    d = df[cols] if cols else df
    d = d.head(maxrows)
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else fmt.format(v)
        return str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("collected"); ap.add_argument("out")
    ap.add_argument("--sacct", default=None)
    a = ap.parse_args()
    src, out = a.collected, a.out
    tdir = os.path.join(out, "tables"); os.makedirs(tdir, exist_ok=True)
    rd = lambda n: pd.read_csv(os.path.join(src, n + ".csv"))
    E, T, Dg, M, B, S = (rd(n) for n in ("est", "truth", "diag", "mixture", "boot", "status"))
    for X in (E, T, Dg, B):
        X["stat"] = X["stat"].fillna("")
    names = cell_names(T)

    per, st, dup = design(E, T, S, M, names, tdir)

    rec = recovery(E, T, TARGET, names)
    rec.to_csv(os.path.join(tdir, "recovery_target.csv"), index=False)
    cross_pairs = [(e, k, t) for (e, k), ts in CROSS.items() for t in ts]
    cross = recovery(E, T, cross_pairs, names)
    cross["is_target"] = [any((r.estimator, r.key, r.estimand) == p for p in TARGET) for r in cross.itertuples()]
    cross.to_csv(os.path.join(tdir, "recovery_cross.csv"), index=False)
    flags = rec[rec.flag]
    flags.to_csv(os.path.join(tdir, "recovery_flags.csv"), index=False)

    # truth gaps by cell (E1 vs E2 etc.)
    Tw = T.pivot_table(index=["cell_index", "rep", "stat"], columns="key", values="value").reset_index()
    tg = []
    for (ci, s), h in Tw.groupby(["cell_index", "stat"]):
        r = dict(cell_index=ci, cell=names[ci], stat=s)
        for k in ["E1", "E2", "E2_n100", "E3_label0", "E3_label1", "E4_class0", "E4_class1", "E5_intercept", "E5_slope_w"]:
            if k in h and h[k].notna().any():
                r[k + "_mean"] = h[k].mean(); r[k + "_sd"] = h[k].std()
        r["E1_minus_E2_mean"] = (h.E1 - h.E2).mean(); r["E1_minus_E2_sd"] = (h.E1 - h.E2).std()
        r["E2n100_minus_E2_mean"] = (h.E2_n100 - h.E2).mean()
        if "E4_class1" in h and h.E4_class1.notna().any():
            r["E3l1_minus_E4c1_mean"] = (h.E3_label1 - h.E4_class1).mean()
            r["E3l0_minus_E4c0_mean"] = (h.E3_label0 - h.E4_class0).mean()
        tg.append(r)
    TG = pd.DataFrame(tg); TG["stat"] = pd.Categorical(TG.stat, STATS, ordered=True)
    TG = TG.sort_values(["cell_index", "stat"]); TG.to_csv(os.path.join(tdir, "truth_by_cell.csv"), index=False)

    # random-slope SDs, gamma, two-stage actors, convergence
    aux = E[E.key.isin(["random_slope_sd", "random_slope_logn_sd", "random_slope_logn_gamma", "two_stage_actors",
                        "two_stage_slope_var", "random_slope_converged", "random_slope_logn_converged"])]
    AUX = aux.groupby(["cell_index", "estimator", "key", "stat"]).value.agg(["mean", "std", "min", "max", "size"]).reset_index()
    AUX.insert(1, "cell", AUX.cell_index.map(names))
    AUX.to_csv(os.path.join(tdir, "aux_random_slope_two_stage.csv"), index=False)
    secs = E.drop_duplicates(["cell_index", "rep", "estimator"]).groupby(["cell_index", "estimator"]).seconds.median().unstack()
    secs.index = [names[i] for i in secs.index]
    secs.to_csv(os.path.join(tdir, "estimator_seconds_median.csv"))

    bic, stab, atb, mrec, mpi, Mx = mixture_tables(M, T, E, names, tdir)
    W, dbyc, G = diag_tables(Dg, T, names, tdir)
    BR, bav = boot_tables(B, E, T, names, tdir)
    sac = sacct_tables(a.sacct, tdir) if a.sacct and os.path.exists(a.sacct) else None

    # ------------------------------------------------------------ summary.md
    fn = os.path.join(out, "summary.md")
    notes = "<!-- BEGIN NOTES -->\n(no hand-written notes yet)\n<!-- END NOTES -->"
    if os.path.exists(fn):
        txt = open(fn, encoding="utf-8").read()
        m = re.search(r"<!-- BEGIN NOTES -->.*?<!-- END NOTES -->", txt, re.S)
        if m:
            notes = m.group(0)
    L = ["# Round A simulation results (work plan 2.7)", "",
         f"Generated by `code/sim_results.py` from `{os.path.basename(os.path.normpath(src))}/`. "
         "Every number below is in a CSV under `tables/`; the table name is given with each section. "
         "Bias is estimate minus the per-replication exact truth (truth.csv). MC SD (est) is the SD of the "
         "estimate over replications; MC SD (err) is the SD of estimate minus truth; MCSE of bias = MC SD (err)/sqrt(reps). "
         f"Flag: |bias| > {FLAG_ABS} and |bias| > {FLAG_MCSE} MCSE.", "", notes, "",
         "## 1. Design recap (`design_cells.csv`, `design_status.csv`, `design_checks.csv`)", "",
         md(per.drop(columns=["estimators"]), fmt="{:.0f}"), "",
         "Estimators in every main cell: " + per.estimators.iloc[0] + " (mixture_K4 only in S2).", "",
         md(st, fmt="{:.0f}"), "", md(pd.DataFrame([dup]), fmt="{}"), "",
         "## 2. Recovery against the target estimand (`recovery_target.csv`; flags in `recovery_flags.csv`)", "",
         "Focal statistics shown; all six statistics are in the CSV.", ""]
    foc = rec[rec.stat.isin(FOCAL)]
    L += [md(foc, ["cell", "estimator", "key", "estimand", "stat", "truth_mean", "est_mean", "bias",
                   "mc_sd_est", "rmse", "mcse_bias", "flag"]), ""]
    L += [f"Flagged rows (all statistics): {len(flags)} of {len(rec)}.", "",
          md(flags, ["cell", "estimator", "key", "estimand", "stat", "truth_mean", "bias", "mcse_bias", "rmse"]), "",
          "## 3. Each estimator against the other estimands (`recovery_cross.csv`)", "",
          "Bias of each overall estimate against E1, E2, E2_n100, E5_intercept (focal statistics).", ""]
    cf = cross[cross.stat.isin(FOCAL) & cross.estimand.isin(OVERALL)]
    for est_key, h in cf.groupby(["estimator", "key"], sort=False):
        p = h.pivot_table(index=["cell", "stat"], columns="estimand", values="bias", observed=True).reset_index()
        L += [f"**{est_key[0]}:{est_key[1]}**", "", md(p), ""]
    sg = cross[(cross.estimator == "subgroup") & cross.stat.isin(FOCAL)]
    p = sg.pivot_table(index=["cell", "key", "stat"], columns="estimand", values="bias", observed=True).reset_index()
    L += ["**subgroup** (bias against own label's E3, the other label's E3, the matching class's E4, E1, E2)", "", md(p), ""]
    L += ["## 3b. Truths by cell (`truth_by_cell.csv`)", "",
          md(TG[TG.stat.isin(FOCAL)], [c for c in ["cell", "stat", "E1_mean", "E2_mean", "E2_n100_mean", "E1_minus_E2_mean",
                                                   "E1_minus_E2_sd", "E3_label0_mean", "E3_label1_mean", "E4_class0_mean",
                                                   "E4_class1_mean", "E5_intercept_mean", "E5_slope_w_mean"] if c in TG]), "",
          "## 3c. Random-slope SDs, logn gamma, two-stage actors, convergence (`aux_random_slope_two_stage.csv`)", "",
          md(AUX[AUX.stat.isin(FOCAL + [""])], ["cell", "estimator", "key", "stat", "mean", "std", "min", "max"]), "",
          "## 4. Weighting identity and concentration diagnostic (`diag_by_cell_stat.csv`, `diag_gap_distribution.csv`)", "",
          f"Max |exact_identity_minus_E1| over all cells, reps, statistics: {W.exact_identity_minus_E1.abs().max():.2e}.", "",
          md(dbyc, ["cell", "stat", "E1_minus_E2_mean", "first_order_minus_E1_mean", "first_order_minus_E1_maxabs",
                    "second_order_minus_E1_maxabs", "weight_corr_min", "top5pct_share_first_mean",
                    "top5pct_share_exact_mean", "top5pct_gap_mean", "top5pct_gap_maxabs"]), "",
          md(G[G.scope == "all cells"].drop(columns=["scope"])), "",
          md(G[G.gap == "top5pct_gap"], ["scope", "n", "mean", "median", "p95", "maxabs", "share_abs_le_0p13", "argmax"]), "",
          "## 5. Mixture (`mixture_bic_choice.csv`, `mixture_stability.csv`, `mixture_at_bic_K.csv`, "
          "`mixture_class_recovery_S3_K2.csv`, `mixture_class_share_S3_K2.csv`)", "",
          f"'Unstable' = ari_min_near < {STABLE_ARI}: some start whose log-likelihood is within 50 nats of the best start "
          "has a hard partition with ARI below 0.80 against the best start's partition (sim_estimators.mixture; frame §6.2). "
          "status_sim.py counts it over every main task and K.", "",
          md(bic, fmt="{:.0f}"), "", md(stab, ["cell", "K", "reps", "unstable", "ari_min_near_median", "ari_min_near_p10",
                                               "n_near_median", "ari_vs_class_mean", "ari_vs_class_min", "ari_vs_label_mean"]), "",
          "Unstable totals by K: " + ", ".join(f"K{k}: {int(v)}" for k, v in stab.groupby("K").unstable.sum().items()), "",
          md(atb), "", md(mrec[mrec.stat.isin(FOCAL)], ["cell", "estimand", "stat", "truth_mean", "est_mean", "bias", "mc_sd_est",
                                                        "rmse", "flag"]), "", md(mpi), "",
          "## 6. Bootstrap (`boot_availability.csv`, `boot_coverage.csv`)", "",
          "Percentile interval = boot.csv lo95/hi95. Wald = main estimate +/- 1.96 boot_sd. Coverage is against the "
          "per-replication truth; `coverage_pct_vs_cellmean_truth` uses the cell-mean truth instead.", "",
          md(bav, fmt="{:.0f}"), "",
          md(BR[BR.stat.isin(FOCAL)], ["cell", "estimator", "key", "estimand", "stat", "reps", "coverage_pct", "coverage_wald",
                                       "width_mean", "boot_sd_mean", "mc_sd_est_all100", "mc_sd_truth_all100",
                                       "mc_sd_err_all100", "bootsd_over_mcsd_est",
                                       "bias_bootreps"]), ""]
    if sac is not None:
        acc, nodes, slow, orm = sac
        L += ["## 7. Run accounting (`sacct_arrays.csv`, `sacct_nodes.csv`, `sacct_slow_tasks.csv`, `sacct_elapsed_by_cell.csv`)", "",
              "Core-hours = elapsed x 1 CPU (`--cpus-per-task=1` in cluster/ormsim/*_array.sh; sacct has no AllocCPUS column). "
              "MaxRSS from the batch step. Retries = array records minus distinct array indices.", "",
              md(acc, fmt="{:.2f}"), "",
              f"orm arrays total core-hours: {orm.hours.sum():.1f}; max MaxRSS {orm.rss_mb.max():.0f} MB.", "",
              "Nodes by median elapsed relative to the task's (array, cell) median:", "",
              md(nodes.head(15), fmt="{:.2f}"), "",
              f"Tasks over 2x their (array, cell) median: {len(slow)}.", "",
              md(slow.head(20), ["jobid", "name", "cell_index", "node", "hours", "cell_median_h", "ratio_to_cell_median"], fmt="{:.2f}"), ""]
    L += ["## 8. Candidate figures", "",
          "| Figure | Drawn from |", "|---|---|",
          "| F1. Estimator-to-estimand map: bias of each estimator against E1/E2/E2_n100/E5 by cell (heat map, focal statistics) | `recovery_cross.csv` |",
          "| F2. E2 estimators in S2: random_slope, random_slope_logn, capped, two_stage vs E2 across sd x r2 (dot + MC SD bars) | `recovery_target.csv`, `recovery_cross.csv` |",
          "| F3. E1 vs E2 gap by cell, with pooled estimates overlaid | `truth_by_cell.csv`, `recovery_target.csv` |",
          "| F4. S3 cancellation and E3 moving toward E4 as rho rises (E1, E2, E3_label1, E4_class1 truths + subgroup estimates) | `truth_by_cell.csv`, `recovery_cross.csv` |",
          "| F5. First-order vs exact: first-order error vs E1-E2 gap (failure region) and top-5% share first vs exact scatter | `diag_long_wide.csv`, `diag_by_cell_stat.csv` |",
          "| F6. Mixture: BIC-chosen K by cell and the stability rule (share unstable by K and cell) | `mixture_bic_choice.csv`, `mixture_stability.csv` |",
          "| F7. Bootstrap coverage by estimator and cell (percentile and Wald), boot SD / MC SD | `boot_coverage.csv` |",
          ""]
    open(fn, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", tdir, "and", fn)


if __name__ == "__main__":
    main()
