"""Final paper tables (main text 2 to 5, supplement S3 to S9) for the ORM estimand paper.

Reads existing result files only; fits nothing.  Writes CSV + Markdown to outputs/tables_paper/paper/.
Every copied value is assertion-checked against the earlier paper tables in outputs/tables_paper/ where
the two overlap.  Sources and choices: outputs/figures/paper/README_paper.md.

Run:  PYTHONUTF8=1 python code/tab_paper.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
SIM = P / "outputs" / "sim_full" / "tables"
TAB = P / "outputs" / "round_b" / "full" / "tables"
G4 = P / "outputs" / "round_b" / "full" / "g4"
WT = P / "outputs" / "round_b" / "full" / "within_tier" / "within_tier.csv"
OLD = P / "outputs" / "tables_paper"
OUT = OLD / "paper"

UNITS = [("pytorch/pytorch", "pytorch"), ("home-assistant/core", "home-assistant"),
         ("rust-lang/rust", "rust"), ("scikit-learn/scikit-learn", "scikit-learn"),
         ("all", "all four projects")]
ULAB = dict(UNITS)
STATS = [("prior_edge", "prior edge"), ("popularity", "popularity"), ("popularity_sq", "popularity squared"),
         ("four_cycle", "four cycle"), ("target_age", "target age"), ("response", "response"),
         ("is_pr", "pull request"), ("own_target", "own target"), ("out_in", "out-in assortativity")]
DAG = "†"      # dagger: common slope
DDAG = "‡"     # double dagger: fit did not meet the stopping rule


# ---- helpers ---------------------------------------------------------------------------
def ci(e, lo=np.nan, hi=np.nan, nd=2):
    if pd.isna(e):
        return ""
    s = f"{e:.{nd}f}"
    if pd.isna(lo) or pd.isna(hi):
        return s
    return f"{s} [{lo:.{nd}f}, {hi:.{nd}f}]"


def z(x, nd=2):
    """Fixed decimals without a negative zero."""
    return f"{round(float(x), nd) + 0.0:.{nd}f}"


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def write(name, df, title, notes=(), body=None):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    text = f"# {title}\n\n{body if body is not None else md(df)}" + "".join(f"\n{n}\n" for n in notes)
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print("wrote", name, df.shape)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def cell_label(c):
    """Simulation cell code -> plain label."""
    if c == "S1":
        return "homogeneous"
    if c.startswith("S2"):
        sd = c.split("sd=")[1].split()[0]
        r2 = c.split("r2=")[1]
        return f"continuous slopes, SD {sd}, share tied to activity {r2}"
    return f"two classes, label alignment {c.split('rho=')[1]}"


def family(c):
    if c == "S1":
        return "hom"
    if c.startswith("S2"):
        return "unrel" if c.endswith("r2=0.0") else "track"
    return "class"


FAMS = [("hom", "homogeneous (1 cell)"), ("unrel", "continuous slopes unrelated to activity (2 cells)"),
        ("track", "continuous slopes tracking activity (4 cells)"), ("class", "two classes (3 cells)")]


def bic_k():
    bic = pd.read_csv(SIM / "mixture_bic_choice.csv").set_index("cell")
    out = {}
    for c, row in bic.iterrows():
        ks = {1: row.bic_picks_K1, 2: row.bic_picks_K2, 4: row.bic_picks_K4}
        k = max(ks, key=ks.get)
        assert ks[k] == 100, (c, ks)
        out[c] = k
    return out


# ---- table 2: estimator-by-estimand map ------------------------------------------------
def table_2():
    rt = pd.read_csv(SIM / "recovery_target.csv")
    rc = pd.read_csv(SIM / "recovery_cross.csv")
    mk = pd.read_csv(SIM / "mixture_class_recovery_S3_K2.csv")
    tr = pd.read_csv(SIM / "truth_by_cell.csv")
    old = pd.read_csv(OLD / "tab_sim_recovery.csv")
    kpick = bic_k()
    cells = list(pd.read_csv(SIM / "design_cells.csv").sort_values("cell_index").cell)

    def tgt(est, key):
        d = rt[(rt.estimator == est) & (rt.key == key)]
        return d[["cell", "stat", "bias"]]

    def cross(est, key, estimand):
        d = rc[(rc.estimator == est) & (rc.key == key) & (rc.estimand == estimand)]
        return d[["cell", "stat", "bias"]]

    def mix_mean():
        return pd.concat([tgt(f"mixture_K{kpick[c]}", "class_weighted_mean").query("cell == @c") for c in cells])

    # check: the cross-table bias of the pooled fit against the actor average is E1 minus E2 of the truth table
    chk = cross("pooled", "E1", "E2").merge(tr[["cell", "stat", "E1_minus_E2_mean"]], on=["cell", "stat"])
    chk = chk[chk.stat.isin(["prior_edge", "popularity"])]
    assert (abs(chk.bias - chk.E1_minus_E2_mean) < 0.02).all(), chk

    AA = "actor average (E2)"
    rows_spec = [
        ("pooled fit", "pooled target (E1)", tgt("pooled", "E1"), "pooled"),
        ("pooled fit", AA, cross("pooled", "E1", "E2"), None),
        ("activity-interacted pooled fit, slope at average activity", "moderated slope at average activity (E5)",
         tgt("interacted", "E5_intercept"), None),
        ("activity-interacted pooled fit, slope at average activity", AA, cross("interacted", "E5_intercept", "E2"), None),
        ("capped-weight fit", AA, tgt("capped", "E2"), "capped weights"),
        ("two-stage fit", "actor average over actors with 100+ events", tgt("two_stage", "E2"), "two-stage"),
        ("two-stage fit", AA, cross("two_stage", "E2", "E2"), None),
        ("random-slope fit", AA, tgt("random_slope", "E2"), "random slope"),
        ("volume-adjusted random-slope fit", AA, tgt("random_slope_logn", "E2"), "volume-adjusted random slope"),
        ("subgroup fits (two labeled groups)", "labeled-group estimate (E3)",
         pd.concat([tgt("subgroup", "E3_label0"), tgt("subgroup", "E3_label1")]), None),
        ("subgroup fits (two labeled groups)", "slope of the class the label is aligned with (E4)",
         pd.concat([cross("subgroup", "E3_label0", "E4_class0"), cross("subgroup", "E3_label1", "E4_class1")]), None),
        ("mixture, class-weighted mean at the K chosen by BIC", AA, mix_mean(), "mixture, class-weighted mean"),
        ("mixture, class slopes at K = 2", "true class slopes (E4)",
         mk[mk.K == 2][["cell", "stat", "bias"]], None),
    ]

    def rng(v):
        lo, hi = round(float(v.min()), 2) + 0.0, round(float(v.max()), 2) + 0.0
        f = lambda x: "0.00" if x == 0 else f"{x:+.2f}"
        return f(lo) if lo == hi else f"{f(lo)} to {f(hi)}"

    rows = []
    for est, against, d, oldname in rows_spec:
        d = d.copy()
        d["fam"] = d.cell.map(family)
        for s, sl in [("prior_edge", "prior edge"), ("popularity", "popularity")]:
            row = {"estimator": est, "bias scored against": against, "statistic": sl}
            for fk, fl in FAMS:
                v = d[(d.fam == fk) & (d.stat == s)].bias
                row[fl] = rng(v) if len(v) else "n/a"
                if oldname is not None and len(v):       # same numbers as the earlier recovery table
                    o = old[(old.estimator == oldname) & old.cell.map(family).eq(fk)][f"{sl}: bias"]
                    assert len(o) == len(v) and close(o.min(), v.min(), 1e-9) and close(o.max(), v.max(), 1e-9), (est, fk, s)
            rows.append(row)
    df = pd.DataFrame(rows)
    notes = [
        "Note. Each entry is the range, over the cells of that family, of the bias (mean estimate minus the exact target, 100 "
        "replications per cell) on the prior edge and popularity slopes; a single value means the range rounds to one number. "
        "The column 'bias scored against' names the target of each row. Rows scored against a target that is not the "
        "estimator's own show how far the estimator sits from the actor average (or, for subgroup fits, from the slope of the class "
        "its label is aligned with). The moderated slope is evaluated at average activity. Two-stage fits use actors with 100 or more "
        "events and its own target is the actor average over those actors. The mixture row uses the class count chosen by BIC "
        "(1 in the homogeneous cell, 4 in every continuous-slope cell, 2 in every two-class cell); its class-weighted mean is scored "
        "against the actor average, and its class slopes at K = 2 against the true class slopes. n/a: the target is not defined in that family. "
        "True values: prior edge 1.0 and popularity 0.5 in the homogeneous cell; in the two-class cells the classes have "
        "prior edge 1.0 and 0.2 and popularity 0.5 and 0.1 on average over actors as tabulated in truth_by_cell.csv.",
        "Sources: outputs/sim_full/tables/recovery_target.csv (own target), recovery_cross.csv (other targets), "
        "mixture_class_recovery_S3_K2.csv (class slopes), mixture_bic_choice.csv (K). Cells: S1; S2 with r2 = 0 (slope SD 0.5, 1.0); "
        "S2 with r2 = 0.5 or 0.9 (slope SD 0.5, 1.0); S3 with rho = 0, 0.5, 0.9.",
    ]
    return df, notes


def _fix_table_2_truth_note(df, notes):
    """Replace the hard-coded class-slope sentence in the note by values read from truth_by_cell.csv."""
    tr = pd.read_csv(SIM / "truth_by_cell.csv")
    t = tr[tr.cell.str.startswith("S3")]
    v = {}
    for s in ("prior_edge", "popularity"):
        x = t[t.stat == s]
        assert x.E4_class0_mean.nunique() == 1 and x.E4_class1_mean.nunique() == 1
        v[s] = (float(x.E4_class0_mean.iloc[0]), float(x.E4_class1_mean.iloc[0]), x.E2_mean.round(2).unique())
    h = tr[tr.cell == "S1"].set_index("stat").E2_mean
    assert close(h["prior_edge"], 1.0) and close(h["popularity"], 0.5)
    sent = (f"True values: prior edge {h['prior_edge']:.1f} and popularity {h['popularity']:.1f} in the homogeneous cell; in the "
            f"two-class cells the class slopes are {v['prior_edge'][0]:.1f} and {v['prior_edge'][1]:.1f} on prior edge and "
            f"{v['popularity'][0]:.1f} and {v['popularity'][1]:.1f} on popularity "
            f"(actor average {', '.join(f'{a:.2f}' for a in v['prior_edge'][2])} and "
            f"{', '.join(f'{a:.2f}' for a in v['popularity'][2])}).")
    i = notes[0].index("True values:")
    notes[0] = notes[0][:i] + sent
    return notes


# ---- table 3: data and weight concentration --------------------------------------------
def table_3():
    old = pd.read_csv(OLD / "tab_gh_data.csv")
    dg = pd.read_csv(TAB / "diag_effective_sample.csv")
    rows = []
    for u, lab in UNITS:
        o = old[old.unit == lab]
        assert len(o) == 1
        o = o.iloc[0]
        pe = dg[(dg.unit == u) & (dg.stat == "prior_edge")].iloc[0]
        ev = dg[(dg.unit == u) & (dg.stat == "(event share)")].iloc[0]
        # the event share of flagged bot accounts in the diagnostics file is the one in the data table
        assert abs(ev.w_any_bot - float(o["share of events from bot accounts"])) < 0.006, (u, ev.w_any_bot)
        rows.append({
            "unit": lab,
            "actors": int(o["actors"]),
            "modeled events": int(o["modeled events (table 3.1)"]),
            "events used in fits": int(o["events used in fits"]),
            "median events per actor": f'{float(o["median events per actor"]):g}',
            "share of events held by top 5% of actors": f'{float(o["share of events held by top 5% of actors"]):.2f}',
            "share of prior edge weight held by top 5% of actors": f"{pe.top5pct:.2f}",
            "actors carrying half of the prior edge weight": int(pe.actors_for_50pct),
            "bot accounts (flagged)": int(o["bot accounts (flagged)"]),
            "share of events from bot accounts": f'{float(o["share of events from bot accounts"]):.2f}',
            "share of prior edge weight on bot accounts": f"{pe.w_any_bot:.2f}",
            "accounts removed in without-bot fits": int(o["accounts removed in without-bot fits"]),
            "share of events, bot accounts plus the two automation accounts added after the pilot": f"{ev.w_any_bot_ext:.2f}",
            "share of prior edge weight, same accounts": f"{pe.w_any_bot_ext:.2f}",
        })
    df = pd.DataFrame(rows)
    t = df.set_index("unit").T.reset_index().rename(columns={"index": "quantity"})
    notes = [
        "Note. Actors are accounts within a project; the pooled unit (all four projects) counts actors within project. "
        "Events used in fits differ from modeled events in home-assistant and in the pooled unit because 82 short home-assistant "
        "choice sets are dropped by design before fitting. Weight is the actor's first-order weight in the pooled estimate of "
        "the prior edge slope (the first-order form in Section 3, which tends to overstate concentration); weights sum to one and, with several statistics, a few are slightly negative, which is why the bot "
        "weight share in scikit-learn is -0.01. 'Actors carrying half' is the smallest number of actors whose weights sum to one half.",
        "Bot accounts are flagged by the platform label or the login pattern (16 accounts in the pooled unit). The without-bot fits also "
        "remove two automation accounts added after the pilot, both in rust, which those two flags miss; the last two rows give the "
        "shares with those two accounts included. This addition was decided after seeing results.",
        "Sources: outputs/tables_paper/tab_gh_data.csv (from outputs/descriptives/table_3_1.md and integrity_counts.csv); "
        "outputs/round_b/full/tables/diag_effective_sample.csv, rows stat = prior_edge (columns top5pct, actors_for_50pct, w_any_bot, "
        "w_any_bot_ext) and stat = (event share) (column w_any_bot_ext).",
    ]
    write("table_3", df, "Table 3. Trace data and weight concentration by unit", notes, body=md(t))


# ---- table 4: divergence ---------------------------------------------------------------
E_OLD = {"E1 pooled": "pooled (E1)", "E5 pooled + out-in": "pooled with out-in (E5)", "capped": "capped weights",
         "two-stage E2_n100": "two-stage", "random slope": "random slope",
         "random slope logn": "volume-adjusted random slope"}
E_NEW = [("E1 pooled", "pooled fit"), ("E5 pooled + out-in", "pooled fit with out-in assortativity"),
         ("INT", "activity-interacted pooled fit (post hoc), at average activity"),
         ("capped", "capped-weight fit"), ("two-stage E2_n100", "two-stage fit (actors with 100+ events)"),
         ("random slope", "random-slope fit"), ("random slope logn", "volume-adjusted random-slope fit")]


def table_4():
    d = pd.read_csv(TAB / "divergence_long.csv")
    old = pd.read_csv(OLD / "tab_gh_divergence.csv")
    g = pd.read_csv(G4 / "g4_summary.csv")
    g = g[(g.run == "e5w_posthoc") & (g.fit == "interacted, w pooled")]
    e5 = json.loads((G4 / "e5w_posthoc.json").read_text(encoding="utf-8"))
    rb = pd.read_csv(TAB / "rs_boot.csv")
    rm = pd.read_csv(TAB / "rs_main.csv")
    rcv = pd.read_csv(TAB / "rs_convergence.csv")

    def drow(unit, est, stat):
        r = d[(d.unit == unit) & (d.estimator == est) & (d.stat == stat)]
        return r.iloc[0] if len(r) == 1 else None

    def inter(unit, stat):
        """post hoc activity-interacted pooled fit: estimate (naive SE)."""
        r = g[(g.unit == unit) & (g.stat == stat)]
        assert len(r) == 1
        j = e5[f"{unit}|pooled"]
        assert close(r.estimate.iloc[0], j["beta"][stat], 1e-9)
        b = round(j["beta"][stat], 2) + 0.0          # no negative zero
        return f'{b:.2f} ({j["se_naive"][stat]:.2f})'

    def cell(unit, est, stat):
        if est == "INT":
            return "" if stat == "out_in" else inter(unit, stat)
        x = drow(unit, est, stat)
        if x is None:
            return ""
        s = ci(x.estimate, x.ci_lo, x.ci_hi)
        if est.startswith("random slope") and stat in ("is_pr", "own_target"):
            s += DAG
        return s

    rows = []
    for est, elab in E_NEW:
        r = {"block": "A: all four projects, all statistics", "unit": "all four projects", "estimator": elab}
        for s, slab in STATS:
            r[slab] = cell("all", est, s)
            if est != "INT":       # same string as the earlier divergence table (old label 'out-in')
                o = old[(old.block.str.startswith("A")) & (old.estimator == E_OLD[est])].iloc[0]
                ov = o["out-in" if s == "out_in" else slab]
                assert ("" if pd.isna(ov) else ov) == r[slab].replace(DAG, ""), (est, s, ov, r[slab])
        rows.append(r)
    for u, lab in UNITS[:4]:
        for est, elab in E_NEW:
            r = {"block": "B: prior edge by project", "unit": lab, "estimator": elab}
            for s, slab in STATS:
                r[slab] = cell(u, est, s) if s == "prior_edge" else ""
            if est != "INT":
                o = old[(old.block.str.startswith("B")) & (old.unit == lab) & (old.estimator == E_OLD[est])].iloc[0]
                assert o["prior edge"] == r["prior edge"], (u, est)
            rows.append(r)
    # block C: slope SD and volume term of the two random-slope fits, prior edge
    crow = []
    for u, lab in UNITS[::-1][:1] + UNITS[:4]:
        def q(est, quantity):
            x = rb[(rb.unit == u) & (rb.estimator == est) & (rb.quantity == quantity) & (rb.stat == "prior_edge")]
            assert len(x) == 1
            x = x.iloc[0]
            m = rm[(rm.unit == u) & (rm.version == "primary") & (rm.estimator == est) & (rm.stat == "prior_edge")].iloc[0]
            assert close(x.full, m[quantity], 1e-9) and bool(m.converged)
            return ci(x.full, x.lo_all, x.hi_all)
        # the interval of the mean in rs_boot is the one in the divergence table
        for est, dl in (("random_slope", "random slope"), ("random_slope_logn", "random slope logn")):
            x = rb[(rb.unit == u) & (rb.estimator == est) & (rb.quantity == "mean") & (rb.stat == "prior_edge")].iloc[0]
            y = drow(u, dl, "prior_edge")
            assert close(x.full, y.estimate, 1e-9) and close(x.lo_all, y.ci_lo, 1e-9) and close(x.hi_all, y.ci_hi, 1e-9)
        cv = rcv[(rcv.unit == u) & (rcv.estimator == "random_slope_logn")].iloc[0]
        cp = rcv[(rcv.unit == u) & (rcv.estimator == "random_slope")].iloc[0]
        crow.append({
            "unit": lab,
            "random-slope fit: SD of the prior edge slope": q("random_slope", "sd"),
            "volume-adjusted fit: SD of the prior edge slope": q("random_slope_logn", "sd"),
            "volume-adjusted fit: volume term γ on prior edge": q("random_slope_logn", "gamma"),
            "resamples meeting the stopping rule (of 200): random slope": int(cp.converged),
            "same: volume-adjusted": int(cv.converged),
        })
    cdf = pd.DataFrame(crow)
    df = pd.DataFrame(rows)
    full = pd.concat([df, cdf.assign(block="C: slope SD and volume term, prior edge")], ignore_index=True)

    a = df[df.block.str.startswith("A")].drop(columns=["block", "unit"])
    b = df[df.block.str.startswith("B")]
    bw = b.pivot(index="unit", columns="estimator", values="prior edge").reindex([l for _, l in UNITS[:4]])
    bw = bw[[e for _, e in E_NEW]].T
    bw.loc["actors"] = [str(int(drow(u, "E1 pooled", "prior_edge").n_actors)) for u, _ in UNITS[:4]]
    bw.loc["actors with 100+ events (two-stage fit)"] = [str(int(drow(u, "two-stage E2_n100", "prior_edge").n_actors))
                                                         for u, _ in UNITS[:4]]
    bw = bw.reset_index().rename(columns={"index": "estimator"})
    n_all = int(drow("all", "E1 pooled", "prior_edge").n_actors)
    n_ts = int(drow("all", "two-stage E2_n100", "prior_edge").n_actors)
    assert (n_all, n_ts) == (797, 199)
    body = (f"**Block A. The pooled unit (all four projects, {n_all} actors), all statistics, estimate [95% interval]**\n\n" + md(a)
            + "\n**Block B. Prior edge by project**\n\n" + md(bw)
            + "\n**Block C. Spread of the prior edge slope across actors, and the volume term, estimate [95% interval]**\n\n" + md(cdf))
    gall = rb[(rb.unit == "all") & (rb.estimator == "random_slope_logn") & (rb.quantity == "gamma") & (rb.stat == "prior_edge")].iloc[0]
    notes = [
        "Note. Intervals are 95% percentile intervals from an actor bootstrap within project (B = 200); they are not presented as calibrated. "
        f"{DAG} Common slope shared by all actors, not the mean of a random slope: pull request and own target were fitted as common slopes "
        "in both random-slope fits, a choice made after seeing results. Out-in assortativity enters only the second fit. "
        f"The two-stage fit uses actors with 100 or more events only ({n_ts} of {n_all} in the pooled unit), so it describes a different set "
        "of actors from the other rows.",
        "The activity-interacted pooled fit was added after seeing results. It interacts each of the six network statistics with "
        "standardized log activity in the history period (pull request and own target enter as main effects only); the entry is the slope at average "
        "activity with its naive standard error in parentheses. The naive standard errors ignore clustering by actor and are too small; "
        "no bootstrap interval exists for this fit. In the pooled unit activity is standardized over all 797 actors; standardizing within "
        f'project gives {e5["all|within"]["beta"]["prior_edge"]:.2f} on prior edge.',
        f"Block C: the volume term γ is the change in an actor's expected prior edge slope per standard deviation of log event count "
        f"in the volume-adjusted random-slope fit (pooled unit {gall.full:.2f} [{gall.lo_all:.2f}, {gall.hi_all:.2f}]). Intervals use all 200 resamples, "
        "including those in which the fit did not meet the stopping rule; the last two columns give how many did.",
        "Sources: outputs/round_b/full/tables/divergence_long.csv (estimate, ci_lo, ci_hi); rs_boot.csv (quantity sd and gamma, columns full, "
        "lo_all, hi_all), checked against rs_main.csv (version primary); rs_convergence.csv; outputs/round_b/full/g4/e5w_posthoc.json "
        "(beta, se_naive), checked against g4_summary.csv. The CSV stacks the three blocks (column block).",
    ]
    write("table_4", full, "Table 4. The pooled estimate against actor-level estimates", notes, body=body)


# ---- table 5: labels -------------------------------------------------------------------
def table_5():
    d = pd.read_csv(TAB / "divergence_long.csv")
    old = pd.read_csv(OLD / "tab_gh_labels.csv")
    g = pd.read_csv(G4 / "g4_summary.csv")
    sr = pd.read_csv(TAB / "sens_random_slopes.csv")
    sp = pd.read_csv(TAB / "sens_pooled.csv")
    ic = pd.read_csv(TAB / "integrity_counts.csv")
    wt = pd.read_csv(WT, dtype={"tier": str})
    rj = json.loads((G4 / "rust_any_bot_ext.json").read_text(encoding="utf-8"))
    TIER = {"1": "activity tier 1 (least active)", "2": "activity tier 2", "3": "activity tier 3 (most active)"}

    def drow(unit, est):
        r = d[(d.unit == unit) & (d.estimator == est) & (d.stat == "prior_edge")]
        return r.iloc[0] if len(r) == 1 else None

    def oldrow(lab, row):
        o = old[(old.unit == lab) & (old.row == row)]
        assert len(o) == 1, (lab, row)
        return o.iloc[0]

    rows, gaps = [], {}
    for u, lab in UNITS:
        e1, rs = drow(u, "E1 pooled"), drow(u, "random slope")
        tot = int(e1.n_events)
        o = oldrow(lab, "all actors")
        assert o.pooled == ci(e1.estimate, e1.ci_lo, e1.ci_hi) and o["random slope mean"] == ci(rs.estimate, rs.ci_lo, rs.ci_hi)

        def add(block, row, na, ne, p, r, conv=True, gap=None):
            rows.append({"unit": lab, "block": block, "row": row, "actors": na, "events": ne,
                         "share of events": f"{ne / tot:.2f}", "pooled fit [95% interval]": p,
                         "random-slope fit": r + ("" if conv else DDAG),
                         "gap (random slope minus pooled)": "" if gap is None else f"{gap:.2f}"})

        add("whole unit", "all actors", int(e1.n_actors), tot, ci(e1.estimate, e1.ci_lo, e1.ci_hi),
            ci(rs.estimate, rs.ci_lo, rs.ci_hi), gap=rs.estimate - e1.estimate)
        # without bot accounts
        nb = ic[(ic.unit == u) & (ic.version == "nobots")].iloc[0]
        s = sr[(sr.unit == u) & (sr.estimator == "random_slope") & (sr.quantity == "mean") & (sr.stat == "prior_edge")].iloc[0]
        p_old = sp[(sp.unit == u) & (sp.estimator == "pooled_E1") & (sp.stat == "prior_edge")].iloc[0].nobots
        if u == "rust-lang/rust":      # extended-flag human row (subgroup of the primary resamples)
            x = g[(g.run == "rust_any_bot_ext") & (g.fit.str.startswith("any_bot_ext=0")) & (g.stat == "prior_edge")].iloc[0]
            h = rj["full"]["any_bot_ext=0"]
            assert close(x.estimate, h["beta"]["prior_edge"], 1e-9) and (h["n_actors"], h["n_events"]) == (int(nb.n_actors), int(nb.n_events))
            b = np.array([r["any_bot_ext=0"]["beta"]["prior_edge"] for r in rj["boot"]])
            assert len(b) == 200 and close(np.percentile(b, 2.5), x.lo95, 1e-6) and close(np.percentile(b, 97.5), x.hi95, 1e-6)
        else:
            x = g[(g.run == "nobots_boot") & (g.unit == u) & (g.fit == "pooled_E1") & (g.stat == "prior_edge")].iloc[0]
        assert close(x.estimate, p_old, 1e-6), (u, x.estimate, p_old)       # same point as the earlier labels table
        o = oldrow(lab, "without bot accounts")
        assert o.pooled == f"{x.estimate:.2f}" and o["random slope mean"] == f"{s.nobots:.2f}"
        add("without bot accounts", "without bot accounts", int(nb.n_actors), int(nb.n_events), ci(x.estimate, x.lo95, x.hi95),
            f"{s.nobots:.2f}", bool(s.nobots_converged), gap=s.nobots - x.estimate)
        # activity tiers
        w = wt[wt.unit == u]
        if len(w) == 0:
            gaps[lab] = None
            continue
        gp, ne, na = [], [], []
        for t in ("1", "2", "3"):
            e3 = drow(u, f"E3 activity_tier={t}")
            wr = w[w.tier == t]
            pooled_wt = float(wr[wr.stat == "pooled_beta:prior_edge"].value.iloc[0])
            rsm = float(wr[wr.stat == "rs_mean:prior_edge"].value.iloc[0])
            cv = str(wr[(wr.estimator == "random_slope") & (wr.stat == "converged")].value.iloc[0]).lower() == "true"
            assert abs(pooled_wt - e3.estimate) < 1e-4
            assert (int(wr.n_actors.iloc[0]), int(wr.n_events.iloc[0])) == (int(e3.n_actors), int(e3.n_events))
            o = oldrow(lab, TIER[t])
            assert o.pooled == ci(e3.estimate, e3.ci_lo, e3.ci_hi) and o["random slope mean"] == f"{rsm:.2f}"
            assert (o["random slope converged"] == "yes") == cv
            add("activity tier", TIER[t], int(e3.n_actors), int(e3.n_events), ci(e3.estimate, e3.ci_lo, e3.ci_hi),
                f"{rsm:.2f}", cv, gap=rsm - pooled_wt)
            gp.append(rsm - pooled_wt)
            ne.append(int(e3.n_events))
            na.append(int(e3.n_actors))
        wa = w[w.tier == "all"]
        whole = float(wa[wa.stat == "rs_mean:prior_edge"].value.iloc[0]) - float(wa[wa.stat == "pooled_beta:prior_edge"].value.iloc[0])
        assert abs(whole - (rs.estimate - e1.estimate)) < 1e-4
        assert sum(ne) == tot and sum(na) == int(e1.n_actors)
        gp, ne, na = np.array(gp), np.array(ne), np.array(na)
        ev_w, ac_w = (gp * ne).sum() / ne.sum(), (gp * na).sum() / na.sum()
        gaps[lab] = (whole, ev_w, ac_w)
        for nm, v in (("event-weighted", ev_w), ("actor-weighted", ac_w)):
            rows.append({"unit": lab, "block": "gap remaining within tiers", "row": f"mean within-tier gap, {nm}",
                         "actors": int(e1.n_actors), "events": tot, "share of events": "",
                         "pooled fit [95% interval]": "", "random-slope fit": "",
                         "gap (random slope minus pooled)": f"{v:.2f}", "share of whole-unit gap": f"{v / whole:.2f}"})
    df = pd.DataFrame(rows)
    df["share of whole-unit gap"] = df["share of whole-unit gap"].fillna("")
    a = gaps["all four projects"]
    assert round(a[1] / a[0], 2) == 0.67 and round(a[2] / a[0], 2) == 0.39     # within_tier.md: 67% and 39%
    body = ""
    for u, lab in UNITS[::-1][:1] + UNITS[:4]:
        x = df[(df.unit == lab) & (df.block != "gap remaining within tiers")].drop(columns=["unit", "block", "share of whole-unit gap"])
        body += f"**{lab}**\n\n" + md(x)
        gq = gaps[lab]
        if gq is None:
            body += "\nActivity tiers: not fitted (32 actors).\n\n"
        else:
            body += (f"\nShare of the whole-unit gap ({gq[0]:.2f}) that remains within tiers: event-weighted {100 * gq[1] / gq[0]:.0f}% "
                     f"(mean within-tier gap {gq[1]:.2f}), actor-weighted {100 * gq[2] / gq[0]:.0f}% ({gq[2]:.2f}).\n\n")
    xg = g[(g.run == "nobots_boot") & (g.unit == "rust-lang/rust") & (g.fit == "pooled_E1") & (g.stat == "prior_edge")].iloc[0]
    notes = [
        "Note. Prior edge slope. Pooled-fit intervals are 95% percentile intervals from an actor bootstrap within project (B = 200), not "
        "presented as calibrated. The random-slope entry is the mean of the actor slopes; it has an interval for the whole unit only, "
        "because the fits without bot accounts and within tiers were not bootstrapped. "
        f"{DDAG} The random-slope fit did not meet the stopping rule. The fits without bot accounts, the within-tier random-slope "
        "fits and the bootstrap for the pooled fits without bot accounts were all added after seeing results.",
        "Without bot accounts: accounts flagged by the platform label or login pattern are removed, together with the two automation "
        "accounts added after the pilot (both in rust). For rust the row is the group of accounts outside that extended flag in the "
        f"main bootstrap resamples; refitting on resamples of those accounts alone gives [{xg.lo95:.2f}, {xg.hi95:.2f}].",
        "Activity tiers are terciles of activity in the history period. Gaps are computed from unrounded estimates, so a gap can differ by 0.01 from the difference of the printed entries. Share of the whole-unit gap remaining within tiers = "
        "[sum over tiers t of s_t (m_t - b_t)] / (m - b), where b_t and m_t are the pooled and random-slope estimates within tier t, "
        "b and m the whole-unit estimates, and s_t the tier's share of events (event-weighted) or of actors (actor-weighted). "
        "In scikit-learn (32 actors) only tier 3 has a pooled fit and no within-tier random-slope fit was run, so no tier rows are shown.",
        "The upper bounds for tier 1 in the three large projects (about 10 to 11) are wide because the least active actors contribute few "
        "events each and some resamples come close to separation on prior edge, where the slope is not bounded above.",
        "Sources: outputs/round_b/full/tables/divergence_long.csv (whole unit; tier pooled fits, estimator E3 activity_tier=k); "
        "outputs/round_b/full/g4/g4_summary.csv (run nobots_boot, fit pooled_E1; run rust_any_bot_ext, fit any_bot_ext=0) and "
        "rust_any_bot_ext.json; sens_random_slopes.csv (column nobots); integrity_counts.csv (version nobots); "
        "outputs/round_b/full/within_tier/within_tier.csv (rs_mean:prior_edge, pooled_beta:prior_edge, converged).",
    ]
    write("table_5", df, "Table 5. Do labels close the gap? Prior edge by labeled group", notes, body=body)


# ---- supplement S3: full simulation recovery --------------------------------------------
def table_S3():
    old = pd.read_csv(OLD / "tab_sim_recovery.csv", keep_default_na=False, na_values=[""])
    rt = pd.read_csv(SIM / "recovery_target.csv")
    cells = list(pd.read_csv(SIM / "design_cells.csv").sort_values("cell_index").cell)
    ren = {"pooled": "pooled fit", "random slope": "random-slope fit",
           "volume-adjusted random slope": "volume-adjusted random-slope fit", "capped weights": "capped-weight fit",
           "two-stage": "two-stage fit", "two-stage, precision-weighted": "two-stage fit, precision-weighted",
           "mixture, class-weighted mean": "mixture, class-weighted mean"}
    # the earlier table agrees with the source file, row by row
    emap = {"pooled": ("pooled", "E1"), "random slope": ("random_slope", "E2"),
            "volume-adjusted random slope": ("random_slope_logn", "E2"), "capped weights": ("capped", "E2"),
            "two-stage": ("two_stage", "E2"), "two-stage, precision-weighted": ("two_stage", "E2_precision_weighted")}
    for _, o in old.iterrows():
        e, k = emap.get(o.estimator, (f"mixture_K{int(o.K)}" if not pd.isna(o.K) else None, "class_weighted_mean"))
        for s, sl in (("prior_edge", "prior edge"), ("popularity", "popularity")):
            x = rt[(rt.cell == o.cell) & (rt.estimator == e) & (rt.key == k) & (rt.stat == s)]
            assert len(x) == 1 and close(x.bias.iloc[0], o[f"{sl}: bias"], 1e-9) and close(x.est_mean.iloc[0], o[f"{sl}: estimate"], 1e-9)
    extra = [("subgroup fits, labeled group 1", "subgroup", "E3_label0", "labeled-group estimate (E3)"),
             ("subgroup fits, labeled group 2", "subgroup", "E3_label1", "labeled-group estimate (E3)"),
             ("activity-interacted pooled fit, slope at average activity", "interacted", "E5_intercept",
              "moderated slope at average activity (E5)"),
             ("activity-interacted pooled fit, change in slope per SD of activity", "interacted", "E5_slope_w",
              "moderated slope, activity term (E5)")]
    rows = []
    for c in cells:
        o = old[old.cell == c].copy()
        o["estimator"] = o.estimator.map(ren)
        o["target"] = o.target.str.replace("actor average over actors with 100+ events (E2_n100)",
                                           "actor average over actors with 100+ events", regex=False)
        o["target"] = o.target.str.replace("pooled (E1)", "pooled target (E1)", regex=False)
        rows += o.to_dict("records")
        for disp, e, k, target in extra:
            row = {"cell": c, "estimator": disp, "target": target, "K": np.nan}
            for s, sl in (("prior_edge", "prior edge"), ("popularity", "popularity")):
                x = rt[(rt.cell == c) & (rt.estimator == e) & (rt.key == k) & (rt.stat == s)]
                assert len(x) == 1, (c, e, k, s)
                x = x.iloc[0]
                flag = (abs(x.bias) > 0.05) and (abs(x.bias) > 2 * x.mcse_bias)
                assert flag == bool(x.flag)
                row.update({f"{sl}: truth": x.truth_mean, f"{sl}: estimate": x.est_mean, f"{sl}: bias": x.bias,
                            f"{sl}: MC SE": x.mcse_bias, f"{sl}: flag": "*" if flag else ""})
            rows.append(row)
    df = pd.DataFrame(rows)
    df["cell"] = df.cell.map(cell_label)
    show = df.copy()
    for c in show.columns:
        if c.endswith(("truth", "estimate", "bias", "MC SE")):
            show[c] = show[c].map(lambda v: z(v, 3))
    show["K"] = show.K.map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    show = show.fillna("")
    notes = [
        "Note. Bias = mean estimate minus the exact target of each replication, over 100 replications. MC SE = SD of the error / 10. "
        "* = |bias| > 0.05 and |bias| > 2 MC SE. Mixture: class count chosen by BIC (column K), class-weighted mean against the actor average. "
        "Labeled group 1 is the group aligned with the first class; each labeled group is scored against its own exact "
        "labeled-group target (E3).",
        "Sources: outputs/tables_paper/tab_sim_recovery.csv (first seven rows of each cell; checked against recovery_target.csv) and "
        "outputs/sim_full/tables/recovery_target.csv, estimator subgroup (keys E3_label0, E3_label1) and interacted (keys E5_intercept, E5_slope_w).",
    ]
    write("table_S3", df, "Table S3. Simulation recovery, every cell and estimator", notes, body=md(show))


# ---- supplement S4, S5, S6, S9: earlier tables, relabelled ------------------------------
def table_S4():
    df = pd.read_csv(OLD / "tab_sim_confirm.csv")
    df["cell"] = df.cell.map(cell_label)
    show = df.copy()
    for c in show.columns[1:]:
        show[c] = show[c].map(lambda v: z(v, 3))
    notes = ["Note. Volume-adjusted random-slope fit, bias against the actor average (E2). 25 replications per cell ('as run' is the first 25 "
             "replications of the main run). 'Given generator's measure': the same worlds, with the fit given the activity measure that "
             "generated the slopes. 'Worlds built on its own measure' are different worlds, in which slopes are generated from the log event "
             "count the fit uses. Paired difference: same worlds and seeds; its SE is over the 25 pairs. The cell with slope SD 0.5 and no "
             "activity-tied variance was not part of the follow-up.",
             "Source: outputs/tables_paper/tab_sim_confirm.csv (from outputs/sim_confirm/tables/headline.csv and paired_differences.csv)."]
    write("table_S4", df, "Table S4. Follow-up on the volume-adjusted random-slope fit", notes, body=md(show))


def table_S5():
    df = pd.read_csv(OLD / "tab_s4_k1.csv")
    wl = {"W0: equal rates": "equal rates", "W1: three rate classes": "three rate classes",
          "W2: real activity skew": "real activity skew",
          "W3: real skew plus common recent-activity response": "real skew plus a common response to recent activity"}
    fl = {"naive mixture": "naive mixture", "intensity, no frailty": "intensity mixture without frailty",
          "intensity with frailty": "intensity mixture with frailty"}
    assert set(df.world) == set(wl) and set(df.family) == set(fl)
    df["world"] = df.world.map(wl)
    df["family"] = df.family.map(fl)
    df = df.rename(columns={"family": "estimator"})
    show = df.copy()
    for c in show.columns:
        if "slope, one class" in c:
            show[c] = show[c].map(lambda v: z(v, 3))
        elif c.startswith("opposing"):
            show[c] = show[c].map(lambda v: z(v, 2))
    notes = ["Note. Slopes on log(1 + prior total events) (cumulative activity) and log(1 + events in the past 7 days) (recent activity). "
             "The true cumulative slope is 0 in every world; the true recent slope is 0 in the first three worlds and 0.5 in the last. "
             "Bias and MC SD are over 100 replications of the one-class fit. Opposing classes: share of the 100 replications in which the "
             "fitted class slopes on cumulative activity lie on both sides of the truth by more than the margin (0.1 is the main margin; "
             "0.05 is shown because the two disagree for the intensity mixture without frailty). Classes are summaries of the fitted "
             "mixture; in truth no class differs in these slopes.",
             "Source: outputs/tables_paper/tab_s4_k1.csv (from outputs/round_b/s4_full/tables/k1_bias.csv, class_range_opposing.csv, bic_choice.csv). "
             "World codes in the source: W0 to W3 in the order listed."]
    write("table_S5", df, "Table S5. Initiation worlds: one-class slopes, opposing classes and the K chosen by BIC", notes, body=md(show))


def table_S6():
    df = pd.read_csv(OLD / "tab_gh_mixture.csv")
    new = "same, with the two automation accounts added after the pilot"
    assert "same, with manual-list accounts" in df.columns
    df = df.rename(columns={"same, with manual-list accounts": new})
    notes = ["Note. Class counts K = 2 to 4 that pass the stability rule across 50 starts; scikit-learn has none. Class slopes carry 95% "
             "percentile intervals over all 200 bootstrap resamples, including resamples in which the partition does not reappear, so some "
             "are wide or span zero. The last column is the share of resamples whose partition has an adjusted Rand index (agreement between "
             "two partitions, 1 = identical, 0 = chance) of 0.80 or more with the full-data partition. Class numbers are the fit's own labels "
             "and carry no order across K. Classes are summaries of the fitted mixture, not a claim that discrete groups exist. Pull request "
             "and own target are common slopes shared by all classes (a choice made after seeing results). Accounts are counts only. The bot "
             "share uses the platform label or login flag; the next column adds the two automation accounts added after the pilot (rust only).",
             "Source: outputs/tables_paper/tab_gh_mixture.csv (from mixture_classes.csv, mixture_boot_class_slopes.csv, "
             "mixture_boot_reproduction.csv in outputs/round_b/full/tables/)."]
    write("table_S6", df, "Table S6. Latent classes at class counts that pass the stability rule", notes)


def table_S9():
    df = pd.read_csv(OLD / "tab_gh_refit.csv", keep_default_na=False)
    spec = {"pooled (E1)": "pooled fit", "pooled with out-in (E5)": "pooled fit with out-in assortativity"}
    assert set(df.specification) == set(spec)
    df["specification"] = df.specification.map(spec)
    df["coefficient"] = df.coefficient.replace({"out-in": "out-in assortativity"})
    notes = ["Note. Each pooled fit is refitted with a normal random intercept per target. A coefficient is flagged if it changes sign or "
             "shifts by more than the half-width of its actor-bootstrap interval. The shift over half-width column is an absolute ratio. "
             "The rust fit with out-in assortativity is marked variance not at maximum: its integrated likelihood is higher at twice the "
             "fitted variance, so its shifts are a lower bound in size. The refit uses a diagonal approximation, which in scikit-learn "
             "understates the variance by about 12%.",
             "Source: outputs/tables_paper/tab_gh_refit.csv (from outputs/refit_full/refit_criterion.csv)."]
    write("table_S9", df, "Table S9. Refit with a random intercept per target", notes)


# ---- supplement S7: metadata against the mixture ----------------------------------------
PART = {"platform_bot": "platform bot label", "login_bot": "login bot flag", "core": "core role",
        "activity_tier": "activity tier", "effort_high": "review-heavy"}


def _subset(s):
    return " x ".join(PART[x.strip()] for x in s.split(" x "))


def table_S7():
    m = pd.read_csv(TAB / "meta_crosstab_best.csv")
    b = pd.read_csv(TAB / "bots_and_partitions_ari.csv")
    m = m[(m["rank"] == 1) & m.stable]
    rows = []
    for u, lab in UNITS:
        for ver, vlab in (("primary", "all actors"), ("nobots", "without bot accounts")):
            bb = b[(b.unit == u) & (b.version == ver) & b.stable]
            for K in sorted(bb.K.unique()):
                x = bb[bb.K == K].set_index("partition").ari
                row = {"unit": lab, "mixture fitted on": vlab, "K": int(K)}
                if ver == "primary":
                    mm = m[(m.unit == u) & (m.K == K)].set_index("rule")
                    assert len(mm) == 3, (u, K)
                    mg, dr = mm.loc["ari_merge_small"], mm.loc["ari_drop_small"]
                    row.update({"best labels, small cells merged": _subset(mg.subset), "ARI, small cells merged": z(mg.ari, 3),
                                "best labels, small cells dropped": _subset(dr.subset), "ARI, small cells dropped": z(dr.ari, 3),
                                "actors dropped": int(dr.actors_in_small)})
                    # a single label under the merge rule is the single-partition ARI when no cell is small
                    if " x " not in mg.subset and mg.actors_in_small == 0:
                        assert abs(mg.ari - x[mg.subset]) < 1e-6
                else:
                    row.update({"best labels, small cells merged": "", "ARI, small cells merged": "",
                                "best labels, small cells dropped": "", "ARI, small cells dropped": "", "actors dropped": ""})
                row.update({"bot flag": z(x["any_bot"]) if ver == "primary" else "n/a",
                            "bot flag plus two automation accounts": z(x["any_bot_ext"]) if ver == "primary" else "n/a",
                            "core role": z(x["core"]), "activity tier": z(x["activity_tier"]),
                            "review-heavy": z(x["effort_high"])})
                rows.append(row)
    df = pd.DataFrame(rows)
    notes = [
        "Note. Adjusted Rand index (ARI; agreement between two partitions of the actors, 1 = identical, 0 = chance) between the mixture's "
        "partition and partitions built from metadata labels, for each class count K that passes the stability rule. Columns 4 to 8: the "
        "label or cross-tabulation of labels with the highest ARI among all subsets of the five labels, under two rules for cells with fewer than "
        "10 actors. 'Small cells merged': those cells are pooled into one cell. 'Small cells dropped': their actors are left out of the "
        "comparison. Reporting both rules was decided after seeing results. In pytorch the two rules differ sharply because the best "
        "label is the bot flag and its bot cell holds 6 accounts. The last five columns are the ARI of each single label, all cells kept. "
        "Rows 'without bot accounts' use the mixture refitted without bot accounts (added after seeing results); the cross-tabulation "
        "search was not run for those fits, and the bot flags do not vary (n/a). Classes are summaries of the fitted mixture.",
        "Sources: outputs/round_b/full/tables/meta_crosstab_best.csv (rank 1, stable K; rules ari_merge_small and ari_drop_small; columns "
        "subset, ari, actors_in_small); bots_and_partitions_ari.csv (versions primary and nobots, stable K; partitions any_bot, any_bot_ext, "
        "core, activity_tier, effort_high).",
    ]
    write("table_S7", df, "Table S7. Metadata labels against the mixture partition", notes)


# ---- supplement S8: sensitivity fits ---------------------------------------------------
def table_S8():
    sp = pd.read_csv(TAB / "sens_pooled.csv")
    sr = pd.read_csv(TAB / "sens_random_slopes.csv")
    ts = pd.read_csv(TAB / "two_stage_means.csv")
    ic = pd.read_csv(TAB / "integrity_counts.csv")
    d = pd.read_csv(TAB / "divergence_long.csv")
    oldd = pd.read_csv(OLD / "tab_gh_divergence.csv")
    rows = []
    for s, sl in (("prior_edge", "prior edge"), ("response", "response")):
        for u, lab in UNITS[::-1][:1] + UNITS[:4]:
            p = sp[(sp.unit == u) & (sp.estimator == "pooled_E1") & (sp.stat == s)].iloc[0]
            r = sr[(sr.unit == u) & (sr.estimator == "random_slope") & (sr.quantity == "mean") & (sr.stat == s)].iloc[0]
            v = sr[(sr.unit == u) & (sr.estimator == "random_slope_logn") & (sr.quantity == "mean") & (sr.stat == s)].iloc[0]
            t = ts[ts.unit == u].set_index("set")
            # primary values are those of the divergence table
            for est, val in (("E1 pooled", p.primary), ("random slope", r.primary), ("random slope logn", v.primary),
                             ("two-stage E2_n100", t.loc["all (= stored E2_n100)", s])):
                x = d[(d.unit == u) & (d.estimator == est) & (d.stat == s)].iloc[0]
                assert close(x.estimate, val, 1e-6), (u, est, s)
            if u == "all":
                o = oldd[oldd.block.str.startswith("A")].set_index("estimator")[sl]
                assert o["pooled (E1)"].startswith(f"{p.primary:.2f} ") and o["random slope"].startswith(f"{r.primary:.2f} ")
                assert o["two-stage"].startswith(f'{t.loc["all (= stored E2_n100)", s]:.2f} ')
            assert bool(r.chooser10_converged) and bool(v.chooser10_converged)
            n10 = int(ic[(ic.unit == u) & (ic.version == "chooser10")].n_actors.iloc[0])
            rows.append({
                "statistic": sl, "unit": lab,
                "pooled fit: main": f"{p.primary:.2f}",
                "pooled fit: history without bot actions": f"{p.humanhist:.2f}",
                "pooled fit: Butts scaling (different scale)": f"{p.butts:.2f}",
                "Butts scaling: same sign as main": "yes" if bool(p.butts_sign_agrees) else "no",
                "random-slope fit: main": f"{r.primary:.2f}",
                "random-slope fit: actors with 10+ events": f"{r.chooser10:.2f}",
                "volume-adjusted fit: main": f"{v.primary:.2f}",
                "volume-adjusted fit: actors with 10+ events": f"{v.chooser10:.2f}",
                "actors with 10+ events": n10,
                "two-stage fit: main (mean)": f'{t.loc["all (= stored E2_n100)", s]:.2f}',
                "two-stage fit: without actors with any |slope| > 5": f'{t.loc["drop actors with any |slope| > 5", s]:.2f}',
                "two-stage fit: median": f'{t.loc["median (all)", s]:.2f}',
                "two-stage actors: all / after trimming": f'{int(t.loc["all (= stored E2_n100)", "n"])} / {int(t.loc["drop actors with any |slope| > 5", "n"])}',
            })
    df = pd.DataFrame(rows)
    a = df[(df.statistic == "prior edge") & (df.unit == "all four projects")].iloc[0]
    assert (a["random-slope fit: actors with 10+ events"], a["volume-adjusted fit: actors with 10+ events"]) == ("2.14", "2.29")
    notes = [
        "Note. Point estimates; none of these fits was bootstrapped. 'History without bot actions': the history statistics are recomputed "
        "leaving out actions by bot accounts, with all actors kept as choosers. 'Butts scaling': statistics scaled as shares of past events "
        "rather than logged counts; the coefficients are on a different scale and only their sign is comparable with the main fit. These two "
        "versions exist for the pooled fits only; the random-slope, two-stage and mixture fits were not rerun under them. "
        "'Actors with 10+ events' refits both random-slope fits on actors with at least 10 modeled events (all ten fits met the stopping rule). "
        "Two-stage fit: the main entry is the unweighted mean of per-actor slopes over actors with 100 or more events; the trimmed entry drops actors "
        "with any slope above 5 in absolute value; the median is over all two-stage actors. The fits without bot accounts are in Table 5.",
        "Sources: outputs/round_b/full/tables/sens_pooled.csv (estimator pooled_E1; columns primary, humanhist, butts, butts_sign_agrees), "
        "sens_random_slopes.csv (quantity mean; columns primary, chooser10), two_stage_means.csv (sets 'all', 'drop actors with any |slope| > 5', "
        "'median (all)'), integrity_counts.csv (version chooser10).",
    ]
    body = ""
    for sl in ("prior edge", "response"):
        body += f"**{sl}**\n\n" + md(df[df.statistic == sl].drop(columns=["statistic"]).set_index("unit").T.reset_index()
                                      .rename(columns={"index": "fit"})) + "\n"
    write("table_S8", df, "Table S8. Sensitivity fits", notes, body=body)


def main():
    df, notes = table_2()
    notes = _fix_table_2_truth_note(df, notes)
    write("table_2", df, "Table 2. What each estimator recovers in simulation: bias by estimator, target and cell family", notes)
    table_3()
    table_4()
    table_5()
    table_S3()
    table_S4()
    table_S5()
    table_S6()
    table_S7()
    table_S8()
    table_S9()


if __name__ == "__main__":
    main()
