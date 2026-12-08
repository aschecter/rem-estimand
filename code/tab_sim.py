"""Publication tables for the simulation part of the ORM estimand paper.

Reads existing result tables only (no fitting). Writes CSV and Markdown to outputs/tables_paper/.
Every column is taken from, or computed by simple arithmetic on, a named file and column (README_sim.md).

Run:  PYTHONUTF8=1 python code/tab_sim.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
FULL = P / "outputs" / "sim_full" / "tables"
CONF = P / "outputs" / "sim_confirm" / "tables"
S4 = P / "outputs" / "round_b" / "s4_full" / "tables"
OUT = P / "outputs" / "tables_paper"

STAT_LABEL = {"prior_edge": "prior edge", "popularity": "popularity"}


def write(df, name, md_cols=None, fmt=None, note=""):
    """CSV with full precision; Markdown with the given display formats."""
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    fmt = fmt or {}
    show = df.copy()
    for c in show.columns:
        f = fmt.get(c)
        if f:
            show[c] = show[c].map(lambda v, f=f: "" if pd.isna(v) else format(v, f))
    show = show.fillna("")
    lines = ["| " + " | ".join(map(str, show.columns)) + " |",
             "|" + "|".join(["---"] * len(show.columns)) + "|"]
    for _, r in show.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    text = "\n".join(lines) + "\n" + (f"\n{note}\n" if note else "")
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print("saved", name, df.shape)


# ---- table 1: recovery against own target, by cell and estimator -------------
def tab_sim_recovery():
    """recovery_target.csv (bias, mcse_bias, truth_mean, est_mean, flag). Flag recomputed as
    |bias| > 0.05 and |bias| > 2 * mcse_bias and checked against the file's own flag column.
    Mixture row: class-weighted mean from estimator mixture_K{K}, K = the BIC-chosen K of that cell
    (mixture_bic_choice.csv: bic_picks_K1/K2/K4 = 100 of 100 in every cell)."""
    r = pd.read_csv(FULL / "recovery_target.csv")
    bic = pd.read_csv(FULL / "mixture_bic_choice.csv").set_index("cell")
    cells = list(pd.read_csv(FULL / "design_cells.csv").sort_values("cell_index").cell)
    kpick = {}
    for c in cells:
        row = bic.loc[c]
        ks = {1: row.bic_picks_K1, 2: row.bic_picks_K2, 4: row.bic_picks_K4}
        k = max(ks, key=ks.get)
        assert ks[k] == 100, (c, ks)
        kpick[c] = k
    # (display name, estimator in file (None = mixture), key, target label)
    specs = [
        ("pooled", "pooled", "E1", "pooled (E1)"),
        ("random slope", "random_slope", "E2", "actor average (E2)"),
        ("volume-adjusted random slope", "random_slope_logn", "E2", "actor average (E2)"),
        ("capped weights", "capped", "E2", "actor average (E2)"),
        ("two-stage", "two_stage", "E2", "actor average over actors with 100+ events (E2_n100)"),
        ("two-stage, precision-weighted", "two_stage", "E2_precision_weighted",
         "actor average over actors with 100+ events (E2_n100)"),
        ("mixture, class-weighted mean", None, "class_weighted_mean", "actor average (E2)"),
    ]
    rows = []
    for c in cells:
        for disp, est, key, target in specs:
            e = est if est else f"mixture_K{kpick[c]}"
            row = dict(cell=c, estimator=disp, target=target, K=kpick[c] if est is None else np.nan)
            for s in ["prior_edge", "popularity"]:
                d = r[(r.cell == c) & (r.estimator == e) & (r.key == key) & (r.stat == s)]
                assert len(d) == 1, (c, e, key, s, len(d))
                d = d.iloc[0]
                flag = (abs(d.bias) > 0.05) and (abs(d.bias) > 2 * d.mcse_bias)
                assert flag == bool(d.flag), (c, e, key, s)
                p = STAT_LABEL[s]
                row[f"{p}: truth"] = d.truth_mean
                row[f"{p}: estimate"] = d.est_mean
                row[f"{p}: bias"] = d.bias
                row[f"{p}: MC SE"] = d.mcse_bias
                row[f"{p}: flag"] = "*" if flag else ""
            rows.append(row)
    df = pd.DataFrame(rows)
    fmt = {c: ".3f" for c in df.columns if c.endswith(("truth", "estimate", "bias", "MC SE"))}
    fmt["K"] = ".0f"
    write(df, "tab_sim_recovery", fmt=fmt,
          note="Bias = mean estimate minus the per-replication exact target, over 100 replications. "
               "MC SE = SD of the error / sqrt(100). * = |bias| > 0.05 and |bias| > 2 MC SE. "
               "Mixture: BIC-chosen K (1 in S1, 4 in S2, 2 in S3), class-weighted mean against the actor average (E2).")


# ---- table 2: the volume-adjusted random slope, follow-up ---------------------
def tab_sim_confirm():
    """sim_confirm headline.csv (focal statistics only; pieces A = as run, reps 0-24 of the main run;
    B_logn_w = same worlds, given the generator's measure; C_logn_z = worlds built on the estimator's own measure)
    and paired_differences.csv (key E2, contrast 'B_logn_w - A': mean_diff, se_diff)."""
    h = pd.read_csv(CONF / "headline.csv")
    pdif = pd.read_csv(CONF / "paired_differences.csv")
    names = pd.read_csv(FULL / "design_cells.csv").set_index("cell_index").cell
    h = h[h.focal]
    pieces = {"A (round A, reps 0-24)": "as run", "B_logn_w": "given generator's measure",
              "C_logn_z": "worlds built on its own measure"}
    pdif = pdif[(pdif.key == "E2") & (pdif.contrast == "B_logn_w - A") & pdif.focal]
    rows = []
    for ci in sorted(h.cell_index.unique()):
        row = dict(cell=names[ci])
        for s in ["prior_edge", "popularity"]:
            p = STAT_LABEL[s]
            hs = h[(h.cell_index == ci) & (h.stat == s)].set_index("piece")
            for piece, lab in pieces.items():
                row[f"{p}: bias, {lab}"] = hs.loc[piece, "bias"]
                row[f"{p}: MC SE, {lab}"] = hs.loc[piece, "mcse_bias"]
                assert hs.loc[piece, "n"] == 25
            d = pdif[(pdif.cell_index == ci) & (pdif.stat == s)]
            assert len(d) == 1
            d = d.iloc[0]
            row[f"{p}: paired difference (given measure minus as run)"] = d.mean_diff
            row[f"{p}: SE of paired difference"] = d.se_diff
            # consistency: the paired difference is the difference of the two biases (same worlds, same truth)
            assert abs(d.mean_diff - (hs.loc["B_logn_w", "bias"] - hs.loc["A (round A, reps 0-24)", "bias"])) < 1e-6
        rows.append(row)
    df = pd.DataFrame(rows)
    fmt = {c: ".3f" for c in df.columns if c != "cell"}
    write(df, "tab_sim_confirm", fmt=fmt,
          note="Volume-adjusted random slope, bias against the actor average (E2). 25 replications per cell "
               "(reps 0-24 of the main run for 'as run'). Paired difference: same worlds, same seeds; its SE is "
               "over the 25 pairs. 'Worlds built on its own measure' are different worlds from the other two "
               "(slopes generated from the log-event measure the estimator uses). The cell with slope SD 0.5 and "
               "no activity-tied variance was not part of the follow-up.")


# ---- table 3: S4, one-class slopes, opposing classes, BIC K -------------------
def tab_s4_k1():
    """k1_bias.csv (stat total/recent: truth, mean, bias, mc_sd, mcse_bias), class_range_opposing.csv
    (opp_total_0.1 and opp_total_0.05 at K = 2, 3, 4: share of replications with class slopes on both sides of
    the truth by more than the margin), bic_choice.csv (K1..K4 = replications choosing each K; uncorrected BIC)."""
    k1 = pd.read_csv(S4 / "k1_bias.csv")
    opp = pd.read_csv(S4 / "class_range_opposing.csv")
    bic = pd.read_csv(S4 / "bic_choice.csv")
    worlds = {"W0": "equal rates", "W1": "three rate classes", "W2": "real activity skew",
              "W3": "real skew plus common recent-activity response"}
    fams = {"naive": "naive mixture", "int_nf": "intensity, no frailty", "int_fr": "intensity with frailty"}
    rows = []
    for w, wl in worlds.items():
        for f, fl in fams.items():
            row = dict(world=f"{w}: {wl}", family=fl)
            for s, sl in [("total", "cumulative"), ("recent", "recent")]:
                d = k1[(k1.world == w) & (k1.family == f) & (k1.stat == s)]
                assert len(d) == 1 and d.iloc[0].n == 100
                d = d.iloc[0]
                row[f"{sl} slope, one class: truth"] = d.truth
                row[f"{sl} slope, one class: bias"] = d.bias
                row[f"{sl} slope, one class: MC SD"] = d.mc_sd
            for m in ["0.1", "0.05"]:
                for K in [2, 3, 4]:
                    d = opp[(opp.world == w) & (opp.family == f) & (opp.K == K)]
                    assert len(d) == 1 and d.iloc[0].n == 100
                    row[f"opposing classes, K={K}, margin {m}"] = d.iloc[0][f"opp_total_{m}"]
            b = bic[(bic.world == w) & (bic.family == f)]
            assert len(b) == 1 and b.iloc[0].n == 100
            b = b.iloc[0]
            counts = {K: int(b[f"K{K}"]) for K in [1, 2, 3, 4] if int(b[f"K{K}"]) > 0}
            assert sum(counts.values()) == 100
            row["K chosen by BIC (replications of 100)"] = ", ".join(
                f"{K} ({n})" for K, n in sorted(counts.items(), key=lambda kv: -kv[1]))
            rows.append(row)
    df = pd.DataFrame(rows)
    fmt = {c: ".3f" for c in df.columns if "slope, one class" in c}
    fmt.update({c: ".2f" for c in df.columns if c.startswith("opposing")})
    write(df, "tab_s4_k1", fmt=fmt,
          note="Slopes on log(1 + prior total events) (cumulative) and log(1 + events in the past 7 days) (recent). "
               "Truth for cumulative is 0 in all worlds; for recent it is 0 in W0-W2 and 0.5 in W3. Bias and MC SD "
               "over 100 replications of the one-class fit. Opposing classes: share of the 100 replications in which "
               "the fitted class slopes lie on both sides of the cumulative truth by more than the margin "
               "(0.1 is the main margin; 0.05 shown because the two disagree for intensity, no frailty in W2 and W3). "
               "Classes are fitted summaries; the truth is that no class differs.")


def main():
    tab_sim_recovery()
    tab_sim_confirm()
    tab_s4_k1()


if __name__ == "__main__":
    main()
