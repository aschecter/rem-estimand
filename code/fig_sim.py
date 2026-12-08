"""Publication figures for the simulation part of the ORM estimand paper.

Reads existing result tables only (no fitting). One function per figure; main() makes all.
Every plotted number comes from a named file and column (see README_sim.md).

Run:  PYTHONUTF8=1 python code/fig_sim.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
FULL = P / "outputs" / "sim_full" / "tables"
S4 = P / "outputs" / "round_b" / "s4_full" / "tables"
OUT = P / "outputs" / "figures"

# ---- style -----------------------------------------------------------------
GRAY, BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#333333", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
REF = "#8c8c8c"        # thin dashed reference lines
GRID = "#dddddd"

# estimator -> (label, colour, marker); fixed across figures
EST = {
    "pooled": ("pooled (E1)", GRAY, "o"),
    "random_slope": ("random slope", BLUE, "o"),
    "random_slope_logn": ("volume-adjusted random slope", ORANGE, "s"),
    "capped": ("capped weights", AQUA, "^"),
    "mixture": ("mixture", YELLOW, "D"),
    "two_stage": ("two-stage", MAGENTA, "v"),
}
STAT_LABEL = {"prior_edge": "prior edge", "popularity": "popularity"}

LW, MS, ELW, CAP = 1.2, 5, 0.8, 1.5


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.titlesize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "none",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def style_marks(color, marker, filled=True):
    return dict(color=color, marker=marker, ms=MS, lw=LW, mec=GRAY if color != GRAY else GRAY,
                mew=0.4, mfc=color if filled else "white")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def zero_line(ax, y=0.0):
    ax.axhline(y, color=REF, lw=0.7, ls="--", zorder=1)


# ---- figure 1: E1 minus E2 by S2 cell ---------------------------------------
def fig_sim_gap():
    """truth_by_cell.csv: E1_minus_E2_mean (point), E1_minus_E2_sd (bar, SD over 100 replications)."""
    t = pd.read_csv(FULL / "truth_by_cell.csv")
    t = t[t.cell.str.startswith("S2")].copy()
    t["sd"] = t.cell.str.extract(r"sd=([\d.]+)").astype(float)
    t["r2"] = t.cell.str.extract(r"r2=([\d.]+)").astype(float)
    series = [(0.5, "slope SD 0.5", BLUE, "o"), (1.0, "slope SD 1.0", ORANGE, "s")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, stat in zip(axes, ["prior_edge", "popularity"]):
        for sd, lab, col, mk in series:
            d = t[(t.stat == stat) & (t.sd == sd)].sort_values("r2")
            ax.errorbar(d.r2, d.E1_minus_E2_mean, yerr=d.E1_minus_E2_sd, label=lab, capsize=CAP,
                        elinewidth=ELW, capthick=ELW, ecolor=col, color=col, marker=mk, ms=MS, lw=LW,
                        mec=GRAY, mew=0.4)
        zero_line(ax)
        ax.set_xticks([0, 0.5, 0.9])
        ax.set_xlim(-0.12, 1.2)
        ax.set_xlabel("share of slope variance tied to activity")
        ax.set_title(STAT_LABEL[stat], loc="left")
        # direct labels at right-hand end
        for sd, lab, col, mk in series:
            if stat != "popularity":      # the two prior-edge points at 0.9 nearly coincide; legend only there
                continue
            d = t[(t.stat == stat) & (t.sd == sd) & (t.r2 == 0.9)].iloc[0]
            ax.annotate(lab.replace("slope SD", "SD"), (0.9, d.E1_minus_E2_mean), xytext=(7, 0),
                        textcoords="offset points", va="center", ha="left", color=GRAY, fontsize=8)
    axes[0].set_ylabel("pooled (E1) minus actor average (E2)")
    # at most a few annotated values (those the caption discusses), prior edge panel
    pe = t[t.stat == "prior_edge"].set_index(["sd", "r2"]).E1_minus_E2_mean
    axes[0].annotate(f"{pe[(1.0, 0.0)]:+.2f}", (0.0, pe[(1.0, 0.0)]), xytext=(6, -10), textcoords="offset points",
                     fontsize=8, color=GRAY)
    axes[0].annotate(f"{pe[(1.0, 0.9)]:+.2f}", (0.9, pe[(1.0, 0.9)]), xytext=(0, 10), textcoords="offset points",
                     fontsize=8, color=GRAY, ha="center")
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h, l, frameon=False, loc="upper left", handlelength=1.5)
    fig.tight_layout()
    save(fig, "fig_sim_gap")


# ---- figure 2: bias against E2 of the E2 estimators, small multiples ---------
def fig_sim_e2_estimators():
    """recovery_target.csv: bias, mcse_bias for estimator in random_slope, random_slope_logn, capped (key E2)
    and mixture_K{K} (key class_weighted_mean), with K the BIC-chosen K (mixture_bic_choice.csv).
    Cells: the six S2 cells. Error bars: +/- 2 mcse_bias."""
    r = pd.read_csv(FULL / "recovery_target.csv")
    bic = pd.read_csv(FULL / "mixture_bic_choice.csv").set_index("cell")
    cells = ["S2 sd=0.5 r2=0.0", "S2 sd=0.5 r2=0.5", "S2 sd=0.5 r2=0.9",
             "S2 sd=1.0 r2=0.0", "S2 sd=1.0 r2=0.5", "S2 sd=1.0 r2=0.9"]
    xpos = [0, 1, 2, 3.6, 4.6, 5.6]
    kcho = {c: int(bic.loc[c, ["bic_picks_K1", "bic_picks_K2", "bic_picks_K4"]].astype(float).values.argmax())
            for c in cells}
    kmap = {0: 1, 1: 2, 2: 4}
    kcho = {c: kmap[v] for c, v in kcho.items()}
    assert len(set(kcho.values())) == 1, kcho   # BIC picks the same K in all six S2 cells
    K = list(kcho.values())[0]
    panels = [("random_slope", "random slope", "random_slope"),
              ("random_slope_logn", "volume-adjusted\nrandom slope", "random_slope_logn"),
              ("capped", "capped weights", "capped"),
              ("mixture", f"mixture\n(class-weighted mean, K = {K})", f"mixture_K{K}")]
    stats = ["prior_edge", "popularity"]
    ylims = {"prior_edge": (-0.56, 0.28), "popularity": (-0.22, 0.36)}
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.2), sharex=True)
    for i, stat in enumerate(stats):
        for j, (ekey, title, est_name) in enumerate(panels):
            ax = axes[i, j]
            d = r[(r.estimator == est_name) & (r.stat == stat) & r.cell.isin(cells)].set_index("cell").loc[cells]
            assert (d.estimand == "E2").all()
            _, col, mk = EST[ekey]
            ax.errorbar(xpos[:3], d.bias.values[:3], yerr=2 * d.mcse_bias.values[:3], color=col, marker=mk, ms=MS,
                        lw=LW, elinewidth=ELW, capsize=CAP, capthick=ELW, ecolor=col, mec=GRAY, mew=0.4)
            ax.errorbar(xpos[3:], d.bias.values[3:], yerr=2 * d.mcse_bias.values[3:], color=col, marker=mk, ms=MS,
                        lw=LW, elinewidth=ELW, capsize=CAP, capthick=ELW, ecolor=col, mec=GRAY, mew=0.4)
            zero_line(ax)
            ax.set_ylim(*ylims[stat])
            ax.set_xlim(-0.6, 6.2)
            ax.set_xticks(xpos)
            ax.set_xticklabels(["0", ".5", ".9", "0", ".5", ".9"], fontsize=8)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(f"{STAT_LABEL[stat]}\nbias against E2")
            if i == 1:
                ax.text(1, -0.15, "slope SD 0.5", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
                ax.text(4.6, -0.15, "slope SD 1.0", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)

    # legend (marker + colour per estimator)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=EST[k][1], marker=EST[k][2], ms=MS, lw=LW, mec=GRAY, mew=0.4, label=EST[k][0])
          for k in ["random_slope", "random_slope_logn", "capped", "mixture"]]
    fig.tight_layout(rect=(0, 0.11, 1, 1), h_pad=1.0, w_pad=0.6)
    fig.text(0.5, 0.105, "share of slope variance tied to activity", ha="center", va="top", fontsize=8)
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.2)
    save(fig, "fig_sim_e2_estimators")


# ---- figure 3: the two-class cells -----------------------------------------
def fig_sim_s3():
    """Estimates (est_mean) from recovery_target.csv: pooled (E1), subgroup E3_label0 / E3_label1;
    mixture class slopes at K = 2 from mixture_class_recovery_S3_K2.csv (E4_class0/1);
    actor average (E2) = E2_mean in truth_by_cell.csv (no estimator recovers it)."""
    r = pd.read_csv(FULL / "recovery_target.csv")
    m = pd.read_csv(FULL / "mixture_class_recovery_S3_K2.csv")
    t = pd.read_csv(FULL / "truth_by_cell.csv")
    cells = ["S3 rho=0.0", "S3 rho=0.5", "S3 rho=0.9"]
    rho = [0.0, 0.5, 0.9]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=False)
    for ax, stat in zip(axes, ["prior_edge", "popularity"]):
        def get(est, key, df=r, col="est_mean", keycol="key"):
            d = df[(df.estimator == est) & (df[keycol] == key) & (df.stat == stat)].set_index("cell").loc[cells]
            return d[col].values
        e1 = get("pooled", "E1")
        e3a, e3b = get("subgroup", "E3_label0"), get("subgroup", "E3_label1")
        mm = m[(m.stat == stat) & (m.K == 2)]
        e4a = mm[mm.estimand == "E4_class0"].set_index("cell").loc[cells].est_mean.values
        e4b = mm[mm.estimand == "E4_class1"].set_index("cell").loc[cells].est_mean.values
        e2 = t[(t.stat == stat) & t.cell.isin(cells)].set_index("cell").loc[cells].E2_mean.values
        ax.plot(rho, e4a, **style_marks(YELLOW, "D"))
        ax.plot(rho, e4b, **style_marks(YELLOW, "D", filled=False))
        ax.plot(rho, e3a, **style_marks(ORANGE, "s"))
        ax.plot(rho, e3b, **style_marks(ORANGE, "s", filled=False))
        ax.plot(rho, e1, **style_marks(GRAY, "o"))
        ax.plot(rho, e2, color=REF, lw=1.2, ls="--")
        zero_line(ax)
        ax.set_xticks(rho)
        ax.set_xlim(-0.2, 1.55)
        ax.set_xlabel("alignment of label with class (ρ)")
        ax.set_title(STAT_LABEL[stat], loc="left")
        # direct labels at right
        off = {"prior_edge": {}, "popularity": {}}
        labs = [(e4a[-1], "latent class 1 (E4)", GRAY), (e4b[-1], "latent class 2 (E4)", GRAY),
                (e3a[-1], "labeled group 1 (E3)", GRAY), (e3b[-1], "labeled group 2 (E3)", GRAY),
                (e1[-1], "pooled (E1)", GRAY), (e2[-1], "actor average (E2)", GRAY)]
        # push apart labels that would collide
        ys = np.array([v for v, _, _ in labs])
        order = np.argsort(ys)
        yl = ys.copy()
        span = ax.get_ylim()
        mingap = 0.085 * (max(ys.max(), 1.0 if stat == "prior_edge" else 0.5) - min(ys.min(), -1.0 if stat == "prior_edge" else -0.5)) / 2
        mingap = 0.12 if stat == "prior_edge" else 0.075
        for a_, b_ in zip(order[:-1], order[1:]):
            if yl[b_] - yl[a_] < mingap:
                yl[b_] = yl[a_] + mingap
        for (v, s, c), y_ in zip(labs, yl):
            ax.annotate(s, (0.9, v), xytext=(1.0, y_), textcoords=("data", "data"), va="center", ha="left",
                        fontsize=8, color=c, bbox=dict(fc="white", ec="none", pad=0.6),
                        arrowprops=dict(arrowstyle="-", color=REF, lw=0.5, shrinkA=0, shrinkB=3) if abs(y_ - v) > 0.01 else None)
        if stat == "prior_edge":
            ax.annotate(f"{e1[0]:.2f}", (0.0, e1[0]), xytext=(-4, -4), textcoords="offset points", fontsize=8,
                        color=GRAY, ha="right", va="top")
    axes[0].set_ylabel("slope estimate or truth")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=GRAY, marker="o", ms=MS, lw=LW, mec=GRAY, mew=0.4, label="pooled (E1)"),
          Line2D([], [], color=REF, lw=1.2, ls="--", label="actor average (E2)"),
          Line2D([], [], color=ORANGE, marker="s", ms=MS, lw=LW, mec=GRAY, mew=0.4, label="labeled group (E3)"),
          Line2D([], [], color=YELLOW, marker="D", ms=MS, lw=LW, mec=GRAY, mew=0.4, label="latent class (E4)")]
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07),
               handlelength=1.8, columnspacing=1.4)
    fig.tight_layout()
    save(fig, "fig_sim_s3")


# ---- figure 4: S4 class slopes on cumulative activity -----------------------
def fig_s4_classes():
    """class_slopes_by_rank.csv, K = 3: total_q50 (point) and total_q05..total_q95 (bar) over 100 replications,
    by world and rank (rank 0 = least active class). Families: naive (naive mixture) and int_fr
    (intensity with frailty). Truth for the cumulative-activity slope is 0 in all four worlds."""
    c = pd.read_csv(S4 / "class_slopes_by_rank.csv")
    c = c[c.K == 3]
    worlds = ["W0", "W1", "W2", "W3"]
    wlab = {"W0": "equal\nrates", "W1": "three rate\nclasses", "W2": "real\nskew", "W3": "skew +\nresponse"}
    fam = [("naive", "naive mixture", ORANGE, "s"), ("int_fr", "intensity with frailty", BLUE, "o")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    ranks = ["1", "2", "3"]
    pos, ticks, rlabs = {}, [], []
    for wi, w in enumerate(worlds):
        for rk in range(3):
            x = wi * 4 + rk
            pos[(w, rk)] = x
            ticks.append(x)
            rlabs.append(ranks[rk])
    for ax, (fkey, flab, col, mk) in zip(axes, fam):
        d = c[c.family == fkey].set_index(["world", "rank"])
        for w in worlds:
            for rk in range(3):
                row = d.loc[(w, rk)]
                x = pos[(w, rk)]
                ax.errorbar(x, row.total_q50, yerr=[[row.total_q50 - row.total_q05], [row.total_q95 - row.total_q50]],
                            color=col, marker=mk, ms=MS, lw=0, elinewidth=ELW, capsize=CAP, capthick=ELW,
                            ecolor=col, mec=GRAY, mew=0.4)
        zero_line(ax)
        ax.set_xticks(ticks)
        ax.set_xticklabels(rlabs, fontsize=8)
        ax.set_xlim(-1, 15)
        ax.set_title(flab, loc="left")
        for wi, w in enumerate(worlds):
            ax.text(wi * 4 + 1, -0.13, wlab[w], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    for ax in axes:
        ax.set_ylabel("class slope on cumulative\nactivity (truth = 0)")
    for ax in axes:
        ax.set_xlabel("class (1 = lowest rate, 3 = highest rate)", labelpad=30)
    # the two values the caption discusses: naive mixture, equal rates, lowest and highest class
    dn = c[(c.family == "naive") & (c.world == "W0")].set_index("rank")
    for rk, dy in [(0, -1.4), (2, 1.4)]:
        axes[0].annotate(f"{dn.loc[rk, 'total_q50']:+.1f}", (pos[("W0", rk)], dn.loc[rk, "total_q50"]),
                         xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=GRAY)
    axes[0].set_ylim(-11, 11)
    axes[1].set_ylim(-0.12, 0.12)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=col, marker=mk, ms=MS, lw=0, mec=GRAY, mew=0.4, label=fl) for _, fl, col, mk in fam]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_s4_classes")


def main():
    setup()
    fig_sim_gap()
    fig_sim_e2_estimators()
    fig_sim_s3()
    fig_s4_classes()


if __name__ == "__main__":
    main()
