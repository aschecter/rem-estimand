"""Final main-text figures 1 to 6 for the ORM estimand paper.

Reads existing result files only; fits nothing.  One function per figure; main() makes all.
Style, palette and plotting logic follow code/fig_sim.py and code/fig_github.py (which are left untouched).
Sources and choices: outputs/figures/paper/README_paper.md.

Run:  PYTHONUTF8=1 python code/fig_paper.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
SIM = P / "outputs" / "sim_full" / "tables"
S4 = P / "outputs" / "round_b" / "s4_full" / "tables"
TAB = P / "outputs" / "round_b" / "full" / "tables"
MAIN = P / "outputs" / "round_b" / "full" / "gh" / "main"
G4 = P / "outputs" / "round_b" / "full" / "g4"
WT = P / "outputs" / "round_b" / "full" / "within_tier" / "within_tier.csv"
OLD = P / "outputs" / "tables_paper"
OUT = P / "outputs" / "figures" / "paper"

# ---- style (same palette as fig_sim.py / fig_github.py) ----------------------------------
GRAY, BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#333333", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
REF, GRID = "#8c8c8c", "#e0e0e0"
LW, MS, ELW, CAP = 1.2, 5, 0.8, 1.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.2, "lines.markersize": 5,
    "axes.grid": False, "axes.axisbelow": True, "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
UNITS = [("pytorch/pytorch", "pytorch"), ("home-assistant/core", "home-assistant"),
         ("rust-lang/rust", "rust"), ("scikit-learn/scikit-learn", "scikit-learn"),
         ("all", "all four projects")]
STAT_LABEL = {"prior_edge": "prior edge", "popularity": "popularity"}


def save(fig, name, tight=False):
    OUT.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight") if tight else {}
    fig.savefig(OUT / f"{name}.png", dpi=300, **kw)
    fig.savefig(OUT / f"{name}.pdf", **kw)
    plt.close(fig)
    print("saved", name)


def gy(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)


def gx(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.5)


def zero(ax, y=0.0):
    ax.axhline(y, color=REF, lw=0.7, ls="--", zorder=1)


def letter(ax, s, dx=0.0, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold")


def sg(v, nd=2):
    """Signed number with a true minus sign, for labels."""
    return f"{v:+.{nd}f}".replace("-", "\u2212")


def marks(color, marker, filled=True):
    return dict(color=color, marker=marker, ms=MS, lw=LW, mec=GRAY, mew=0.4, mfc=color if filled else "white")


# ---- figure 1: pooled minus actor average; two-class cells ---------------------------------
def figure_1():
    t = pd.read_csv(SIM / "truth_by_cell.csv")
    r = pd.read_csv(SIM / "recovery_target.csv")
    m = pd.read_csv(SIM / "mixture_class_recovery_S3_K2.csv")
    s2 = t[t.cell.str.startswith("S2")].copy()
    s2["sd"] = s2.cell.str.extract(r"sd=([\d.]+)").astype(float)
    s2["r2"] = s2.cell.str.extract(r"r2=([\d.]+)").astype(float)
    series = [(0.5, "slope SD 0.5", BLUE, "o"), (1.0, "slope SD 1.0", ORANGE, "s")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.9))
    # (a), (b): the continuous-slope cells
    for ax, stat, lab in zip(axes[0], ["prior_edge", "popularity"], ["(a) prior edge", "(b) popularity"]):
        for sd, sl, col, mk in series:
            d = s2[(s2.stat == stat) & (s2.sd == sd)].sort_values("r2")
            ax.errorbar(d.r2, d.E1_minus_E2_mean, yerr=d.E1_minus_E2_sd, label=sl, capsize=CAP, elinewidth=ELW,
                        capthick=ELW, ecolor=col, color=col, marker=mk, ms=MS, lw=LW, mec=GRAY, mew=0.4)
        zero(ax)
        gy(ax)
        ax.set_xticks([0, 0.5, 0.9])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.62, 1.2)
        ax.set_xlabel("share of slope variance positively tied to activity")
        letter(ax, lab)
    axes[0, 0].set_ylabel("pooled estimate minus actor average")
    axes[0, 1].tick_params(labelleft=False)
    pe = s2[s2.stat == "prior_edge"].set_index(["sd", "r2"]).E1_minus_E2_mean
    po = s2[s2.stat == "popularity"].set_index(["sd", "r2"]).E1_minus_E2_mean
    # brief register: -0.205 and -0.435; the source gives -0.204 and -0.435 (the source wins)
    assert round(pe[(0.5, 0.0)], 3) == -0.204 and round(pe[(1.0, 0.0)], 3) == -0.435
    a = axes[0, 0]
    a.annotate(sg(pe[(0.5, 0.0)]), (0.0, pe[(0.5, 0.0)]), xytext=(-7, 0), textcoords="offset points", fontsize=8,
               color=BLUE, ha="right", va="center")
    a.annotate(sg(pe[(1.0, 0.0)]), (0.0, pe[(1.0, 0.0)]), xytext=(-7, 0), textcoords="offset points", fontsize=8,
               color=ORANGE, ha="right", va="center")
    # the two points at 0.9 nearly coincide: one two-line callout to the right, one line per series
    y9 = (pe[(0.5, 0.9)] + pe[(1.0, 0.9)]) / 2
    a.annotate(f"SD 0.5: {sg(pe[(0.5, 0.9)])}", (0.9, y9), xytext=(9, 6), textcoords="offset points", fontsize=8,
               color=BLUE, va="center")
    a.annotate(f"SD 1.0: {sg(pe[(1.0, 0.9)])}", (0.9, y9), xytext=(9, -6), textcoords="offset points", fontsize=8,
               color=ORANGE, va="center")
    b = axes[0, 1]
    for sd, sl, col, _ in series:
        b.annotate(sl.replace("slope ", ""), (0.9, po[(sd, 0.9)]), xytext=(9, 0), textcoords="offset points", fontsize=8,
                   color=col, va="center")
    a.legend(frameon=False, loc="upper left", handlelength=1.5)

    # (c): the two-class cells
    cells, rho = ["S3 rho=0.0", "S3 rho=0.5", "S3 rho=0.9"], [0.0, 0.5, 0.9]
    notes = {"prior_edge": (0.20, 0.60), "popularity": (-0.10, 0.30)}
    for ax, stat, lab in zip(axes[1], ["prior_edge", "popularity"],
                             ["(c) two-class cells, prior edge", "two-class cells, popularity"]):
        def get(est, key):
            d = r[(r.estimator == est) & (r.key == key) & (r.stat == stat)].set_index("cell").loc[cells]
            return d.est_mean.values
        e1 = get("pooled", "E1")
        e3a, e3b = get("subgroup", "E3_label0"), get("subgroup", "E3_label1")
        mm = m[(m.stat == stat) & (m.K == 2)]
        e4a = mm[mm.estimand == "E4_class0"].set_index("cell").loc[cells].est_mean.values
        e4b = mm[mm.estimand == "E4_class1"].set_index("cell").loc[cells].est_mean.values
        e2 = t[(t.stat == stat) & t.cell.isin(cells)].set_index("cell").loc[cells].E2_mean.values
        assert abs(e1 - notes[stat][0]).max() < 0.02 and abs(e2 - notes[stat][1]).max() < 0.005, (stat, e1, e2)
        ax.plot(rho, e4a, **marks(YELLOW, "D"))
        ax.plot(rho, e4b, **marks(YELLOW, "D", filled=False))
        ax.plot(rho, e3a, **marks(ORANGE, "s"))
        ax.plot(rho, e3b, **marks(ORANGE, "s", filled=False))
        ax.plot(rho, e2, color=AQUA, lw=1.4, ls=(0, (4, 2)))
        ax.plot(rho, e1, **marks(GRAY, "o"))
        zero(ax)
        gy(ax)
        ax.set_xticks(rho)
        ax.set_xlim(-0.12, 1.3)
        ax.set_xlabel("alignment of the label with the class (ρ)")
        letter(ax, lab)
        up = stat == "prior_edge"
        ax.annotate(f"pooled {sg(e1[-1])}", (0.9, e1[-1]), xytext=(9, -5 if up else -6), textcoords="offset points",
                    fontsize=8, color=GRAY, va="center")
        ax.annotate(f"actor\naverage {sg(e2[-1])}", (0.9, e2[-1]), xytext=(9, 9), textcoords="offset points",
                    fontsize=8, color="#008a6f", va="center", linespacing=0.95)
    axes[1, 0].set_ylabel("slope")
    hs = [Line2D([], [], **marks(GRAY, "o"), label="pooled estimate"),
          Line2D([], [], color=AQUA, lw=1.4, ls=(0, (4, 2)), label="actor average (truth)"),
          Line2D([], [], **marks(ORANGE, "s"), label="labeled-group estimates"),
          Line2D([], [], **marks(YELLOW, "D"), label="latent-class estimates (mixture, K = 2)"),
          Line2D([], [], color=GRAY, marker="o", mfc="white", mec=GRAY, mew=0.6, ms=MS, lw=0, label="open marker: second group or class")]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.8,
               columnspacing=1.4)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.955, bottom=0.165, hspace=0.42, wspace=0.12)
    save(fig, "figure_1")


# ---- figure 2: bias of the actor-average estimators -----------------------------------------
def figure_2():
    r = pd.read_csv(SIM / "recovery_target.csv")
    bic = pd.read_csv(SIM / "mixture_bic_choice.csv").set_index("cell")
    old = pd.read_csv(OLD / "tab_sim_recovery.csv")
    cells = ["S2 sd=0.5 r2=0.0", "S2 sd=0.5 r2=0.5", "S2 sd=0.5 r2=0.9",
             "S2 sd=1.0 r2=0.0", "S2 sd=1.0 r2=0.5", "S2 sd=1.0 r2=0.9",
             "S3 rho=0.0", "S3 rho=0.5", "S3 rho=0.9"]
    xpos = [0, 1, 2, 3.7, 4.7, 5.7, 7.4, 8.4, 9.4]
    kc = {}
    for c in cells:
        ks = {1: bic.loc[c, "bic_picks_K1"], 2: bic.loc[c, "bic_picks_K2"], 4: bic.loc[c, "bic_picks_K4"]}
        kc[c] = max(ks, key=ks.get)
        assert ks[kc[c]] == 100
    assert all(kc[c] == 4 for c in cells[:6]) and all(kc[c] == 2 for c in cells[6:])
    panels = [("random_slope", "random slope", BLUE, "o", "random slope"),
              ("random_slope_logn", "volume-adjusted\nrandom slope", ORANGE, "s", "volume-adjusted random slope"),
              ("capped", "capped weights", AQUA, "^", "capped weights"),
              ("mixture", "mixture, class-\nweighted mean", YELLOW, "D", "mixture, class-weighted mean")]
    data = {}
    for ek, _, _, _, oldname in panels:
        for stat in ("prior_edge", "popularity"):
            rows = []
            for c in cells:
                est = f"mixture_K{kc[c]}" if ek == "mixture" else ek
                key = "class_weighted_mean" if ek == "mixture" else "E2"
                d = r[(r.cell == c) & (r.estimator == est) & (r.key == key) & (r.stat == stat)]
                assert len(d) == 1 and d.estimand.iloc[0] == "E2"
                o = old[(old.cell == c) & (old.estimator == oldname)][f"{STAT_LABEL[stat]}: bias"]
                assert len(o) == 1 and abs(o.iloc[0] - d.bias.iloc[0]) < 1e-9          # same as the earlier recovery table
                rows.append((d.bias.iloc[0], d.mcse_bias.iloc[0]))
            data[(ek, stat)] = np.array(rows)
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.6), sharex=True)
    for i, stat in enumerate(("prior_edge", "popularity")):
        allv = np.concatenate([data[(p[0], stat)][:, 0] for p in panels])
        ylim = (allv.min() - 0.07, allv.max() + 0.09)
        for j, (ek, title, col, mk, _) in enumerate(panels):
            ax = axes[i, j]
            v = data[(ek, stat)]
            for sl in (slice(0, 3), slice(3, 6), slice(6, 9)):
                ax.errorbar(xpos[sl], v[sl, 0], yerr=2 * v[sl, 1], color=col, marker=mk, ms=MS, lw=LW, elinewidth=ELW,
                            capsize=CAP, capthick=ELW, ecolor=col, mec=GRAY, mew=0.4)
            ax.axvspan(6.75, 10.1, color="#f3f3f3", zorder=0, lw=0)
            zero(ax)
            gy(ax)
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.6, 10.1)
            ax.set_xticks(xpos)
            ax.set_xticklabels(["0", ".5", ".9"] * 3, fontsize=7)
            ax.tick_params(axis="x", length=2)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(f"{STAT_LABEL[stat]}\nbias against the actor average")
            if i == 1:
                for xc, s in ((1, "slope\nSD 0.5"), (4.7, "slope\nSD 1.0"), (8.4, "two\nclasses")):
                    ax.text(xc, -0.13, s, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                            linespacing=0.95)
            if ek == "random_slope_logn" and stat == "prior_edge":
                ax.annotate(sg(v[6:, 0].max()), (xpos[7], v[7, 0]), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=GRAY)
            if ek == "random_slope" and stat == "prior_edge":
                ax.annotate(sg(v[6:, 0].max()), (xpos[7], v[7, 0]), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=GRAY)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.91, bottom=0.215, hspace=0.12, wspace=0.07)
    fig.text(0.55, 0.075, "x axis: share of slope variance positively tied to activity (continuous-slope cells, white);\n"
                          "alignment of the label with the class, ρ (two-class cells, shaded)",
             ha="center", va="top", fontsize=8)
    save(fig, "figure_2")


# ---- figure 3: initiation worlds -----------------------------------------------------------
def s4_quantiles():
    """Class slopes at K = 3 by world, estimator and class rank: 5th, 50th, 95th percentile over replications,
    recomputed from fits_ranked.csv leaving out empty classes (size 0).  With empty classes kept, the same
    computation reproduces class_slopes_by_rank.csv (asserted)."""
    f = pd.read_csv(S4 / "fits_ranked.csv")
    f = f[f.K == 3]
    c = pd.read_csv(S4 / "class_slopes_by_rank.csv")
    c = c[c.K == 3].set_index(["world", "family", "rank"])
    out, n_empty = {}, {}
    for (w, fam, rk), g in f.groupby(["world", "family", "rank"]):
        row = c.loc[(w, fam, rk)]
        assert len(g) == row.n and int((g["size"] == 0).sum()) == int(row.n_empty), (w, fam, rk)
        for col, nm in (("alpha_total", "total"), ("alpha_recent", "recent")):
            q = np.percentile(g[col], [5, 50, 95])
            assert np.allclose(q, [row[f"{nm}_q05"], row[f"{nm}_q50"], row[f"{nm}_q95"]], atol=1e-6), (w, fam, rk, nm)
            out[(w, fam, rk, nm)] = np.percentile(g[g["size"] > 0][col], [5, 50, 95])
        n_empty[(w, fam, rk)] = int(row.n_empty)
    return out, n_empty


def figure_3():
    q, n_empty = s4_quantiles()
    worlds = ["W0", "W1", "W2", "W3"]
    wlab = {"W0": "equal\nrates", "W1": "three\nrate\nclasses", "W2": "real\nactivity\nskew", "W3": "skew plus\nresponse\nto recent"}
    fams = [("naive", "naive mixture", ORANGE, "s"), ("int_nf", "intensity mixture\nwithout frailty", AQUA, "^"),
            ("int_fr", "intensity mixture\nwith frailty", BLUE, "o")]
    slopes = [("total", "class slope on\ncumulative activity", {w: 0.0 for w in worlds}),
              ("recent", "class slope on\nrecent activity", {"W0": 0.0, "W1": 0.0, "W2": 0.0, "W3": 0.5})]
    k1 = pd.read_csv(S4 / "k1_bias.csv")        # truths as stored
    for nm, _, tr in slopes:
        for w in worlds:
            assert (k1[(k1.world == w) & (k1.stat == nm)].truth == tr[w]).all()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.2))
    ylims = {("total", "naive"): (-11.5, 11.5), ("total", "int_nf"): (-0.135, 0.135), ("total", "int_fr"): (-0.135, 0.135),
             ("recent", "naive"): (-1.05, 1.3), ("recent", "int_nf"): (-1.05, 1.3), ("recent", "int_fr"): (-1.05, 1.3)}
    for i, (nm, ylab, truth) in enumerate(slopes):
        for j, (fk, flab, col, mk) in enumerate(fams):
            ax = axes[i, j]
            for wi, w in enumerate(worlds):
                ax.plot([wi * 4 - 0.6, wi * 4 + 2.6], [truth[w]] * 2, color=GRAY, lw=1.0, ls=(0, (3, 2)), zorder=1)
                for rk in range(3):
                    lo, mid, hi = q[(w, fk, rk, nm)]
                    ax.errorbar(wi * 4 + rk, mid, yerr=[[mid - lo], [hi - mid]], color=col, marker=mk, ms=MS, lw=0,
                                elinewidth=ELW, capsize=CAP, capthick=ELW, ecolor=col, mec=GRAY, mew=0.4, zorder=3)
            gy(ax)
            ax.set_ylim(*ylims[(nm, fk)])
            ax.set_xlim(-1.2, 15.2)
            ax.set_xticks([wi * 4 + rk for wi in range(4) for rk in range(3)])
            ax.set_xticklabels(["1", "2", "3"] * 4, fontsize=7)
            ax.tick_params(axis="x", length=2)
            if i == 0:
                ax.set_title(flab, fontsize=8)
                ax.tick_params(labelbottom=False)
            else:
                for wi, w in enumerate(worlds):
                    ax.text(wi * 4 + 1, -0.105, wlab[w], transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=7.5, linespacing=0.95)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 1 and j > 0:
                ax.tick_params(labelleft=False)
    # the y scale of the naive cumulative panel differs from its neighbours: say so in the panel
    a = axes[0, 0]
    a.text(0.975, 0.965, "y axis here: −11 to 11\nother two panels: −0.13 to 0.13", transform=a.transAxes, ha="right",
           va="top", fontsize=7.5, color=GRAY, bbox=dict(fc="#fff3d6", ec=YELLOW, lw=0.6, pad=2.5), linespacing=1.1)
    for sp in ("left",):
        a.spines[sp].set_color(ORANGE)
    a.tick_params(axis="y", colors=ORANGE)
    lo0, hi0 = q[("W0", "naive", 0, "total")][1], q[("W0", "naive", 2, "total")][1]
    a.annotate(sg(lo0, 1), (0, lo0), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=GRAY)
    a.annotate(sg(hi0, 1), (2, hi0), xytext=(7, -9), textcoords="offset points", va="center", fontsize=8, color=GRAY)
    v = q[("W3", "int_nf", 2, "recent")][1]
    axes[1, 1].annotate(f"{v:.2f}", (14, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=GRAY)
    v = q[("W2", "int_nf", 2, "recent")][1]
    axes[1, 1].annotate(f"{v:.2f}", (10, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=GRAY)
    v = q[("W3", "int_fr", 1, "recent")][1]
    axes[1, 2].annotate(f"{v:.2f}", (13, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=GRAY)
    hs = [Line2D([], [], color=c_, marker=m_, ms=MS, lw=0, mec=GRAY, mew=0.4, label=l_.replace("\n", " ")) for _, l_, c_, m_ in fams]
    hs.append(Line2D([], [], color=GRAY, lw=1.0, ls=(0, (3, 2)), label="true slope"))
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               columnspacing=1.2)
    fig.subplots_adjust(left=0.10, right=0.995, top=0.925, bottom=0.215, hspace=0.10, wspace=0.27)
    fig.text(0.55, 0.095, "class within each world (1 = lowest rate, 3 = highest rate); point = median, bar = 5th to 95th percentile "
                          "over replications", ha="center", va="top", fontsize=8)
    for ax in axes[1, 1:]:
        ax.set_position(ax.get_position())
    save(fig, "figure_3")
    return n_empty


# ---- figure 4: Lorenz curve of weights; forest of prior edge -------------------------------
def _lorenz(unit_file):
    j = json.loads((MAIN / unit_file).read_text(encoding="utf-8"))
    pe = j["fits"]["diag"]["prior_edge"]
    x = np.linspace(0, 1, 21)
    y = np.array(pe["lorenz"], float)
    assert len(y) == 21 and abs(y[-1] - 1) < 1e-9
    # stored ventiles: cumulative weight of the lowest-weight share x of actors, interpolated; the stored value at
    # x = 0 is the smallest single weight (np.interp clamps), so set it to 0.  Add the three exact points the file
    # stores: the weight of the top k = max(1, round(q D)) actors for q = 1%, 5%, 10% (gh_fits.p_diag).
    assert abs(y[0] - pe["min_actor_weight"]) < 1e-4
    y[0] = 0.0
    D = j["n_actors"]
    pts = {float(a_): float(b_) for a_, b_ in zip(x, y)}
    for q_ in (0.01, 0.05, 0.10):
        k = max(1, int(round(q_ * D)))
        pts[1 - k / D] = 1 - pe[f"top{int(q_ * 100)}pct_share"]
    x = np.array(sorted(pts))
    y = np.array([pts[v] for v in x])
    assert (np.diff(y[x > 0.5]) > 0).all()            # increasing over the upper half (the exact points fit the ventiles)
    n = np.sort(np.array(j["fits"]["mixture"]["actor_n"], float))
    assert len(n) == j["n_actors"] and n.sum() == j["n_events"]
    xe = np.concatenate([[0], np.arange(1, len(n) + 1) / len(n)])
    ye = np.concatenate([[0], np.cumsum(n) / n.sum()])
    return x, y, xe, ye, pe, n


def figure_4():
    d = pd.read_csv(TAB / "divergence_long.csv")
    dg = pd.read_csv(TAB / "diag_effective_sample.csv")
    oldd = pd.read_csv(OLD / "tab_gh_data.csv").set_index("unit")
    fig = plt.figure(figsize=(7.0, 6.3))
    ax = fig.add_axes([0.075, 0.545, 0.36, 0.36 * 7.0 / 6.3])
    # (a) Lorenz
    files = {"pytorch/pytorch": "pytorch__pytorch__primary.json", "home-assistant/core": "home-assistant__core__primary.json",
             "rust-lang/rust": "rust-lang__rust__primary.json", "scikit-learn/scikit-learn": "scikit-learn__scikit-learn__primary.json",
             "all": "all__primary.json"}
    ax.plot([0, 1], [0, 1], color=REF, lw=0.7, ls="--", zorder=1)
    for u, lab in UNITS[:4]:
        x, y, _, _, pe, _ = _lorenz(files[u])
        row = dg[(dg.unit == u) & (dg.stat == "prior_edge")].iloc[0]
        assert abs(row.top5pct - pe["top5pct_share"]) < 1e-9
        ax.plot(x, y, color="#9cc3f2", lw=0.8, zorder=2)
    x, y, xe, ye, pe, n = _lorenz(files["all"])
    row = dg[(dg.unit == "all") & (dg.stat == "prior_edge")].iloc[0]
    assert abs(row.top5pct - pe["top5pct_share"]) < 1e-9 and int(row.actors_for_50pct) == pe["actors_for_50pct"] == 12
    ax.plot(xe, ye, color=GRAY, lw=1.1, ls=(0, (4, 2)), zorder=3)
    ax.plot(x, y, color=BLUE, lw=1.8, zorder=4)
    top5_w = pe["top5pct_share"]
    k5 = max(1, int(round(0.05 * len(n))))            # same rule as the stored weight share
    top5_e = n[-k5:].sum() / n.sum()
    x5 = 1 - k5 / len(n)
    assert abs(top5_e - float(oldd.loc["all four projects", "share of events held by top 5% of actors"])) < 0.006
    assert round(top5_w, 2) == 0.70
    ax.axvline(x5, color=REF, lw=0.6, ls=":", zorder=1)
    ax.plot(x5, 1 - top5_w, "o", color=BLUE, ms=4, zorder=5)
    ax.plot(x5, 1 - top5_e, "o", color=GRAY, ms=4, zorder=5)
    ax.annotate(f"top 5% of actors hold\n{100 * top5_w:.0f}% of the weight", (x5, 1 - top5_w), xytext=(-58, -6),
                textcoords="offset points", fontsize=8, color=BLUE, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5, shrinkA=1, shrinkB=3))
    ax.annotate(f"and {100 * top5_e:.0f}% of events", (x5, 1 - top5_e), xytext=(-58, 16), textcoords="offset points",
                fontsize=8, color=GRAY, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.5, shrinkA=1, shrinkB=3))
    ax.text(0.03, 0.70, f"{pe['actors_for_50pct']} of {len(n)} actors carry\nhalf of the weight", transform=ax.transAxes,
            fontsize=8, color=BLUE, va="top")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.03, 1.0)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("share of actors, from lowest to highest")
    ax.set_ylabel("cumulative share")
    gy(ax)
    gx(ax)
    letter(ax, "(a) who carries the pooled estimate")
    hs = [Line2D([], [], color=BLUE, lw=1.8, label="weight on prior edge, all four projects"),
          Line2D([], [], color="#9cc3f2", lw=0.8, label="weight on prior edge, each project"),
          Line2D([], [], color=GRAY, lw=1.1, ls=(0, (4, 2)), label="events, all four projects"),
          Line2D([], [], color=REF, lw=0.7, ls="--", label="equal shares")]
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.045, 0.435), handlelength=2.0)

    # (b) forest
    EST = {"pooled": ("E1 pooled", "pooled", GRAY, "o"), "capped": ("capped", "capped weights", AQUA, "^"),
           "two": ("two-stage E2_n100", "two-stage (100+ events)", MAGENTA, "v"),
           "rs": ("random slope", "random slope", BLUE, "o"),
           "vol": ("random slope logn", "volume-adjusted random slope", ORANGE, "s")}
    order = ["pooled", "capped", "two", "rs", "vol"]
    bx = fig.add_axes([0.665, 0.075, 0.325, 0.89])

    def row_(unit, est):
        r_ = d[(d.unit == unit) & (d.estimator == est) & (d.stat == "prior_edge")]
        assert len(r_) == 1
        return r_.iloc[0]
    yy, ticks, labels = 0.0, [], []
    for unit, lab in UNITS:
        top = yy
        for k in order:
            est, _, col, mk = EST[k]
            r_ = row_(unit, est)
            big = k == "pooled"
            bx.plot([r_.ci_lo, r_.ci_hi], [yy, yy], color=col, lw=1.6 if big else 0.8, solid_capstyle="butt", zorder=2)
            for xx in (r_.ci_lo, r_.ci_hi):
                bx.plot([xx, xx], [yy - 0.15, yy + 0.15], color=col, lw=0.8, zorder=2)
            bx.plot(r_.estimate, yy, mk, color=col, ms=6.5 if big else 5, zorder=3, mec="white" if not big else col, mew=0.4)
            if big:
                px, py = r_.estimate, yy
            yy += 1
        n_ = int(row_(unit, "E1 pooled").n_actors)
        n2 = int(row_(unit, "two-stage E2_n100").n_actors)
        bx.plot([px, px], [py, yy - 1 + 0.4], color=GRAY, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ticks.append((top + yy - 1) / 2)
        labels.append(f"{lab}\n{n_} actors\n({n2} with 100+\nevents)")
        yy += 0.9
    ra, rb = row_("all", "E1 pooled"), row_("all", "random slope")
    rv = row_("all", "random slope logn")
    assert (round(ra.estimate, 2), round(rb.estimate, 2), round(rv.estimate, 2)) == (0.79, 2.30, 2.77)
    ya = ticks[-1] - 2
    bx.annotate(f"{ra.estimate:.2f}", (ra.ci_hi, ya), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=GRAY)
    bx.annotate(f"{rb.estimate:.2f}", (rb.ci_hi, ya + 3), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=BLUE)
    bx.annotate(f"{rv.estimate:.2f}", (rv.ci_hi, ya + 4), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=ORANGE)
    bx.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    bx.set_yticks(ticks)
    bx.set_yticklabels(labels, linespacing=1.0)
    bx.tick_params(axis="y", length=0)
    bx.invert_yaxis()
    bx.set_xlim(-0.7, 4.4)
    bx.set_xlabel("prior edge slope, with 95% interval")
    gx(bx)
    bx.text(-0.52, 1.004, "(b) prior edge by unit and estimator", transform=bx.transAxes, ha="left", va="bottom", fontsize=8.5,
            fontweight="bold")
    hs = [Line2D([0], [0], color=EST[k][2], marker=EST[k][3], lw=1.2, ms=5, label=EST[k][1]) for k in order]
    hs.append(Line2D([0], [0], color=GRAY, lw=0.7, ls=(0, (1, 1.5)), label="pooled estimate, carried down"))
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.045, 0.27), handlelength=2.0,
               title="Panel (b)", title_fontsize=8, alignment="left")
    fig.text(0.057, 0.438, "Panel (a)", fontsize=8, va="bottom")
    save(fig, "figure_4")


# ---- figure 5: labels ----------------------------------------------------------------------
def figure_5():
    d = pd.read_csv(TAB / "divergence_long.csv")
    sp = pd.read_csv(TAB / "sens_pooled.csv")
    sr = pd.read_csv(TAB / "sens_random_slopes.csv")
    g = pd.read_csv(G4 / "g4_summary.csv")
    w = pd.read_csv(WT, dtype={"tier": str})
    oldl = pd.read_csv(OLD / "tab_gh_labels.csv")

    def row_(unit, est):
        r_ = d[(d.unit == unit) & (d.estimator == est) & (d.stat == "prior_edge")]
        assert len(r_) == 1
        return r_.iloc[0]
    fig = plt.figure(figsize=(7.0, 5.4))
    ax = fig.add_axes([0.135, 0.245, 0.27, 0.70])
    # (a) with and without bot accounts
    yy, ticks, labels = 0.0, [], []
    for unit, lab in UNITS[::-1][:1] + UNITS[:4]:
        p = sp[(sp.unit == unit) & (sp.estimator == "pooled_E1") & (sp.stat == "prior_edge")].iloc[0]
        s = sr[(sr.unit == unit) & (sr.estimator == "random_slope") & (sr.quantity == "mean") & (sr.stat == "prior_edge")].iloc[0]
        dp, ds = row_(unit, "E1 pooled"), row_(unit, "random slope")
        assert abs(dp.estimate - p.primary) < 1e-9 and abs(ds.estimate - s.primary) < 1e-9
        if unit == "rust-lang/rust":       # extended-flag group in the main resamples, as in Table 5
            x = g[(g.run == "rust_any_bot_ext") & g.fit.str.startswith("any_bot_ext=0") & (g.stat == "prior_edge")].iloc[0]
        else:
            x = g[(g.run == "nobots_boot") & (g.unit == unit) & (g.fit == "pooled_E1") & (g.stat == "prior_edge")].iloc[0]
        assert abs(x.estimate - p.nobots) < 1e-6
        o = oldl[(oldl.unit == lab) & (oldl.row == "without bot accounts")].iloc[0]
        assert o.pooled == f"{x.estimate:.2f}" and o["random slope mean"] == f"{s.nobots:.2f}"
        items = [(-0.33, GRAY, p.primary, dp.ci_lo, dp.ci_hi, True), (-0.11, GRAY, x.estimate, x.lo95, x.hi95, False),
                 (0.11, BLUE, s.primary, ds.ci_lo, ds.ci_hi, True), (0.33, BLUE, s.nobots, np.nan, np.nan, False)]
        for off, col, est, lo, hi, filled in items:
            y_ = yy + off
            if not np.isnan(lo):
                ax.plot([lo, hi], [y_, y_], color=col, lw=0.8, zorder=1)
                for xx in (lo, hi):
                    ax.plot([xx, xx], [y_ - 0.06, y_ + 0.06], color=col, lw=0.8, zorder=1)
            ax.plot(est, y_, "o", color=col, ms=5, mfc=col if filled else "white", mew=1.1, zorder=3)
        if unit == "all":
            assert (f"{p.primary:.2f}", f"{x.estimate:.2f}", f"{x.lo95:.2f}", f"{x.hi95:.2f}", f"{s.nobots:.2f}") == \
                   ("0.79", "1.16", "1.08", "1.27", "2.09")
            ax.annotate(f"{p.primary:.2f}", (dp.ci_hi, yy - 0.33), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=GRAY)
            ax.annotate(f"{x.estimate:.2f}", (x.hi95, yy - 0.11), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=GRAY)
            ax.annotate(f"{s.primary:.2f}", (ds.ci_hi, yy + 0.11), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=BLUE)
            ax.annotate(f"{s.nobots:.2f}", (s.nobots, yy + 0.33), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=BLUE)
        ticks.append(yy)
        labels.append(lab.replace("all four projects", "all four\nprojects").replace("home-assistant", "home-\nassistant"))
        yy += 1.25
    ax.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.0)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("prior edge slope")
    gx(ax)
    ax.text(-0.42, 1.03, "(a) with and without bot accounts", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
            fontweight="bold")
    hs = [Line2D([0], [0], color=GRAY, marker="o", lw=0.8, ms=5, label="pooled, all actors"),
          Line2D([0], [0], color=GRAY, marker="o", mfc="white", mew=1.1, lw=0.8, ms=5, label="pooled, without bot accounts"),
          Line2D([0], [0], color=BLUE, marker="o", lw=0.8, ms=5, label="random slope, all actors"),
          Line2D([0], [0], color=BLUE, marker="o", mfc="white", mew=1.1, lw=0, ms=5,
                 label="random slope, without bot\naccounts (no interval exists)")]
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.03, 0.175), handlelength=2.0, ncol=1,
               labelspacing=0.3)

    # (b) activity tiers
    units = [("all", "all four projects"), ("pytorch/pytorch", "pytorch"),
             ("home-assistant/core", "home-assistant"), ("rust-lang/rust", "rust")]
    YMAX = 4.7
    x0, wdt, hgt, gapx, gapy = 0.515, 0.225, 0.29, 0.03, 0.12
    axs = []
    for k, (unit, lab) in enumerate(units):
        rr, cc = divmod(k, 2)
        bx = fig.add_axes([x0 + cc * (wdt + gapx), 0.245 + (1 - rr) * (hgt + gapy), wdt, hgt])
        axs.append(bx)
        u = w[w.unit == unit]
        whole = u[u.tier == "all"]
        tot = float(whole.n_events.iloc[0])
        wp = float(whole[whole.stat == "pooled_beta:prior_edge"].value.iloc[0])
        wr = float(whole[whole.stat == "rs_mean:prior_edge"].value.iloc[0])
        bx.axhline(wp, color=GRAY, lw=0.9, ls="--", zorder=1)
        bx.axhline(wr, color=BLUE, lw=0.9, ls="--", zorder=1)
        xl = []
        for i, t in enumerate(["1", "2", "3"]):
            ut = u[u.tier == t]
            pooled = float(ut[ut.stat == "pooled_beta:prior_edge"].value.iloc[0])
            rs = float(ut[ut.stat == "rs_mean:prior_edge"].value.iloc[0])
            conv = str(ut[(ut.estimator == "random_slope") & (ut.stat == "converged")].value.iloc[0]).lower() == "true"
            e3 = row_(unit, f"E3 activity_tier={t}")
            assert abs(e3.estimate - pooled) < 1e-4
            share = 100 * float(ut.n_events.iloc[0]) / tot
            xp, xr = i - 0.13, i + 0.13
            hi = min(e3.ci_hi, YMAX)
            bx.plot([xp, xp], [e3.ci_lo, hi], color=GRAY, lw=0.8, zorder=2)
            bx.plot([xp - 0.05, xp + 0.05], [e3.ci_lo, e3.ci_lo], color=GRAY, lw=0.8, zorder=2)
            if e3.ci_hi > YMAX:        # interval runs past the axis: arrow head at the limit, upper bound printed
                bx.plot(xp, YMAX - 0.06, marker="^", color=GRAY, ms=4.5, zorder=4, clip_on=False)
                bx.annotate(f"to {e3.ci_hi:.1f}", (xp, YMAX - 0.06), xytext=(5, -1), textcoords="offset points", fontsize=7.5,
                            color=GRAY, va="center")
            else:
                bx.plot([xp - 0.05, xp + 0.05], [hi, hi], color=GRAY, lw=0.8, zorder=2)
            bx.plot(xp, pooled, "o", color=GRAY, ms=5, zorder=3)
            bx.plot(xr, rs, "o", color=BLUE, ms=5, zorder=3, mfc=BLUE if conv else "white", mew=1.0)
            if unit == "all" and t == "3":
                assert (f"{pooled:.2f}", f"{rs:.2f}") == ("0.76", "1.83")
                bx.annotate(f"{pooled:.2f}", (xp, pooled), xytext=(-7, -8), textcoords="offset points", ha="right",
                            va="center", fontsize=8, color=GRAY)
                bx.annotate(f"{rs:.2f}", (xr, rs), xytext=(-7, -7), textcoords="offset points", ha="right", va="center",
                            fontsize=8, color=BLUE)
            xl.append(f"tier {t}\n{share:.0f}%")
        bx.set_xticks([0, 1, 2])
        bx.set_xticklabels(xl, linespacing=1.0)
        bx.set_xlim(-0.55, 2.55)
        bx.set_ylim(0, YMAX)
        bx.text(0.97, 0.955, lab, transform=bx.transAxes, va="top", ha="right", fontsize=8.5)
        gy(bx)
        if cc == 1:
            bx.tick_params(labelleft=False)
        else:
            bx.set_ylabel("prior edge slope")
    axs[0].text(-0.2, 1.045, "(b) by activity tier",
                transform=axs[0].transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold")
    hs = [Line2D([0], [0], color=GRAY, marker="o", lw=0.8, ms=5, label="pooled within tier (95% interval)"),
          Line2D([0], [0], color=BLUE, marker="o", lw=0, ms=5, label="random slope within tier"),
          Line2D([0], [0], color=BLUE, marker="o", mfc="white", mew=1.0, lw=0, ms=5,
                 label="open: fit did not meet stopping rule"),
          Line2D([0], [0], color=GRAY, marker="^", lw=0, ms=4.5, label="interval runs past the axis"),
          Line2D([0], [0], color=GRAY, lw=0.9, ls="--", label="whole unit, pooled"),
          Line2D([0], [0], color=BLUE, lw=0.9, ls="--", label="whole unit, random slope")]
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.40, 0.155), handlelength=2.0, ncol=2,
               columnspacing=1.0, labelspacing=0.3, fontsize=7.5)
    fig.text(0.515, 0.158, "tier 1 = least active; % = the tier's share of the unit's events", fontsize=8, va="bottom")
    save(fig, "figure_5")


# ---- figure 6: mixture reproduction (content as fig_gh_reproduction) -----------------------
def figure_6():
    r = pd.read_csv(TAB / "mixture_boot_reproduction.csv")
    rep = pd.read_csv(TAB / "mixture_reportable.csv")
    rep = rep[rep.version == "primary"].set_index("unit")
    fig, ax = plt.subplots(figsize=(3.5, 4.6))
    y, ticks, labels, grp, stable_shares = 0.0, [], [], [], []
    for unit, lab in UNITS:
        top = y
        for K in (2, 3, 4):
            row = r[(r.unit == unit) & (r.K == K)]
            assert len(row) == 1
            row = row.iloc[0]
            stab_list = [] if rep.loc[unit, "stable_K"] == "none" else rep.loc[unit, "stable_K"].split(",")
            stable = str(K) in stab_list
            assert stable == bool(row.stable), (unit, K)
            v = float(row.share_ari_ge_080)
            ax.plot([0, v], [y, y], color="#7f7f7f", lw=0.8, zorder=1)
            ax.plot(v, y, "D", ms=5, mfc=YELLOW if stable else "white", mec=GRAY, mew=0.9, zorder=3)
            if stable:
                stable_shares.append((v, y, unit, K))
            ticks.append(y)
            labels.append(f"K = {K}")
            y += 1
        grp.append(((top + y - 1) / 2, lab))
        y += 0.8
    lo, hi = min(stable_shares), max(stable_shares)
    assert (lo[0], hi[0]) == (0.075, 0.57)        # brief register: 7.5% to 57%
    ax.annotate(f"{lo[0]:.3f}", (lo[0], lo[1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.annotate(f"{hi[0]:.2f}", (hi[0], hi[1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    for yc, lab in grp:
        ax.text(0.99, yc, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.0)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("share of 200 bootstrap resamples whose\npartition matches the full-data one\n(adjusted Rand index 0.80 or more)")
    gx(ax)
    hs = [Line2D([0], [0], color=GRAY, marker="D", mfc=YELLOW, mew=0.9, lw=0, ms=5, label="passes the stability rule"),
          Line2D([0], [0], color=GRAY, marker="D", mfc="white", mew=0.9, lw=0, ms=5, label="does not pass")]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.99, bottom=0.25)
    save(fig, "figure_6")


def main():
    figure_1()
    figure_2()
    ne = figure_3()
    print("figure 3, empty classes left out of the quantiles (world, estimator, class rank from 0): ",
          {k: v for k, v in ne.items() if v})
    figure_4()
    figure_5()
    figure_6()


if __name__ == "__main__":
    main()
