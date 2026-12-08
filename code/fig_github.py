"""Publication figures for the GitHub section (ORM estimand paper).

Reads existing result tables only; fits nothing.  One function per figure; main() makes all.
Every plotted number comes from a named file and column (see outputs/figures/README_github.md).
Run:  PYTHONUTF8=1 python code/fig_github.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
TAB = P / "outputs" / "round_b" / "full" / "tables"
WT = P / "outputs" / "round_b" / "full" / "within_tier" / "within_tier.csv"
REFIT = P / "outputs" / "refit_full" / "refit_criterion.csv"
OUT = P / "outputs" / "figures"

# ---- style -----------------------------------------------------------------------------
GRAY, BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#333333", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
LIGHT = "#d9d9d9"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.2, "lines.markersize": 5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})

# estimator -> (divergence_long 'estimator' value, plain label, colour, marker)
EST = {
    "pooled": ("E1 pooled", "pooled (E1)", GRAY, "o"),
    "capped": ("capped", "capped weights", AQUA, "^"),
    "two": ("two-stage E2_n100", "two-stage", MAGENTA, "v"),
    "rs": ("random slope", "random slope", BLUE, "o"),
    "vol": ("random slope logn", "volume-adjusted random slope", ORANGE, "s"),
}
UNITS = [("pytorch/pytorch", "pytorch"), ("home-assistant/core", "home-assistant"),
         ("rust-lang/rust", "rust"), ("scikit-learn/scikit-learn", "scikit-learn"),
         ("all", "all four projects")]


def _div():
    return pd.read_csv(TAB / "divergence_long.csv")


def _row(d, unit, estimator, stat):
    r = d[(d.unit == unit) & (d.estimator == estimator) & (d.stat == stat)]
    assert len(r) == 1, (unit, estimator, stat, len(r))
    return r.iloc[0]


def _grid_x(ax):
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.5)
    ax.set_axisbelow(True)


def _grid_y(ax):
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.5)
    ax.set_axisbelow(True)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---- figure 1: forest ------------------------------------------------------------------
def fig_gh_forest():
    d = _div()
    order = ["pooled", "capped", "two", "rs", "vol"]
    fig, ax = plt.subplots(figsize=(3.5, 6.0))
    y, ticks, labels = 0.0, [], []
    for unit, lab in UNITS:
        top = y
        for k in order:
            est, _, col, mk = EST[k]
            r = _row(d, unit, est, "prior_edge")
            big = k == "pooled"
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.6 if big else 0.8, solid_capstyle="butt", zorder=2)
            for x in (r.ci_lo, r.ci_hi):
                ax.plot([x, x], [y - 0.15, y + 0.15], color=col, lw=0.8, zorder=2)
            ax.plot(r.estimate, y, mk, color=col, ms=6.5 if big else 5, zorder=3,
                    mec="white" if not big else col, mew=0.4)
            if k == "pooled":
                pooled_x, pooled_y = r.estimate, y
            y += 1
        n = int(_row(d, unit, "E1 pooled", "prior_edge").n_actors)
        # dotted line from the pooled estimate down through the rest of its group
        ax.plot([pooled_x, pooled_x], [pooled_y, y - 1 + 0.4], color=GRAY, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ticks.append((top + y - 1) / 2)
        labels.append(f"{lab}\n({n} actors)")
        y += 0.9
    # direct values for the two numbers the caption discusses (all four projects)
    ra = _row(d, "all", "E1 pooled", "prior_edge")
    rb = _row(d, "all", "random slope", "prior_edge")
    ya = ticks[-1] - 2
    ax.annotate(f"{ra.estimate:.2f}", (ra.ci_hi, ya), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=GRAY)
    ax.annotate(f"{rb.estimate:.2f}", (rb.ci_hi, ya + 3), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=BLUE)
    ax.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-0.7, 4.4)
    ax.set_xlabel("prior edge slope, with 95% actor-bootstrap interval")
    _grid_x(ax)
    handles = [Line2D([0], [0], color=EST[k][2], marker=EST[k][3], lw=1.2, ms=5, label=EST[k][1]) for k in order]
    handles.append(Line2D([0], [0], color=GRAY, lw=0.7, ls=(0, (1, 1.5)), label="pooled estimate, carried down"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.0, handlelength=2.0)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.99, bottom=0.17)
    _save(fig, "fig_gh_forest")


# ---- figure 2: tiers -------------------------------------------------------------------
def fig_gh_tiers():
    w = pd.read_csv(WT, dtype={"tier": str})
    units = [("all", "all four projects"), ("pytorch/pytorch", "pytorch"),
             ("home-assistant/core", "home-assistant"), ("rust-lang/rust", "rust")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.0), sharey=True)
    tier_name = {"1": "tier 1\n(least active)", "2": "tier 2", "3": "tier 3\n(most active)"}
    for ax, (unit, lab) in zip(axes.ravel(), units):
        u = w[w.unit == unit]
        whole = u[u.tier == "all"]
        tot = float(whole.n_events.iloc[0])
        wp = float(whole[whole.stat == "pooled_beta:prior_edge"].value.iloc[0])
        wr = float(whole[whole.stat == "rs_mean:prior_edge"].value.iloc[0])
        ax.axhline(wp, color=GRAY, lw=0.9, ls="--", zorder=1)
        ax.axhline(wr, color=BLUE, lw=0.9, ls="--", zorder=1)
        xt, xl = [], []
        for i, t in enumerate(["1", "2", "3"]):
            ut = u[u.tier == t]
            pooled = float(ut[ut.stat == "pooled_beta:prior_edge"].value.iloc[0])
            rs = float(ut[ut.stat == "rs_mean:prior_edge"].value.iloc[0])
            conv = ut[(ut.estimator == "random_slope") & (ut.stat == "converged")].value.iloc[0]
            conv = str(conv).lower() == "true"
            share = 100 * float(ut.n_events.iloc[0]) / tot
            xp, xr = i - 0.08, i + 0.08
            ax.plot([xp, xr], [pooled, rs], color="#7f7f7f", lw=0.8, zorder=2)
            ax.plot(xp, pooled, "o", color=GRAY, ms=5.5, zorder=3)
            ax.plot(xr, rs, "o", color=BLUE, ms=5.5, zorder=3,
                    mfc=BLUE if conv else "white", mew=1.0)
            if unit == "all" and t == "3":
                ax.annotate(f"{pooled:.2f}", (xp, pooled), xytext=(0, -9), textcoords="offset points",
                            ha="center", va="center", fontsize=8, color=GRAY)
                ax.annotate(f"{rs:.2f}", (xr, rs), xytext=(5, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=8, color=BLUE)
            xt.append(i)
            xl.append(f"{tier_name[t]}\n{share:.1f}% of events")
        ax.set_xticks(xt)
        ax.set_xticklabels(xl)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0, 4.7)
        ax.text(0.02, 0.98, lab, transform=ax.transAxes, va="top", ha="left", fontsize=9)
        _grid_y(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("prior edge slope")
    handles = [
        Line2D([0], [0], color=GRAY, marker="o", lw=0, ms=5.5, label="pooled (E1), within tier"),
        Line2D([0], [0], color=BLUE, marker="o", lw=0, ms=5.5, label="random slope mean, within tier"),
        Line2D([0], [0], color=BLUE, marker="o", mfc="white", mew=1.0, lw=0, ms=5.5,
               label="open: random slope fit did not meet the stopping rule"),
        Line2D([0], [0], color=GRAY, lw=0.9, ls="--", label="whole unit, pooled (E1)"),
        Line2D([0], [0], color=BLUE, lw=0.9, ls="--", label="whole unit, random slope mean"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.99, bottom=0.2, hspace=0.5, wspace=0.06)
    _save(fig, "fig_gh_tiers")


# ---- figure 3: with and without bot accounts -------------------------------------------
def fig_gh_nobots():
    d = _div()
    sp = pd.read_csv(TAB / "sens_pooled.csv")
    sr = pd.read_csv(TAB / "sens_random_slopes.csv")
    fig, ax = plt.subplots(figsize=(3.5, 4.3))
    y, ticks, labels = 0.0, [], []
    off = {"pooled": -0.2, "rs": 0.2}
    for unit, lab in UNITS:
        p = sp[(sp.unit == unit) & (sp.estimator == "pooled_E1") & (sp.stat == "prior_edge")].iloc[0]
        s = sr[(sr.unit == unit) & (sr.estimator == "random_slope") & (sr.quantity == "mean")
               & (sr.stat == "prior_edge")].iloc[0]
        dp = _row(d, unit, "E1 pooled", "prior_edge")
        ds = _row(d, unit, "random slope", "prior_edge")
        assert abs(dp.estimate - p.primary) < 1e-9 and abs(ds.estimate - s.primary) < 1e-9
        for k, with_b, no_b, lo, hi in (("pooled", p.primary, p.nobots, dp.ci_lo, dp.ci_hi),
                                        ("rs", s.primary, s.nobots, ds.ci_lo, ds.ci_hi)):
            col = EST[k][2]
            yy = y + off[k]
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.8, zorder=1)
            for x in (lo, hi):
                ax.plot([x, x], [yy - 0.07, yy + 0.07], color=col, lw=0.8, zorder=1)
            if abs(no_b - with_b) > 0.3:
                ax.annotate("", xy=(no_b, yy), xytext=(with_b, yy), zorder=2,
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, shrinkA=3.2, shrinkB=3.6,
                                            mutation_scale=7))
            else:
                ax.plot([with_b, no_b], [yy, yy], color=col, lw=1.0, zorder=2)
            ax.plot(with_b, yy, "o", color=col, ms=5, zorder=3)
            ax.plot(no_b, yy, "o", color=col, mfc="white", mew=1.1, ms=5, zorder=4)
            if unit == "all":
                ax.annotate(f"{with_b:.2f} to {no_b:.2f}", (max(hi, no_b, with_b), yy), xytext=(7, 0), textcoords="offset points",
                            va="center", ha="left", fontsize=8, color=col)
        ticks.append(y)
        labels.append(lab)
        y += 1.3
    ax.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(-0.1, 4.6)
    ax.set_xlabel("prior edge slope")
    _grid_x(ax)
    handles = [
        Line2D([0], [0], color=GRAY, marker="o", lw=1.2, ms=5, label="pooled (E1)"),
        Line2D([0], [0], color=BLUE, marker="o", lw=1.2, ms=5, label="random slope mean"),
        Line2D([0], [0], color="#7f7f7f", marker="o", lw=0, ms=5, label="with bot accounts (95% interval)"),
        Line2D([0], [0], color="#7f7f7f", marker="o", mfc="white", mew=1.1, lw=0, ms=5,
               label="without bot accounts (point only)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.0)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.99, bottom=0.19)
    _save(fig, "fig_gh_nobots")


# ---- figure 4: reproduction share ------------------------------------------------------
def fig_gh_reproduction():
    r = pd.read_csv(TAB / "mixture_boot_reproduction.csv")
    rep = pd.read_csv(TAB / "mixture_reportable.csv")
    rep = rep[rep.version == "primary"].set_index("unit")
    fig, ax = plt.subplots(figsize=(3.5, 4.6))
    y, ticks, labels, grp = 0.0, [], [], []
    stable_shares = []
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
    lo = min(stable_shares)
    hi = max(stable_shares)
    ax.annotate(f"{lo[0]:.3f}", (lo[0], lo[1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.annotate(f"{hi[0]:.2f}", (hi[0], hi[1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    for yc, lab in grp:
        ax.text(0.99, yc, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5,
                fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.0)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("share of 200 bootstrap resamples whose\npartition matches the full-data one\n(adjusted Rand index 0.80 or more)")
    _grid_x(ax)
    handles = [
        Line2D([0], [0], color=GRAY, marker="D", mfc=YELLOW, mew=0.9, lw=0, ms=5, label="passes the stability rule"),
        Line2D([0], [0], color=GRAY, marker="D", mfc="white", mew=0.9, lw=0, ms=5, label="does not pass"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.0)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.99, bottom=0.25)
    _save(fig, "fig_gh_reproduction")


# ---- figure 5: random-intercept refit --------------------------------------------------
def fig_gh_refit():
    rf = pd.read_csv(REFIT)
    rf = rf[rf.spec == "E1"].copy()
    for c in ("exceeds_half_width", "sign_change", "profile_not_max"):
        rf[c] = rf[c].astype(str).str.lower() == "true"
    coefs = [("prior_edge", "prior edge"), ("four_cycle", "four cycle"), ("popularity", "popularity"),
             ("popularity_sq", "popularity squared"), ("target_age", "target age"), ("response", "response"),
             ("is_pr", "pull request"), ("own_target", "own target")]
    style = {"prior_edge": (BLUE, "P", 7.5), "four_cycle": (ORANGE, "X", 7.5)}
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.3), sharex=True, sharey=True)
    flat = axes.ravel()
    notes = {("rust-lang/rust", "four_cycle"): "1.08", ("scikit-learn/scikit-learn", "four_cycle"): "1.57",
             ("rust-lang/rust", "target_age"): "2.06"}
    for ax, (unit, lab) in zip(flat, UNITS):
        u = rf[rf.unit == ("all" if unit == "all" else unit)]
        for i, (c, clab) in enumerate(coefs):
            row = u[u.stat == c]
            assert len(row) == 1, (unit, c)
            row = row.iloc[0]
            v = float(row.shift_over_half_width)
            col, mk, ms = style.get(c, ("#8c8c8c", "o", 4.5))
            ax.plot([0, v], [i, i], color=col, lw=0.8, zorder=1)
            ax.plot(v, i, mk, color=col, ms=ms, zorder=3)
            if row.sign_change:
                ax.plot(v, i, "o", mfc="none", mec=GRAY, mew=0.9, ms=10, zorder=4)
            if (unit, c) in notes:
                ax.annotate(f"{v:.2f}", (v, i), xytext=(8, 0), textcoords="offset points", va="center",
                            ha="left", fontsize=8)
        ax.axvline(1.0, color="#7f7f7f", lw=0.8, ls="--", zorder=0)
        ax.set_yticks(range(len(coefs)))
        ax.set_yticklabels([c[1] for c in coefs])
        ax.tick_params(axis="y", length=0)
        ax.text(0.98, 0.02, lab, transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
        _grid_x(ax)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlim(-0.06, 2.65)
    for ax in axes[:, 0]:
        for lbl in ax.get_yticklabels()[:2]:
            lbl.set_fontweight("bold")
    for ax in axes[:, 1:].ravel():
        ax.tick_params(axis="y", labelleft=False)
    for ax in axes[1, :]:
        ax.set_xlabel("shift / bootstrap half-width")
    for ax in axes[0, :]:
        ax.tick_params(axis="x", labelbottom=True)
    leg = flat[5]
    leg.axis("off")
    handles = [
        Line2D([0], [0], color=BLUE, marker="P", lw=0.8, ms=7.5, label="prior edge"),
        Line2D([0], [0], color=ORANGE, marker="X", lw=0.8, ms=7.5, label="four cycle"),
        Line2D([0], [0], color="#8c8c8c", marker="o", lw=0.8, ms=4.5, label="other coefficients"),
        Line2D([0], [0], mfc="none", mec=GRAY, marker="o", mew=0.9, lw=0, ms=10, label="coefficient changes sign"),
        Line2D([0], [0], color="#7f7f7f", lw=0.8, ls="--", label="pre-declared threshold (1.0)"),
    ]
    leg.legend(handles=handles, loc="center left", frameon=False, bbox_to_anchor=(0.0, 0.5))
    fig.subplots_adjust(left=0.17, right=0.99, top=0.99, bottom=0.08, hspace=0.12, wspace=0.08)
    _save(fig, "fig_gh_refit")


def main():
    for f in (fig_gh_forest, fig_gh_tiers, fig_gh_nobots, fig_gh_reproduction, fig_gh_refit):
        f()
        print("made", f.__name__)


if __name__ == "__main__":
    main()
