"""Revised main-text figures 1 to 6 for manuscript draft v2.

Copies the plotting logic of code/fig_paper.py (left untouched) into
outputs/figures/paper_v2/ with three targeted visual fixes:
- Figure 1: adds panel label '(d)' to the bottom-right panel.
- Figure 4(a): adds clean white text backgrounds so callouts do not clash with the diagonal.
- Figure 5: resolves the open-blue-circle collision between Panel (a) (without-bot random
  slope) and Panel (b) (unconverged within-tier random slope, now a blue 'X' marker), and
  uses nobots_boot consistently across all five units (rust [1.05, 1.23]).

Reads existing result files only; fits nothing.
"""
import importlib.util
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fig_paper_base", P / "code" / "fig_paper.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)

# Redirect output folder to outputs/figures/paper_v2 (leaves v1 untouched)
fp.OUT = P / "outputs" / "figures" / "paper_v2"


def figure_1_v2():
    t = pd.read_csv(fp.SIM / "truth_by_cell.csv")
    r = pd.read_csv(fp.SIM / "recovery_target.csv")
    m = pd.read_csv(fp.SIM / "mixture_class_recovery_S3_K2.csv")
    s2 = t[t.cell.str.startswith("S2")].copy()
    s2["sd"] = s2.cell.str.extract(r"sd=([\d.]+)").astype(float)
    s2["r2"] = s2.cell.str.extract(r"r2=([\d.]+)").astype(float)
    series = [(0.5, "slope SD 0.5", fp.BLUE, "o"), (1.0, "slope SD 1.0", fp.ORANGE, "s")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.9))
    for ax, stat, lab in zip(axes[0], ["prior_edge", "popularity"], ["(a) prior edge", "(b) popularity"]):
        for sd, sl, col, mk in series:
            d = s2[(s2.stat == stat) & (s2.sd == sd)].sort_values("r2")
            ax.errorbar(d.r2, d.E1_minus_E2_mean, yerr=d.E1_minus_E2_sd, label=sl, capsize=fp.CAP,
                        elinewidth=fp.ELW, capthick=fp.ELW, ecolor=col, color=col, marker=mk,
                        ms=fp.MS, lw=fp.LW, mec=fp.GRAY, mew=0.4)
        fp.zero(ax)
        fp.gy(ax)
        ax.set_xticks([0, 0.5, 0.9])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.62, 1.2)
        ax.set_xlabel("share of slope variance positively tied to activity")
        fp.letter(ax, lab)
    axes[0, 0].set_ylabel("pooled estimate minus actor average")
    axes[0, 1].tick_params(labelleft=False)
    pe = s2[s2.stat == "prior_edge"].set_index(["sd", "r2"]).E1_minus_E2_mean
    po = s2[s2.stat == "popularity"].set_index(["sd", "r2"]).E1_minus_E2_mean
    a = axes[0, 0]
    a.annotate(fp.sg(pe[(0.5, 0.0)]), (0.0, pe[(0.5, 0.0)]), xytext=(-7, 0), textcoords="offset points",
               fontsize=8, color=fp.BLUE, ha="right", va="center")
    a.annotate(fp.sg(pe[(1.0, 0.0)]), (0.0, pe[(1.0, 0.0)]), xytext=(-7, 0), textcoords="offset points",
               fontsize=8, color=fp.ORANGE, ha="right", va="center")
    y9 = (pe[(0.5, 0.9)] + pe[(1.0, 0.9)]) / 2
    a.annotate(f"SD 0.5: {fp.sg(pe[(0.5, 0.9)])}", (0.9, y9), xytext=(9, 6), textcoords="offset points",
               fontsize=8, color=fp.BLUE, va="center")
    a.annotate(f"SD 1.0: {fp.sg(pe[(1.0, 0.9)])}", (0.9, y9), xytext=(9, -6), textcoords="offset points",
               fontsize=8, color=fp.ORANGE, va="center")
    b = axes[0, 1]
    for sd, sl, col, _ in series:
        b.annotate(sl.replace("slope ", ""), (0.9, po[(sd, 0.9)]), xytext=(9, 0), textcoords="offset points",
                   fontsize=8, color=col, va="center")
    a.legend(frameon=False, loc="upper left", handlelength=1.5)

    cells, rho = ["S3 rho=0.0", "S3 rho=0.5", "S3 rho=0.9"], [0.0, 0.5, 0.9]
    for ax, stat, lab in zip(axes[1], ["prior_edge", "popularity"],
                             ["(c) two-class cells, prior edge", "(d) two-class cells, popularity"]):
        def get(est, key):
            d = r[(r.estimator == est) & (r.key == key) & (r.stat == stat)].set_index("cell").loc[cells]
            return d.est_mean.values
        e1 = get("pooled", "E1")
        e3a, e3b = get("subgroup", "E3_label0"), get("subgroup", "E3_label1")
        mm = m[(m.stat == stat) & (m.K == 2)]
        e4a = mm[mm.estimand == "E4_class0"].set_index("cell").loc[cells].est_mean.values
        e4b = mm[mm.estimand == "E4_class1"].set_index("cell").loc[cells].est_mean.values
        e2 = t[(t.stat == stat) & t.cell.isin(cells)].set_index("cell").loc[cells].E2_mean.values
        ax.plot(rho, e4a, **fp.marks(fp.YELLOW, "D"))
        ax.plot(rho, e4b, **fp.marks(fp.YELLOW, "D", filled=False))
        ax.plot(rho, e3a, **fp.marks(fp.ORANGE, "s"))
        ax.plot(rho, e3b, **fp.marks(fp.ORANGE, "s", filled=False))
        ax.plot(rho, e2, color=fp.AQUA, lw=1.4, ls=(0, (4, 2)))
        ax.plot(rho, e1, **fp.marks(fp.GRAY, "o"))
        fp.zero(ax)
        fp.gy(ax)
        ax.set_xticks(rho)
        ax.set_xlim(-0.12, 1.3)
        ax.set_xlabel("alignment of the label with the class (\u03c1)")
        fp.letter(ax, lab)
        up = stat == "prior_edge"
        ax.annotate(f"pooled {fp.sg(e1[-1])}", (0.9, e1[-1]), xytext=(9, -5 if up else -6),
                    textcoords="offset points", fontsize=8, color=fp.GRAY, va="center")
        ax.annotate(f"actor\naverage {fp.sg(e2[-1])}", (0.9, e2[-1]), xytext=(9, 9),
                    textcoords="offset points", fontsize=8, color="#008a6f", va="center", linespacing=0.95)
    axes[1, 0].set_ylabel("slope")
    hs = [Line2D([], [], **fp.marks(fp.GRAY, "o"), label="pooled estimate"),
          Line2D([], [], color=fp.AQUA, lw=1.4, ls=(0, (4, 2)), label="actor average (truth)"),
          Line2D([], [], **fp.marks(fp.ORANGE, "s"), label="labeled-group estimates"),
          Line2D([], [], **fp.marks(fp.YELLOW, "D"), label="latent-class estimates (mixture, K = 2)"),
          Line2D([], [], color=fp.GRAY, marker="o", mfc="white", mec=fp.GRAY, mew=0.6, ms=fp.MS, lw=0,
                 label="open marker: second group or class")]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.955, bottom=0.165, hspace=0.42, wspace=0.12)
    fp.save(fig, "figure_1")


def figure_4_v2():
    d = pd.read_csv(fp.TAB / "divergence_long.csv")
    fig = plt.figure(figsize=(7.0, 6.3))
    ax = fig.add_axes([0.075, 0.545, 0.36, 0.36 * 7.0 / 6.3])
    files = {"pytorch/pytorch": "pytorch__pytorch__primary.json", "home-assistant/core": "home-assistant__core__primary.json",
             "rust-lang/rust": "rust-lang__rust__primary.json", "scikit-learn/scikit-learn": "scikit-learn__scikit-learn__primary.json",
             "all": "all__primary.json"}
    ax.plot([0, 1], [0, 1], color=fp.REF, lw=0.7, ls="--", zorder=1)
    for u, _ in fp.UNITS[:4]:
        x, y, _, _, _, _ = fp._lorenz(files[u])
        ax.plot(x, y, color="#9cc3f2", lw=0.8, zorder=2)
    x, y, xe, ye, pe, n = fp._lorenz(files["all"])
    ax.plot(xe, ye, color=fp.GRAY, lw=1.1, ls=(0, (4, 2)), zorder=3)
    ax.plot(x, y, color=fp.BLUE, lw=1.8, zorder=4)
    top5_w = pe["top5pct_share"]
    k5 = max(1, int(round(0.05 * len(n))))
    top5_e = n[-k5:].sum() / n.sum()
    x5 = 1 - k5 / len(n)
    ax.axvline(x5, color=fp.REF, lw=0.6, ls=":", zorder=1)
    ax.plot(x5, 1 - top5_w, "o", color=fp.BLUE, ms=4, zorder=5)
    ax.plot(x5, 1 - top5_e, "o", color=fp.GRAY, ms=4, zorder=5)
    clean_box = dict(fc="white", ec="none", alpha=0.90, pad=1.2)
    ax.annotate(f"top 5% of actors hold\n{100 * top5_w:.0f}% of the weight", (x5, 1 - top5_w), xytext=(-40, -10),
                textcoords="offset points", fontsize=8, color=fp.BLUE, ha="right", va="center", bbox=clean_box,
                arrowprops=dict(arrowstyle="-", color=fp.BLUE, lw=0.5, shrinkA=1, shrinkB=3))
    ax.annotate(f"and {100 * top5_e:.0f}% of events", (x5, 1 - top5_e), xytext=(-40, 18), textcoords="offset points",
                fontsize=8, color=fp.GRAY, ha="right", va="center", bbox=clean_box,
                arrowprops=dict(arrowstyle="-", color=fp.GRAY, lw=0.5, shrinkA=1, shrinkB=3))
    ax.text(0.03, 0.86, f"{pe['actors_for_50pct']} of {len(n)} actors carry\nhalf of the weight", transform=ax.transAxes,
            fontsize=8, color=fp.BLUE, va="top", bbox=clean_box)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.03, 1.0)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("share of actors, from lowest to highest")
    ax.set_ylabel("cumulative share")
    fp.gy(ax)
    fp.gx(ax)
    fp.letter(ax, "(a) who carries the pooled estimate")
    hs = [Line2D([], [], color=fp.BLUE, lw=1.8, label="weight on prior edge, all four projects"),
          Line2D([], [], color="#9cc3f2", lw=0.8, label="weight on prior edge, each project"),
          Line2D([], [], color=fp.GRAY, lw=1.1, ls=(0, (4, 2)), label="events, all four projects"),
          Line2D([], [], color=fp.REF, lw=0.7, ls="--", label="equal shares")]
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.045, 0.435), handlelength=2.0)

    EST = {"pooled": ("E1 pooled", "pooled", fp.GRAY, "o"), "capped": ("capped", "capped weights", fp.AQUA, "^"),
           "two": ("two-stage E2_n100", "two-stage (100+ events)", fp.MAGENTA, "v"),
           "rs": ("random slope", "random slope", fp.BLUE, "o"),
           "vol": ("random slope logn", "volume-adjusted random slope", fp.ORANGE, "s")}
    order = ["pooled", "capped", "two", "rs", "vol"]
    bx = fig.add_axes([0.665, 0.075, 0.325, 0.89])

    def row_(unit, est):
        return d[(d.unit == unit) & (d.estimator == est) & (d.stat == "prior_edge")].iloc[0]

    yy, ticks, labels = 0.0, [], []
    for unit, lab in fp.UNITS:
        top = yy
        for k in order:
            est, _, col, mk = EST[k]
            r_ = row_(unit, est)
            big = k == "pooled"
            bx.plot([r_.ci_lo, r_.ci_hi], [yy, yy], color=col, lw=1.6 if big else 0.8, solid_capstyle="butt", zorder=2)
            for xx in (r_.ci_lo, r_.ci_hi):
                bx.plot([xx, xx], [yy - 0.15, yy + 0.15], color=col, lw=0.8, zorder=2)
            bx.plot(r_.estimate, yy, mk, color=col, ms=6.5 if big else 5, zorder=3,
                    mec="white" if not big else col, mew=0.4)
            if big:
                px, py = r_.estimate, yy
            yy += 1
        n_ = int(row_(unit, "E1 pooled").n_actors)
        n2 = int(row_(unit, "two-stage E2_n100").n_actors)
        bx.plot([px, px], [py, yy - 1 + 0.4], color=fp.GRAY, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        ticks.append((top + yy - 1) / 2)
        labels.append(f"{lab}\n{n_} actors\n({n2} with 100+\nevents)")
        yy += 0.9
    ra, rb, rv = row_("all", "E1 pooled"), row_("all", "random slope"), row_("all", "random slope logn")
    ya = ticks[-1] - 2
    bx.annotate(f"{ra.estimate:.2f}", (ra.ci_hi, ya), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=fp.GRAY)
    bx.annotate(f"{rb.estimate:.2f}", (rb.ci_hi, ya + 3), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=fp.BLUE)
    bx.annotate(f"{rv.estimate:.2f}", (rv.ci_hi, ya + 4), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=fp.ORANGE)
    bx.axvline(0, color="#7f7f7f", lw=0.7, ls="--", zorder=0)
    bx.set_yticks(ticks)
    bx.set_yticklabels(labels, linespacing=1.0)
    bx.tick_params(axis="y", length=0)
    bx.invert_yaxis()
    bx.set_xlim(-0.7, 4.4)
    bx.set_xlabel("prior edge slope, with 95% interval")
    fp.gx(bx)
    bx.text(-0.52, 1.004, "(b) prior edge by unit and estimator", transform=bx.transAxes, ha="left", va="bottom",
            fontsize=8.5, fontweight="bold")
    hs = [Line2D([0], [0], color=EST[k][2], marker=EST[k][3], lw=1.2, ms=5, label=EST[k][1]) for k in order]
    hs.append(Line2D([0], [0], color=fp.GRAY, lw=0.7, ls=(0, (1, 1.5)), label="pooled estimate, carried down"))
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.045, 0.27), handlelength=2.0,
               title="Panel (b)", title_fontsize=8, alignment="left")
    fig.text(0.057, 0.438, "Panel (a)", fontsize=8, va="bottom")
    fp.save(fig, "figure_4")


def figure_5_v2():
    d = pd.read_csv(fp.TAB / "divergence_long.csv")
    sp = pd.read_csv(fp.TAB / "sens_pooled.csv")
    sr = pd.read_csv(fp.TAB / "sens_random_slopes.csv")
    g = pd.read_csv(fp.G4 / "g4_summary.csv")
    w = pd.read_csv(fp.WT, dtype={"tier": str})

    def row_(unit, est):
        return d[(d.unit == unit) & (d.estimator == est) & (d.stat == "prior_edge")].iloc[0]

    fig = plt.figure(figsize=(7.0, 5.4))
    ax = fig.add_axes([0.135, 0.245, 0.27, 0.70])
    yy, ticks, labels = 0.0, [], []
    for unit, lab in fp.UNITS[::-1][:1] + fp.UNITS[:4]:
        p = sp[(sp.unit == unit) & (sp.estimator == "pooled_E1") & (sp.stat == "prior_edge")].iloc[0]
        s = sr[(sr.unit == unit) & (sr.estimator == "random_slope") & (sr.quantity == "mean") & (sr.stat == "prior_edge")].iloc[0]
        dp, ds = row_(unit, "E1 pooled"), row_(unit, "random slope")
        # Uniform nobots_boot across all five units
        x = g[(g.run == "nobots_boot") & (g.unit == unit) & (g.fit == "pooled_E1") & (g.stat == "prior_edge")].iloc[0]
        items = [(-0.33, fp.GRAY, p.primary, dp.ci_lo, dp.ci_hi, True),
                 (-0.11, fp.GRAY, x.estimate, x.lo95, x.hi95, False),
                 (0.11, fp.BLUE, s.primary, ds.ci_lo, ds.ci_hi, True),
                 (0.33, fp.BLUE, s.nobots, np.nan, np.nan, False)]
        for off, col, est, lo, hi, filled in items:
            y_ = yy + off
            if not np.isnan(lo):
                ax.plot([lo, hi], [y_, y_], color=col, lw=0.8, zorder=1)
                for xx in (lo, hi):
                    ax.plot([xx, xx], [y_ - 0.06, y_ + 0.06], color=col, lw=0.8, zorder=1)
            ax.plot(est, y_, "o", color=col, ms=5, mfc=col if filled else "white", mew=1.1, zorder=3)
        if unit == "all":
            ax.annotate(f"{p.primary:.2f}", (dp.ci_hi, yy - 0.33), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=fp.GRAY)
            ax.annotate(f"{x.estimate:.2f}", (x.hi95, yy - 0.11), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=fp.GRAY)
            ax.annotate(f"{s.primary:.2f}", (ds.ci_hi, yy + 0.11), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=fp.BLUE)
            ax.annotate(f"{s.nobots:.2f}", (s.nobots, yy + 0.33), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=fp.BLUE)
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
    fp.gx(ax)
    ax.text(-0.42, 1.03, "(a) with and without bot accounts", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, fontweight="bold")
    hs = [Line2D([0], [0], color=fp.GRAY, marker="o", lw=0.8, ms=5, label="pooled, all actors"),
          Line2D([0], [0], color=fp.GRAY, marker="o", mfc="white", mew=1.1, lw=0.8, ms=5, label="pooled, without bot accounts"),
          Line2D([0], [0], color=fp.BLUE, marker="o", lw=0.8, ms=5, label="random slope, all actors"),
          Line2D([0], [0], color=fp.BLUE, marker="o", mfc="white", mew=1.1, lw=0, ms=5,
                 label="random slope, without bot\naccounts (point estimate only)")]
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.03, 0.175), handlelength=2.0, ncol=1,
               labelspacing=0.3)

    # (b) activity tiers — distinct blue 'X' marker for fits not meeting stopping rule (resolves symbol collision!)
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
        bx.axhline(wp, color=fp.GRAY, lw=0.9, ls="--", zorder=1)
        bx.axhline(wr, color=fp.BLUE, lw=0.9, ls="--", zorder=1)
        xl = []
        for i, t in enumerate(["1", "2", "3"]):
            ut = u[u.tier == t]
            pooled = float(ut[ut.stat == "pooled_beta:prior_edge"].value.iloc[0])
            rs = float(ut[ut.stat == "rs_mean:prior_edge"].value.iloc[0])
            conv = str(ut[(ut.estimator == "random_slope") & (ut.stat == "converged")].value.iloc[0]).lower() == "true"
            e3 = row_(unit, f"E3 activity_tier={t}")
            share = 100 * float(ut.n_events.iloc[0]) / tot
            xp, xr = i - 0.13, i + 0.13
            hi = min(e3.ci_hi, YMAX)
            bx.plot([xp, xp], [e3.ci_lo, hi], color=fp.GRAY, lw=0.8, zorder=2)
            bx.plot([xp - 0.05, xp + 0.05], [e3.ci_lo, e3.ci_lo], color=fp.GRAY, lw=0.8, zorder=2)
            if e3.ci_hi > YMAX:
                bx.plot(xp, YMAX - 0.06, marker="^", color=fp.GRAY, ms=4.5, zorder=4, clip_on=False)
                bx.annotate(f"to {e3.ci_hi:.1f}", (xp, YMAX - 0.06), xytext=(5, -1), textcoords="offset points",
                            fontsize=7.5, color=fp.GRAY, va="center")
            else:
                bx.plot([xp - 0.05, xp + 0.05], [hi, hi], color=fp.GRAY, lw=0.8, zorder=2)
            bx.plot(xp, pooled, "o", color=fp.GRAY, ms=5, zorder=3)
            if conv:
                bx.plot(xr, rs, "o", color=fp.BLUE, ms=5, zorder=3, mfc=fp.BLUE, mew=0.8)
            else:
                bx.plot(xr, rs, "X", color=fp.BLUE, ms=5.5, zorder=3, mfc="white", mec=fp.BLUE, mew=1.0)
            if unit == "all" and t == "3":
                bx.annotate(f"{pooled:.2f}", (xp, pooled), xytext=(-7, -8), textcoords="offset points", ha="right",
                            va="center", fontsize=8, color=fp.GRAY)
                bx.annotate(f"{rs:.2f}", (xr, rs), xytext=(-7, -7), textcoords="offset points", ha="right",
                            va="center", fontsize=8, color=fp.BLUE)
            xl.append(f"tier {t}\n{share:.0f}%")
        bx.set_xticks([0, 1, 2])
        bx.set_xticklabels(xl, linespacing=1.0)
        bx.set_xlim(-0.55, 2.55)
        bx.set_ylim(0, YMAX)
        bx.text(0.97, 0.955, lab, transform=bx.transAxes, va="top", ha="right", fontsize=8.5)
        fp.gy(bx)
        if cc == 1:
            bx.tick_params(labelleft=False)
        else:
            bx.set_ylabel("prior edge slope")
    axs[0].text(-0.2, 1.045, "(b) by activity tier", transform=axs[0].transAxes, ha="left", va="bottom",
                fontsize=8.5, fontweight="bold")
    hs = [Line2D([0], [0], color=fp.GRAY, marker="o", lw=0.8, ms=5, label="pooled within tier (95% interval)"),
          Line2D([0], [0], color=fp.BLUE, marker="o", lw=0, ms=5, label="random slope within tier"),
          Line2D([0], [0], color=fp.BLUE, marker="X", mfc="white", mec=fp.BLUE, mew=1.0, lw=0, ms=5.5,
                 label="X: fit did not meet stopping rule"),
          Line2D([0], [0], color=fp.GRAY, marker="^", lw=0, ms=4.5, label="interval runs past the axis"),
          Line2D([0], [0], color=fp.GRAY, lw=0.9, ls="--", label="whole unit, pooled"),
          Line2D([0], [0], color=fp.BLUE, lw=0.9, ls="--", label="whole unit, random slope")]
    fig.legend(handles=hs, loc="upper left", frameon=False, bbox_to_anchor=(0.40, 0.155), handlelength=2.0, ncol=2,
               columnspacing=1.0, labelspacing=0.3, fontsize=7.5)
    fig.text(0.515, 0.158, "tier 1 = least active; % = the tier's share of the unit's events", fontsize=8, va="bottom")
    fp.save(fig, "figure_5")


if __name__ == "__main__":
    figure_1_v2()
    fp.figure_2()
    fp.figure_3()
    figure_4_v2()
    figure_5_v2()
    fp.figure_6()
