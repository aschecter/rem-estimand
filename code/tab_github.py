"""Publication tables for the GitHub section (ORM estimand paper).

Reads existing result tables only; fits nothing.  Writes CSV + Markdown to outputs/tables_paper/.
Run:  PYTHONUTF8=1 python code/tab_github.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
TAB = P / "outputs" / "round_b" / "full" / "tables"
WT = P / "outputs" / "round_b" / "full" / "within_tier" / "within_tier.csv"
CX = P / "outputs" / "round_b" / "full" / "crosstab" / "crosstab_fits.csv"
REFIT = P / "outputs" / "refit_full" / "refit_criterion.csv"
T31 = P / "outputs" / "descriptives" / "table_3_1.md"
OUT = P / "outputs" / "tables_paper"

UNITS = [("pytorch/pytorch", "pytorch"), ("home-assistant/core", "home-assistant"),
         ("rust-lang/rust", "rust"), ("scikit-learn/scikit-learn", "scikit-learn"),
         ("all", "all four projects")]
ULAB = dict(UNITS)
STATS = [("prior_edge", "prior edge"), ("popularity", "popularity"), ("popularity_sq", "popularity squared"),
         ("four_cycle", "four cycle"), ("target_age", "target age"), ("response", "response"),
         ("is_pr", "pull request"), ("own_target", "own target"), ("out_in", "out-in")]
SLAB = dict(STATS)
ESTS = [("E1 pooled", "pooled (E1)"), ("E5 pooled + out-in", "pooled with out-in (E5)"),
        ("capped", "capped weights"), ("two-stage E2_n100", "two-stage"),
        ("random slope", "random slope"), ("random slope logn", "volume-adjusted random slope")]
TIER = {"1": "activity tier 1 (least active)", "2": "activity tier 2", "3": "activity tier 3 (most active)"}


def ci(e, lo, hi, nd=2):
    if pd.isna(e):
        return ""
    s = f"{e:.{nd}f}"
    if pd.isna(lo) or pd.isna(hi):
        return s
    return f"{s} [{lo:.{nd}f}, {hi:.{nd}f}]"


def f2(x, nd=2):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def md(df, notes=()):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n" + "".join(f"\n{n}\n" for n in notes)


def write(name, df, title, notes=(), md_override=None):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    body = md_override if md_override is not None else md(df)
    text = f"# {title}\n\n{body}" + "".join(f"\n{n}\n" for n in notes)
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print("wrote", name, df.shape)


def div():
    return pd.read_csv(TAB / "divergence_long.csv")


def drow(d, unit, est, stat):
    r = d[(d.unit == unit) & (d.estimator == est) & (d.stat == stat)]
    return r.iloc[0] if len(r) == 1 else None


# ---- table 1: data ---------------------------------------------------------------------
def tab_gh_data():
    raw = {}
    for line in T31.read_text(encoding="utf-8").splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            c = [x.strip() for x in line.strip("|").split("|")]
            raw[c[0]] = c[1:]
    ic = pd.read_csv(TAB / "integrity_counts.csv")
    num = lambda k, i: float(raw[k][i].replace(",", ""))
    rows = []
    col = {"pytorch/pytorch": 0, "home-assistant/core": 1, "scikit-learn/scikit-learn": 2, "rust-lang/rust": 3, "all": 4}
    for u, lab in UNITS:
        i = col[u]
        pr = ic[(ic.unit == u) & (ic.version == "primary")].iloc[0]
        nb = ic[(ic.unit == u) & (ic.version == "nobots")].iloc[0]
        rows.append({
            "unit": lab,
            "actors": int(num("active_choosers", i)),
            "modeled events (table 3.1)": int(num("modeled_events", i)),
            "events used in fits": int(pr.n_events),
            "median events per actor": f'{num("events_per_actor_median", i):g}',
            "share of events held by top 5% of actors": f'{num("top5pct_share", i):.2f}',
            "bot accounts (flagged)": int(num("bots_any_n", i)),
            "share of events from bot accounts": f'{num("bot_event_share_any", i):.2f}',
            "accounts removed in without-bot fits": int(pr.n_actors - nb.n_actors),
        })
    df = pd.DataFrame(rows)
    notes = [
        "Note. Source for all columns except 'events used in fits' and the last column: outputs/descriptives/table_3_1.md "
        "(rows active_choosers, modeled_events, events_per_actor_median, top5pct_share, bots_any_n, bot_event_share_any). "
        "'Events used in fits' and 'accounts removed in without-bot fits' come from outputs/round_b/full/tables/integrity_counts.csv "
        "(version primary: n_events; primary minus nobots: n_actors). Actors are accounts within a project; 'all four projects' counts actors within project.",
        "Fit counts differ from table 3.1 in home-assistant (33,137 against 33,219) and in the pooled unit (136,260 against 136,342): "
        "82 short home-assistant choice sets are dropped by design before fitting (integrity_counts.csv, column dropped_sets).",
        "The without-bot fits remove 6 accounts in rust and 18 in the pooled unit, two more than the flagged count: rust-timer and "
        "rust-log-analyzer, two automation accounts on the declared manual list that the platform label and login heuristic miss "
        "(integrity_counts.csv, column removed).",
    ]
    write("tab_gh_data", df, "Table: trace data by unit", notes)


# ---- table 2: divergence ---------------------------------------------------------------
def tab_gh_divergence():
    d = div()
    rows = []
    for est, elab in ESTS:
        r = {"block": "A: all four projects", "unit": "all four projects", "estimator": elab}
        for s, slab in STATS:
            x = drow(d, "all", est, s)
            r[slab] = "" if x is None else ci(x.estimate, x.ci_lo, x.ci_hi)
        rows.append(r)
    for u, lab in UNITS[:4]:
        for est, elab in ESTS:
            x = drow(d, u, est, "prior_edge")
            r = {"block": "B: prior edge by project", "unit": lab, "estimator": elab}
            for s, slab in STATS:
                r[slab] = ci(x.estimate, x.ci_lo, x.ci_hi) if s == "prior_edge" else ""
            rows.append(r)
    df = pd.DataFrame(rows)
    a = df[df.block.str.startswith("A")].drop(columns=["block", "unit"])
    b = df[df.block.str.startswith("B")]
    bw = b.pivot(index="unit", columns="estimator", values="prior edge").reindex([l for _, l in UNITS[:4]])
    bw = bw[[e for _, e in ESTS]].reset_index()
    nact = {lab: int(drow(d, u, "E1 pooled", "prior_edge").n_actors) for u, lab in UNITS}
    bw.insert(1, "actors", [nact[x] for x in bw.unit])
    body = ("**Block A. All four projects (797 actors), all statistics, estimate [95% actor-bootstrap interval]**\n\n"
            + md(a) + "\n**Block B. Prior edge by project**\n\n" + md(bw))
    notes = ["Note. Source: outputs/round_b/full/tables/divergence_long.csv, columns estimate, ci_lo, ci_hi (95% percentile intervals, "
             "actor-cluster bootstrap, B = 200 within project), rows with estimator E1 pooled, E5 pooled + out-in, capped, "
             "two-stage E2_n100, random slope, random slope logn. Out-in exists only in the E5 fit. "
             "Two-stage uses actors with 100 or more events only (199 of 797 in the pooled unit; 88, 42, 12, 57 in the projects, "
             "table 3.1 row active_ge100_events). In scikit-learn (32 actors) the volume-adjusted interval comes from a bootstrap in which "
             "41 of 200 resamples did not converge (rs_convergence). "
             "The CSV stacks both blocks (column block); block B rows carry prior edge only."]
    write("tab_gh_divergence", df, "Table: pooled estimate against actor-level estimates", notes, md_override=body)


# ---- table 3: labels -------------------------------------------------------------------
def _cell_label(crosstab, cell):
    names = {"platform_bot": "platform bot", "login_bot": "login-flagged bot", "core": "core role",
             "activity_tier": "activity tier", "effort_high": "review-heavy"}
    parts = [names[x.strip()] for x in crosstab.split(" x ")]
    vals = str(cell).split("|")
    return ", ".join(f"{p} = {v}" for p, v in zip(parts, vals))


def tab_gh_labels():
    d = div()
    sp = pd.read_csv(TAB / "sens_pooled.csv")
    sr = pd.read_csv(TAB / "sens_random_slopes.csv")
    sr_ = sr[(sr.estimator == "random_slope") & (sr.quantity == "mean") & (sr.stat == "prior_edge")]
    wt = pd.read_csv(WT, dtype={"tier": str})
    cx = pd.read_csv(CX)
    cx = cx[cx.stat == "prior_edge"]
    rows = []

    def add(unit, block, label, actors, events, p=None, rs=None, conv=None, note=""):
        r = {"unit": ULAB[unit], "block": block, "row": label, "actors": actors, "events": events,
             "pooled": "" if p is None else ci(*p), "random slope mean": "" if rs is None else ci(*rs),
             "random slope converged": "" if conv is None else ("yes" if conv else "no"), "note": note}
        r.update({"pooled_est": np.nan if p is None else p[0], "rs_est": np.nan if rs is None else rs[0]})
        rows.append(r)

    for u, lab in UNITS:
        e1 = drow(d, u, "E1 pooled", "prior_edge")
        rs = drow(d, u, "random slope", "prior_edge")
        add(u, "whole unit", "all actors", int(e1.n_actors), int(e1.n_events),
            (e1.estimate, e1.ci_lo, e1.ci_hi), (rs.estimate, rs.ci_lo, rs.ci_hi), True)
        p = sp[(sp.unit == u) & (sp.estimator == "pooled_E1") & (sp.stat == "prior_edge")].iloc[0]
        s = sr_[sr_.unit == u].iloc[0]
        add(u, "labels: bot flag", "without bot accounts", np.nan, np.nan, (p.nobots, np.nan, np.nan),
            (s.nobots, np.nan, np.nan), bool(s.nobots_converged), "point estimates only; no intervals exist")
        w = wt[wt.unit == u]
        for t in ("1", "2", "3"):
            e3 = drow(d, u, f"E3 activity_tier={t}", "prior_edge")
            wr = w[(w.tier == t)]
            if e3 is None:
                add(u, "labels: activity tier", TIER[t], np.nan, np.nan, None, None, None,
                    "not reported (scikit-learn: only tier 3 has an E3 row)")
                continue
            if len(wr):
                rsm = float(wr[wr.stat == "rs_mean:prior_edge"].value.iloc[0])
                cv = str(wr[(wr.estimator == "random_slope") & (wr.stat == "converged")].value.iloc[0]).lower() == "true"
                note = "" if cv else "random slope fit did not meet the stopping rule"
                pooled_wt = float(wr[wr.stat == "pooled_beta:prior_edge"].value.iloc[0])
                assert abs(pooled_wt - e3.estimate) < 1e-4
                add(u, "labels: activity tier", TIER[t], int(e3.n_actors), int(e3.n_events),
                    (e3.estimate, e3.ci_lo, e3.ci_hi), (rsm, np.nan, np.nan), cv, note)
            else:
                add(u, "labels: activity tier", TIER[t], int(e3.n_actors), int(e3.n_events),
                    (e3.estimate, e3.ci_lo, e3.ci_hi), None, None, "no within-tier random slope fit (not run for this project)")
        c = cx[cx.unit == u]
        for _, r in c.iterrows():
            ne = r.se_naive > 10
            lab_c = f"{r.crosstab}: {_cell_label(r.crosstab, r.cell)} (K = {str(r.K).replace(chr(59), chr(44))})"
            note = "best cross-tab, cells of 10 or more actors" if True else ""
            if ne:
                add(u, "labels: best cross-tab cell", lab_c, int(r.n_actors), int(r.n_events), None, None, None,
                    "not estimable (separated cell; fitted slope 10.51, naive SE 183)")
            elif pd.isna(r.boot_lo):
                add(u, "labels: best cross-tab cell", lab_c, int(r.n_actors), int(r.n_events),
                    (r.estimate, np.nan, np.nan), None, None, "10-19 actors: no interval, per frame 6.4")
            else:
                add(u, "labels: best cross-tab cell", lab_c, int(r.n_actors), int(r.n_events),
                    (r.estimate, r.boot_lo, r.boot_hi), None, None, "")
    df = pd.DataFrame(rows)
    df = df.drop(columns=["pooled_est", "rs_est"])
    for c in ("actors", "events"):
        df[c] = df[c].astype("Int64")
    body = ""
    for u, lab in UNITS:
        body += f"**{lab}**\n\n" + md(df[df.unit == lab].drop(columns=["unit"])) + "\n"
    notes = [
        "Note. Prior edge slope; intervals are 95% actor-bootstrap percentile intervals where they exist. Sources: whole unit and tier "
        "pooled values and intervals, divergence_long.csv (estimator E1 pooled, E3 activity_tier=k, random slope; columns estimate, ci_lo, "
        "ci_hi), checked against within_tier.csv (stat pooled_beta:prior_edge); within-tier random slope means, within_tier.csv "
        "(stat rs_mean:prior_edge; converged flag from stat converged; plain random slope, no intervals); without bot accounts, "
        "sens_pooled.csv (column nobots, estimator pooled_E1) and sens_random_slopes.csv (column nobots, estimator random_slope, "
        "quantity mean; converged from nobots_converged); cross-tab cells, crosstab_fits.csv (stat prior_edge; columns estimate, "
        "boot_lo, boot_hi), where each cross-tab is the best one (cells of 10 or more actors, plus the login-flagged bot cross-tab fitted by "
        "the merge rule) for each stable class count K per meta_crosstab_best.csv.",
        "Random slope means for cross-tab cells were not fitted and are left blank. Random slopes were not fitted within tiers for "
        "scikit-learn. The volume-adjusted random slope was not fitted within tiers or cross-tab cells.",
    ]
    write("tab_gh_labels", df, "Table: labeled groups against the whole-unit estimates (prior edge)", notes, md_override=body)


# ---- table 4: mixture ------------------------------------------------------------------
def tab_gh_mixture():
    mc = pd.read_csv(TAB / "mixture_classes.csv")
    mc = mc[(mc.version == "primary") & (mc.K >= 2) & (mc.stable.astype(str).str.lower() == "true")]
    bs = pd.read_csv(TAB / "mixture_boot_class_slopes.csv")
    rp = pd.read_csv(TAB / "mixture_boot_reproduction.csv")
    rows = []
    for u, lab in UNITS:
        for K in (2, 3, 4):
            c = mc[(mc.unit == u) & (mc.K == K)].sort_values("cls")
            if c.empty:
                continue
            share = float(rp[(rp.unit == u) & (rp.K == K)].share_ari_ge_080.iloc[0])
            for _, r in c.iterrows():
                def sl(stat):
                    b = bs[(bs.unit == u) & (bs.K == K) & (bs.cls == r.cls) & (bs.stat == stat)].iloc[0]
                    assert abs(b.full - r[stat]) < 1e-9
                    return ci(b.full, b.lo_all, b.hi_all)
                rows.append({
                    "unit": lab, "K": K, "class": f"class {int(r.cls)}", "accounts": int(r.actors),
                    "median events per account": r.median_events,
                    "event share": round(r.event_share, 2),
                    "bot accounts in class": int(r.any_bot_actors),
                    "share of class events from bot accounts": round(r.any_bot_event_share, 2),
                    "same, with manual-list accounts": round(r.any_bot_ext_event_share, 2),
                    "prior edge, class slope [95%, all resamples]": sl("prior_edge"),
                    "target age, class slope [95%, all resamples]": sl("target_age"),
                    "common slope: pull request": round(r.is_pr_common, 2),
                    "common slope: own target": round(r.own_target_common, 2),
                    "resamples reproducing the partition (of 200)": share,
                })
    df = pd.DataFrame(rows)
    notes = [
        "Note. Stable class counts K = 2 to 4 only (50-start rule, frame 6.2); scikit-learn has none. Sources: mixture_classes.csv "
        "(version primary, stable True; columns actors, median_events, event_share, any_bot_actors, any_bot_event_share, "
        "any_bot_ext_event_share, is_pr_common, own_target_common); class slopes and intervals, mixture_boot_class_slopes.csv "
        "(columns full, lo_all, hi_all; intervals over all 200 resamples, including resamples in which the partition does not reappear, "
        "so some are wide or span zero); reproduction share, mixture_boot_reproduction.csv (column share_ari_ge_080: share of resamples "
        "whose partition has adjusted Rand index 0.80 or more with the full-data partition). Class numbers are the fit's own labels "
        "and carry no order across K. Classes are summaries of the fitted mixture, not claims that discrete groups exist. "
        "Common slopes are shared by all classes in that fit. Accounts are counts only; bot share uses the frozen platform-label or login flag, "
        "the next column adds the two manual-list automation accounts (rust only).",
    ]
    write("tab_gh_mixture", df, "Table: latent classes at stable class counts", notes)


# ---- table 5: refit --------------------------------------------------------------------
def tab_gh_refit():
    rf = pd.read_csv(REFIT)
    sl = dict(STATS)
    sl["popularity_sq"] = "popularity squared"
    rows = []
    for u, lab in UNITS:
        for spec in ("E1", "E5"):
            for _, r in rf[(rf.unit == u) & (rf.spec == spec)].iterrows():
                flags = []
                if r.exceeds_half_width:
                    flags.append("shift exceeds half-width")
                if r.sign_change:
                    flags.append("sign change")
                rows.append({
                    "unit": lab, "specification": "pooled (E1)" if spec == "E1" else "pooled with out-in (E5)",
                    "coefficient": sl[r.stat], "plain": f"{r.plain:.3f}", "with random intercept per target": f"{r.random_intercept:.3f}",
                    "shift": f"{r["shift"]:.3f}", "bootstrap half-width": f"{r.boot_half_width:.3f}",
                    "shift / half-width": f"{r.shift_over_half_width:.2f}", "flags": "; ".join(flags),
                    "random intercept SD": f"{r.ri_sd:.2f}",
                    "variance not at maximum": "yes" if str(r.profile_not_max).lower() == "true" else "",
                })
    df = pd.DataFrame(rows)
    notes = [
        "Note. Source: outputs/refit_full/refit_criterion.csv (columns plain, random_intercept, shift, boot_half_width, "
        "shift_over_half_width, exceeds_half_width, sign_change, ri_sd, profile_not_max). Rule (frame 6.1): a coefficient is flagged if it "
        "changes sign or shifts by more than its actor-bootstrap interval half-width. The shift-over-half-width column is reported as "
        "an absolute ratio in the source. The coefficient estimates are those of the stratified model with a normal random intercept per target.",
        "The rust E5 fit is flagged variance not at maximum (profile_not_max): its integrated likelihood is higher at twice the fitted "
        "variance, so its random-intercept SD is below the maximum and its shifts are a lower bound in size. All five E1 fits and the other four "
        "E5 fits are not flagged. The model uses a diagonal approximation (coxme); in scikit-learn it understates the variance by about 12%.",
    ]
    write("tab_gh_refit", df, "Table: refit with a random intercept per target", notes)


def main():
    for f in (tab_gh_data, tab_gh_divergence, tab_gh_labels, tab_gh_mixture, tab_gh_refit):
        f()


if __name__ == "__main__":
    main()
