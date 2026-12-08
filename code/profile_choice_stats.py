"""
profile_choice_stats.py: work plan 3.0 profiling for gate G3.

For one project's choice rows (build_choice_data_api.py) it builds both scalings
of the core statistics and reports, for each:
  - share of zeros and mean within-choice-set variance
  - pairwise correlations
  - whether the statistic is constant within sets for any metadata group
  - a pooled conditional-logit fit (identification check only; nothing is
    interpreted here)

Scalings (work plan 3.0, decision 1):
  log   : log(1 + count), then standardized (primary)
  butts : Butts (2008) / Quintane et al. (2014) shares, then standardized (robustness)

Usage:
  python profile_choice_stats.py OWNER/REPO [--tag _smoke]
"""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "outputs", "choice_api")
CORE = ["prior_edge", "popularity", "popularity_sq", "out_in", "four_cycle", "target_age", "response"]


def scaled(df, how):
    x = pd.DataFrame(index=df.index)
    sq = None
    if how == "log":
        x["prior_edge"] = np.log1p(df.prior_edge)
        x["popularity"] = np.log1p(df.popularity)
        x["out_in"] = np.log1p(df.actor_activity) * np.log1p(df.popularity)
        x["four_cycle"] = np.log1p(df.four_cycle)
    else:
        act = df.actor_activity.replace(0, np.nan)
        tot = df.n_total.replace(0, np.nan)
        x["prior_edge"] = (df.prior_edge / act).fillna(0)
        x["popularity"] = (df.popularity / tot).fillna(0)
        x["out_in"] = (df.actor_activity * df.popularity / tot**2).fillna(0)
        x["four_cycle"] = (df.four_cycle / (act * df.popularity.replace(0, np.nan))).fillna(0)
        sq = x["popularity"] ** 2          # G3: square the raw share, then standardize
    x["target_age"] = np.log1p(df.target_age_days)
    x["response"] = np.log1p(df.response)
    x["popularity_sq"] = sq if sq is not None else 0.0
    x = (x - x.mean()) / x.std().replace(0, 1)
    if sq is None:                         # log scaling: square of the standardized term
        x["popularity_sq"] = x.popularity ** 2
    return x[CORE]


def clogit(X, y, g, iters=50):
    """Pooled conditional logit by Newton-Raphson. g: integer group ids, sorted."""
    beta = np.zeros(X.shape[1])
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    for _ in range(iters):
        u = X @ beta
        u -= np.maximum.reduceat(u, starts)[np.searchsorted(starts, np.arange(len(u)), side="right") - 1]
        e = np.exp(u)
        den = np.add.reduceat(e, starts)
        idx = np.searchsorted(starts, np.arange(len(u)), side="right") - 1
        p = e / den[idx]
        xbar = np.add.reduceat(p[:, None] * X, starts)
        grad = (X[y == 1] - xbar).sum(0)
        H = np.zeros((X.shape[1], X.shape[1]))
        for s, t in zip(starts, np.r_[starts[1:], len(u)]):
            d = X[s:t] - xbar[np.searchsorted(starts, s)]
            H += (p[s:t, None] * d).T @ d
        step = np.linalg.solve(H, grad)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return beta, se, np.linalg.cond(H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--tag", default="")
    ap.add_argument("--history", choices=["all", "human"], default="all",
                    help="human: target-side counts without bot actions (*_h columns)")
    a = ap.parse_args()
    d = os.path.join(ROOT, a.repo.replace("/", "__") + a.tag)
    df = pd.read_parquet(os.path.join(d, "choice_rows.parquet")).sort_values(["event_id", "chosen"])
    meta = pd.read_csv(os.path.join(d, "actor_meta.csv")).set_index("actor")
    if a.history == "human":
        for c in ("popularity", "n_total", "four_cycle", "response"):
            df[c] = df[c + "_h"]
    lines = [f"# Statistic profile: {a.repo} (history: {a.history})", "",
             f"{df.event_id.nunique():,} choice events, {len(df):,} rows, {df.actor.nunique()} choosers", ""]
    for how in ("log", "butts"):
        x = scaled(df, how)
        lines += [f"## Scaling: {how}", "", "| statistic | share zero (raw) | mean within-set var |", "|---|---|---|"]
        raw = {"prior_edge": df.prior_edge, "popularity": df.popularity, "popularity_sq": df.popularity,
               "out_in": df.popularity * df.actor_activity, "four_cycle": df.four_cycle,
               "target_age": df.target_age_days, "response": df.response}
        for c in CORE:
            wv = x[c].groupby(df.event_id).var().mean()
            lines.append(f"| {c} | {(raw[c] == 0).mean():.3f} | {wv:.3f} |")
        lines += ["", "Correlations:", "", x.corr().round(2).to_markdown(), ""]
        # constant-within-set check by metadata group
        flags = []
        for lab in ("platform_bot", "login_bot", "any_bot", "core", "activity_tier", "effort_high"):
            if lab not in meta:
                continue
            grp = df.actor.map(meta[lab])
            for val in sorted(grp.dropna().unique()):
                sub = x[grp == val]
                wv = sub.groupby(df.event_id[grp == val]).var().mean()
                dead = [c for c in CORE if not (wv[c] > 1e-10)]
                if dead:
                    flags.append(f"{lab}={val}: no within-set variation in {', '.join(dead)}")
        lines += ["Separation check: " + ("; ".join(flags) if flags else "every statistic varies within sets in every metadata group"), ""]
        g = pd.factorize(df.event_id)[0]
        try:
            b, se, cond = clogit(x.values, df.chosen.values, g)
            lines += ["Pooled conditional logit (identification check, not for interpretation):", "",
                      "| statistic | beta | se |", "|---|---|---|"]
            lines += [f"| {c} | {bi:.3f} | {si:.3f} |" for c, bi, si in zip(CORE, b, se)]
            lines += ["", f"Information-matrix condition number: {cond:.1f}", ""]
        except np.linalg.LinAlgError as e:
            lines += [f"Pooled fit failed: {e}", ""]
    out = os.path.join(d, "stat_profile.md" if a.history == "all" else "stat_profile_human_history.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
