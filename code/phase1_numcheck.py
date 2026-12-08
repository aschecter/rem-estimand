"""
phase1_numcheck.py: work plan 1.3, the numerical check of the Phase 1 approximation.

Notation (appendix): event m, actor i(m), choice set S_m, covariates x_mb (p-vector),
actor slopes theta_i. Pooled conditional-logit pseudo-true value theta* solves
    sum_m [ xbar_m(theta_i(m)) - xbar_m(theta*) ] = 0,
where xbar_m(t) = sum_b p_mb(t) x_mb. This is the probability limit of the pooled MLE
given the realized choice sets (martingale LLN). E1 is computed exactly from this
equation, so no outcomes are simulated except in part C.

Compared with E1 (= theta*):
  exact   : integrated-information identity (Gauss-Legendre along the theta*->theta_i path)
  first   : I^{-1} sum_m Sigma_m(theta*) theta_i(m)        (the effective-sample weights)
  second  : first + 1/2 I^{-1} sum_m kappa3_m[delta_i, delta_i]   (non-collapsibility term)
  E2      : unweighted mean of theta_i over actors

Parts:
  A  synthetic grid: skewed and symmetric covariates, heterogeneity sd, slope-activity correlation
  B  real pytorch choice sets and real actor event counts (E1 specification, log scaling)
  C  outcome simulation: pooled MLE on full vs. sampled choice sets (does the sampled-set
     target equal the full-set target under heterogeneity?)

Usage: python phase1_numcheck.py            (writes outputs/phase1/)
"""
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs", "phase1")
SEED = 20261109


def softmax_u(u):
    u = u - u.max(1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(1, keepdims=True)


def probs(X, T):
    """X (M,J,p); T (M,p) per-event slopes or (p,) common slope."""
    if T.ndim == 1:
        return softmax_u(X @ T)
    return softmax_u(np.einsum("mjp,mp->mj", X, T))


def moments(X, P):
    xbar = np.einsum("mj,mjp->mp", P, X)
    C = X - xbar[:, None, :]
    S = np.einsum("mj,mja,mjb->mab", P, C, C)
    return xbar, C, S


def solve_pooled(X, Tev, tol=1e-12, iters=100):
    """Exact pooled pseudo-true value (no outcome noise)."""
    target = np.einsum("mj,mjp->p", probs(X, Tev), X)

    def F(t):                       # expected pooled log-likelihood (concave)
        u = X @ t; mx = u.max(1)
        return t @ target - (mx + np.log(np.exp(u - mx[:, None]).sum(1))).sum()

    th = np.zeros(X.shape[2]); f = F(th)
    for _ in range(iters):
        xbar, _, S = moments(X, probs(X, th))
        g = target - xbar.sum(0)
        step = np.linalg.solve(S.sum(0) + 1e-10 * np.eye(len(th)), g)
        a = 1.0
        while F(th + a * step) < f - 1e-12 and a > 1e-8:
            a /= 2
        th = th + a * step; f = F(th)
        if np.abs(a * step).max() < tol:
            break
    return th


def approximations(X, Tev, actor, th):
    P = probs(X, th)
    _, C, S = moments(X, P)
    I = S.sum(0)
    Iinv = np.linalg.inv(I)
    first = Iinv @ np.einsum("mab,mb->a", S, Tev)
    d = Tev - th
    cd = np.einsum("mja,ma->mj", C, d)
    k3 = np.einsum("mj,mja,mj->ma", P, C, cd ** 2)
    second = first + 0.5 * Iinv @ k3.sum(0)
    # exact identity: integrated covariance along the path theta* -> theta_i
    nodes, wts = np.polynomial.legendre.leggauss(16)
    nodes = 0.5 * (nodes + 1); wts = 0.5 * wts
    St = np.zeros_like(S)
    for t, w in zip(nodes, wts):
        _, _, Sx = moments(X, probs(X, th[None, :] + t * d))
        St += w * Sx
    exact = np.linalg.solve(St.sum(0), np.einsum("mab,mb->a", St, Tev))
    # actor weights (diagonal) and effective-sample summary
    # event weight on coefficient k: [I^{-1} Sigma_m]_kk
    Wd = pd.DataFrame(np.stack([S[:, :, k] @ Iinv[k] for k in range(len(th))], 1))
    Wd["actor"] = actor
    W = Wd.groupby("actor").sum()
    Itinv = np.linalg.inv(St.sum(0))
    We = pd.DataFrame(np.stack([St[:, :, k] @ Itinv[k] for k in range(len(th))], 1))
    We["actor"] = actor
    return dict(first=first, second=second, exact=exact, W=W, W_exact=We.groupby("actor").sum())


def actor_counts(rng, D, mu=3.0, sd=1.3, cap=3000):
    return np.clip(np.round(np.exp(rng.normal(mu, sd, D))).astype(int), 1, cap)


def synth_X(rng, M, J):
    x1 = np.log1p(rng.negative_binomial(0.5, 0.5 / (0.5 + 2.0), size=(M, J)))
    x2 = rng.normal(size=(M, J))
    X = np.stack([x1, x2], 2).astype(float)
    return (X - X.reshape(-1, 2).mean(0)) / X.reshape(-1, 2).std(0)


def draw_slopes(rng, n, base, sd, rho, act_col=0):
    """Actor slopes; slope act_col correlates rho with standardized log n_i."""
    D, p = len(n), len(base)
    z = rng.normal(size=(D, p))
    ln = np.log(n); ln = (ln - ln.mean()) / ln.std()
    z[:, act_col] = rho * ln + np.sqrt(1 - rho ** 2) * z[:, act_col]
    return base + sd * z


def summarize(tag, cell, X, n, theta, names):
    actor = np.repeat(np.arange(len(n)), n)
    Tev = theta[actor]
    th = solve_pooled(X, Tev)
    ap = approximations(X, Tev, actor, th)
    e2 = theta.mean(0)
    rows = []
    for k, nm in enumerate(names):
        w = ap["W"][k].sort_values(ascending=False)
        we = ap["W_exact"][k].sort_values(ascending=False)
        top = max(1, int(0.05 * len(w)))
        rows.append(dict(part=tag, **cell, stat=nm, E1=th[k], E2=e2[k], E1_minus_E2=th[k] - e2[k],
                         err_first=ap["first"][k] - th[k], err_second=ap["second"][k] - th[k],
                         err_exact=ap["exact"][k] - th[k],
                         top5pct_weight=w.iloc[:top].sum(), top5pct_weight_exact=we.iloc[:top].sum(),
                         corr_weights=float(np.corrcoef(ap["W"][k].values, ap["W_exact"][k].values)[0, 1]),
                         actors_for_50pct=int((w.cumsum() < 0.5).sum() + 1)))
    return rows


def part_A(rng):
    rows = []
    D, J = 500, 8
    n = actor_counts(rng, D)
    X = synth_X(rng, n.sum(), J)
    base = np.array([1.0, 0.5])
    for sd in (0.25, 0.5, 1.0, 2.0):
        for rho in (0.0, 0.6):
            theta = draw_slopes(rng, n, base, sd, rho)
            rows += summarize("A", dict(sd=sd, rho=rho, M=int(n.sum())), X, n, theta, ["x_skewed", "x_normal"])
    # failure-region probe: a few heavy, near-deterministic actors (bot-like)
    theta = draw_slopes(rng, n, base, 0.5, 0.0)
    heavy = np.argsort(n)[-10:]
    theta[heavy, 0] = base[0] + 4.0
    rows += summarize("A", dict(sd=0.5, rho=np.nan, M=int(n.sum()), note="10 heaviest actors +4 on x_skewed"),
                      X, n, theta, ["x_skewed", "x_normal"])
    return rows


def part_B(rng):
    root = os.path.join(HERE, "..", "outputs", "choice_api", "pytorch__pytorch")
    df = pd.read_parquet(os.path.join(root, "choice_rows.parquet")).sort_values(["event_id", "chosen"])
    names = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response"]
    x = pd.DataFrame({"prior_edge": np.log1p(df.prior_edge), "popularity": np.log1p(df.popularity),
                      "four_cycle": np.log1p(df.four_cycle), "target_age": np.log1p(df.target_age_days),
                      "response": np.log1p(df.response)})
    x = (x - x.mean()) / x.std()
    x["popularity_sq"] = x.popularity ** 2
    sizes = df.groupby("event_id").size()
    keep = sizes[sizes == 8].index
    df = df[df.event_id.isin(keep)]; x = x.loc[df.index, names]
    M = df.event_id.nunique()
    X = x.values.reshape(M, 8, len(names))
    ev_actor = df.groupby("event_id", sort=True).actor.first()
    codes, uniq = pd.factorize(ev_actor.values)
    order = np.argsort(codes, kind="stable")       # group events by actor
    X = X[order]; codes = codes[order]
    n = np.bincount(codes)
    base = np.array([0.9, 0.3, 0.1, 0.2, -1.5, 0.2])    # near the real pooled fit (stat_profile.md)
    rows = []
    for sd in (0.25, 0.5, 1.0):
        for rho in (0.0, 0.6):
            theta = draw_slopes(rng, n, base, sd, rho, act_col=0)
            rows += summarize("B", dict(sd=sd, rho=rho, M=int(M), actors=len(n)), X, n, theta, names)
    return rows


def clogit_fit(X, y, iters=50):
    th = np.zeros(X.shape[2])
    for _ in range(iters):
        P = probs(X, th)
        xbar, _, S = moments(X, P)
        g = (X[np.arange(len(y)), y] - xbar).sum(0)
        step = np.linalg.solve(S.sum(0), g)
        th += step
        if np.abs(step).max() < 1e-10:
            break
    return th


def part_C(rng):
    """Pooled MLE with full choice sets vs. uniformly sampled sets (chosen + 7), same outcomes."""
    rows = []
    D, Jfull, Js = 400, 40, 8
    n = actor_counts(rng, D, mu=4.0, sd=1.2, cap=4000)
    actor = np.repeat(np.arange(D), n); M = len(actor)
    X = synth_X(rng, M, Jfull)
    base = np.array([1.0, 0.5])
    for sd in (0.0, 1.0, 2.0):
        theta = draw_slopes(rng, n, base, sd, 0.6)
        Tev = theta[actor]
        P = probs(X, Tev)
        y = (P.cumsum(1) > rng.random((M, 1))).argmax(1)
        full = clogit_fit(X, y)
        # sampled sets: chosen + 7 others uniformly without replacement
        others = np.argsort(rng.random((M, Jfull)) + (np.arange(Jfull)[None, :] == y[:, None]) * 2, 1)[:, : Js - 1]
        idx = np.concatenate([y[:, None], others], 1)
        Xs = np.take_along_axis(X, idx[:, :, None], 1)
        samp = clogit_fit(Xs, np.zeros(M, int))
        e1_full = solve_pooled(X, Tev)
        for k, nm in enumerate(["x_skewed", "x_normal"]):
            rows.append(dict(part="C", sd=sd, rho=0.6, M=M, stat=nm, E1=e1_full[k], E2=theta.mean(0)[k],
                             mle_full=full[k], mle_sampled=samp[k], sampled_minus_full=samp[k] - full[k]))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    A = pd.DataFrame(part_A(rng)); print(f"A done {time.time()-t0:.0f}s", flush=True)
    B = pd.DataFrame(part_B(rng)); print(f"B done {time.time()-t0:.0f}s", flush=True)
    C = pd.DataFrame(part_C(rng)); print(f"C done {time.time()-t0:.0f}s", flush=True)
    AB = pd.concat([A, B], ignore_index=True)
    AB.to_csv(os.path.join(OUT, "approx_error.csv"), index=False)
    C.to_csv(os.path.join(OUT, "sampled_sets.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(AB.round(4).to_string()); print(C.round(4).to_string())


if __name__ == "__main__":
    main()
