"""
sim_estimators.py: work plan 2.2, one wrapper per estimator.

All take (X, y, actor, ...) with X (M, J, P), y (M,) chosen index, actor (M,)
in 0..D-1 grouped by actor, and return a dict of named estimates.

  pooled          pooled conditional logit                       -> E1
  interacted      pooled CL with statistic x w_i interactions    -> E5
  capped          events weighted min(1, c/n_i), c = 85th pct    -> E2 (cheap approximation)
  subgroup        pooled CL within each label group              -> E3
  random_slope    normal random-slope CL, diagonal (MCEM;
                  Data and Analysis/mrem_continuous.py choice side) -> E2
  random_slope_logn  random slopes with mean mu + gamma * z(log n_i)  -> E2 (G2 addition)
  two_stage       per-actor CL; unweighted and precision-weighted
                  means across actors                            -> E2 (fallback)
  mixture         K-class mixture CL, K = 1..4, multi-start EM   -> E4

Common slopes (opt-in, 2026-11-20): `mixture`, `random_slope` and `random_slope_logn`
take `common=[column indices]`. Those columns get one slope shared by every class
(mixture) or a fixed, non-random slope (random slopes); the other columns keep
class-specific / random slopes. With the default `common=None` every function runs
its original code path unchanged (round A reproducibility).

Round C options (opt-in, 2026-11-30): `random_slope_logn` takes `z` (a per-actor moderator in
place of std. log n_i), `par_tol`, `use_obj_stop` and `report_iters`. Their defaults run the
original code path unchanged.
"""
from __future__ import annotations
import os, sys
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
DA = os.path.join(HERE, "..", "..", "Data and Analysis")
if not os.path.isdir(DA):          # cluster bundle: shared estimator files sit next to this file
    DA = HERE


def _clogit(X, y, w=None, start=None, iters=100, ridge=0.0):
    """(Weighted) conditional logit by damped Newton. Returns beta, info, loglik."""
    M, J, P = X.shape
    w = np.ones(M) if w is None else w
    b = np.zeros(P) if start is None else start.copy()
    Xy = X[np.arange(M), y]

    def ll(b):
        u = X @ b
        return float(w @ (Xy @ b - logsumexp(u, 1))) - 0.5 * ridge * b @ b

    f = ll(b)
    for _ in range(iters):
        u = X @ b; u -= u.max(1, keepdims=True)
        p = np.exp(u); p /= p.sum(1, keepdims=True)
        xbar = (p[:, :, None] * X).sum(1)
        g = w @ (Xy - xbar) - ridge * b
        C = (X - xbar[:, None, :]).reshape(M * J, P)
        H = (C * (w[:, None] * p).reshape(-1, 1)).T @ C + ridge * np.eye(P)
        step = np.linalg.solve(H + 1e-9 * np.eye(P), g)
        a = 1.0
        while ll(b + a * step) < f - 1e-10 and a > 1e-6:
            a /= 2
        b = b + a * step; f = ll(b)
        if np.abs(a * step).max() < 1e-8:
            break
    return b, H, f


def pooled(X, y, actor, **_):
    b, _, _ = _clogit(X, y)
    return {"E1": b}


def interacted(X, y, actor, w_actor, **_):
    P = X.shape[2]
    Xa = np.concatenate([X, X * w_actor[actor][:, None, None]], 2)
    b, _, _ = _clogit(Xa, y)
    return {"E5_intercept": b[:P], "E5_slope_w": b[P:]}


def capped(X, y, actor, q=0.85, **_):
    n = np.bincount(actor)
    c = np.quantile(n[n > 0], q)
    b, _, _ = _clogit(X, y, w=np.minimum(1.0, c / n[actor]))
    return {"E2": b}


def subgroup(X, y, actor, label_actor, **_):
    out = {}
    lab = label_actor[actor]
    for g in np.unique(label_actor):
        s = lab == g
        out[f"E3_label{g}"] = _clogit(X[s], y[s])[0]
    return out


def two_stage(X, y, actor, min_events=100, ridge=1e-3, **_):
    """Per-actor fits for actors with >= min_events (small ridge for separation).

    Smoke null (2026-11-09): with min_events = 20 the unweighted mean is biased
    away from zero (prior_edge 1.24 vs 1.00; small-sample logit MLE bias); at 100
    it is within 0.06, but keeps 88 of 241 pytorch actors. So the unweighted mean
    targets E2 among actors with >= min_events (truth E2_n100), not E2.
    """
    D = actor.max() + 1
    bounds = np.searchsorted(actor, np.arange(D + 1))
    B, V = [], []
    for i in range(D):
        s, e = bounds[i], bounds[i + 1]
        if e - s < min_events:
            continue
        b, H, _ = _clogit(X[s:e], y[s:e], ridge=ridge)
        B.append(b); V.append(np.diag(np.linalg.pinv(H)))
    B, V = np.array(B), np.array(V)
    wts = 1 / np.maximum(V, 1e-8)
    return {"E2": B.mean(0), "E2_precision_weighted": (wts * B).sum(0) / wts.sum(0),
            "two_stage_actors": len(B), "two_stage_slope_var": B.var(0)}


def random_slope(X, y, actor, S=64, seed=0, max_iter=100, tol=1e-6, par_tol=1e-3, common=None, **_):
    """Diagonal normal random slopes, MCEM with per-actor importance sampling.

    Stops on the objective, or when no mean or SD moves by more than par_tol: the
    same rule as `random_slope_logn` (added 2026-11-12 after the pilot; ledger A018).
    common: optional column indices with a fixed (non-random) slope; see `_random_slope_fixed`.
    """
    if common is not None and len(common):
        return _random_slope_fixed(X, y, actor, common, S=S, seed=seed, max_iter=max_iter, tol=tol,
                                   par_tol=par_tol, logn=False)
    if DA not in sys.path:
        sys.path.insert(0, DA)
    import mrem_continuous as mcn
    M, J, P = X.shape
    D = actor.max() + 1
    bounds = np.searchsorted(actor, np.arange(D + 1))
    by_actor = []
    for i in range(D):
        s, e = bounds[i], bounds[i + 1]
        if e == s:
            by_actor.append(None); continue
        Xi = X[s:e].reshape(-1, P)
        off = np.arange(0, (e - s) * J + 1, J)
        by_actor.append((Xi, off, off[:-1] + y[s:e]))
    mu0 = pooled(X, y, actor)["E1"]
    rng = np.random.default_rng(seed)
    mu, sd, ll, _, _, ok = mcn._mcem_choice(by_actor, mu0.copy(), np.full(P, 0.3), S, rng, max_iter, tol,
                                            par_tol=par_tol)
    return {"E2": mu, "random_slope_sd": sd, "random_slope_converged": bool(ok)}


def _check_moderator(z, act, D):
    """Opt-in moderator for `random_slope_logn` (2026-11-30, ORM confirmation round C).

    Convention (the one diagnose_logn.py used for w): a length-D per-actor array, used AS GIVEN
    (no re-standardization, so a fit with base.w reproduces the diagnosis bit for bit). It must
    already be standardized over the actors with events (mean 0, SD 1 with ddof 0), because
    E2 = mu holds only for a moderator centred over those actors. sim_semisynth.Base.w is
    standardized over all actors of the base, and every base actor has events, so it qualifies.
    Raises ValueError otherwise.
    """
    z = np.asarray(z, dtype=float)
    if z.shape != (D,) or not np.all(np.isfinite(z)):
        raise ValueError(f"moderator z must be a finite array of length D = {D}; got shape {z.shape}")
    m, s = z[act].mean(), z[act].std()
    if abs(m) > 1e-8 or abs(s - 1.0) > 1e-6:
        raise ValueError(f"moderator z must be standardized over actors with events (mean {m:.3g}, sd {s:.6g})")
    return z.copy()


def random_slope_logn(X, y, actor, S=64, seed=0, max_iter=100, tol=1e-6, common=None, z=None,
                      par_tol=1e-3, use_obj_stop=True, report_iters=False, **_):
    """Random slopes whose mean depends on event volume (G2 addition, 2026-11-10).

    theta_i ~ N(mu + gamma * z_i, diag sd^2), z_i = standardized log n_i over actors
    with events. Fixes the informative-cluster-size lean of `random_slope`, where
    slopes correlated with n_i pull the common mean toward heavy actors. Because
    z is centred over actors, E2 = mean_i (mu + gamma z_i) = mu.
    A deliberate change of model form for this estimator (lessons log L10).
    common: optional column indices with a fixed (non-random) slope; see `_random_slope_fixed`.

    Opt-in options (2026-11-30, round C; the defaults run the original code path unchanged):
      z            per-actor moderator (length D) in place of std. log n_i; see `_check_moderator`
                   for the standardization it must satisfy. Works with `common`.
      par_tol      parameter-change stop (the original hard-codes 1e-3, the default here).
      use_obj_stop False disables the objective-change stop (diagnose_logn.py's long run).
                   Not available together with `common` (raises ValueError).
      report_iters True adds "random_slope_logn_iters" (MCEM iterations run) to the output.
    """
    if common is not None and len(common):
        if not use_obj_stop:
            raise ValueError("random_slope_logn: use_obj_stop=False is not implemented with `common`")
        out = _random_slope_fixed(X, y, actor, common, S=S, seed=seed, max_iter=max_iter, tol=tol,
                                  par_tol=par_tol, logn=True, z=z, report_iters=report_iters)
        return out
    if DA not in sys.path:
        sys.path.insert(0, DA)
    import mrem_continuous as mcn
    M, J, P = X.shape
    D = actor.max() + 1
    n = np.bincount(actor, minlength=D)
    bounds = np.searchsorted(actor, np.arange(D + 1))
    act = np.flatnonzero(n > 0)
    if z is None:
        z = np.zeros(D); ln = np.log(n[act]); z[act] = (ln - ln.mean()) / ln.std()
    else:
        z = _check_moderator(z, act, D)
    data = {}
    for i in act:
        s, e = bounds[i], bounds[i + 1]
        off = np.arange(0, (e - s) * J + 1, J)
        data[i] = (X[s:e].reshape(-1, P), off, off[:-1] + y[s:e])
    rng = np.random.default_rng(seed)
    T = {i: mcn._t_draws(rng, S, P) for i in act}
    mu = pooled(X, y, actor)["E1"].copy(); gam = np.zeros(P); sd = np.full(P, 0.3)
    modes = {i: mu.copy() for i in act}
    Z = np.column_stack([np.ones(len(act)), z[act]])
    prev, ok, total = -np.inf, False, np.nan
    n_it = 0
    for it in range(max_iter):
        n_it = it + 1
        means, sq, total = [], [], 0.0
        for i in act:
            Xi, off, ch = data[i]
            m_i = mu + gam * z[i]
            fd = lambda b: mcn._choice_ll(b, Xi, off, ch, derivs=True)
            modes[i], negH = mcn._mode(fd, modes[i], m_i, sd)
            B, logw, lml = mcn._is_draws(lambda Bs: mcn._choice_ll(Bs, Xi, off, ch), modes[i], negH, m_i, sd, T[i])
            wts = np.exp(logw - logsumexp(logw)); total += lml
            means.append(wts @ B); sq.append(wts @ B ** 2)
        means, sq = np.array(means), np.array(sq)
        coef = np.linalg.lstsq(Z, means, rcond=None)[0]           # (2, P): mu, gamma
        old = np.concatenate([mu, gam, sd])
        mu, gam = coef[0], coef[1]
        fit = Z @ coef
        sd = np.sqrt(np.maximum((sq - 2 * means * fit + fit ** 2).mean(0), 1e-8))
        # stop on the objective, or when parameters move < 1e-3 (MCEM noise keeps
        # the objective criterion from triggering; smoke 2026-11-10)
        if (use_obj_stop and abs(total - prev) < tol * max(1.0, abs(total))) or \
                np.abs(np.concatenate([mu, gam, sd]) - old).max() < par_tol:
            ok = True; break
        prev = total
    out = {"E2": mu, "random_slope_logn_gamma": gam, "random_slope_logn_sd": sd,
           "random_slope_logn_converged": ok}
    if report_iters:
        out["random_slope_logn_iters"] = n_it
    return out


def _mixture_em(X, y, actor, K, rng, iters=300, tol=1e-7, init="random"):
    M, J, P = X.shape
    D = actor.max() + 1
    Xy = X[np.arange(M), y]
    if K == 1:
        b, _, f = _clogit(X, y)
        return dict(beta=b[None], pi=np.ones(1), resp=np.ones((D, 1)), loglik=f)
    R = rng.dirichlet(np.ones(K), size=D)            # random soft start
    prev = -np.inf; betas = [None] * K
    for it in range(iters):
        pi = R.mean(0)
        # generalized EM: a few warm-started Newton steps per class per iteration
        betas = [_clogit(X, y, w=R[actor, k], start=betas[k], iters=4 if it else 25)[0] for k in range(K)]
        # per-event loglik under each class, summed to actors
        L = np.stack([Xy @ b - logsumexp(X @ b, 1) for b in betas], 1)
        La = np.zeros((D, K)); np.add.at(La, actor, L)
        La += np.log(np.maximum(pi, 1e-300))
        tot = logsumexp(La, 1)
        R = np.exp(La - tot[:, None])
        f = float(tot.sum())
        if f - prev < tol * abs(f):
            break
        prev = f
    return dict(beta=np.array(betas), pi=R.mean(0), resp=R, loglik=f)


def mixture(X, y, actor, Ks=(1, 2, 3, 4), starts=20, seed=0, common=None, **_):
    """common: optional column indices whose slope is shared by all classes; see `_mixture_common`."""
    if common is not None and len(common):
        return _mixture_common(X, y, actor, common, Ks=Ks, starts=starts, seed=seed)
    rng = np.random.default_rng(seed)
    D = actor.max() + 1
    M, J, P = X.shape
    out = {}
    for K in Ks:
        fits = [_mixture_em(X, y, actor, K, rng) for _ in range(1 if K == 1 else starts)]
        lls = np.array([f["loglik"] for f in fits])
        best = fits[int(lls.argmax())]
        n_par = K * P + (K - 1)
        # stability: ARI of every mode within 50 nats of the best against the best (frame §6.2)
        part = best["resp"].argmax(1)
        near = [f["resp"].argmax(1) for f, l in zip(fits, lls) if lls.max() - l < 50]
        ari_min = min(_ari(part, q) for q in near) if K > 1 else 1.0
        out[K] = dict(beta=best["beta"], pi=best["pi"], loglik=best["loglik"],
                      bic=-2 * best["loglik"] + n_par * np.log(D), partition=part,
                      n_near=len(near), ari_min_near=ari_min,
                      class_weighted_mean=(best["pi"][:, None] * best["beta"]).sum(0))
    return out


# ---------------------------------------------------------------------
# Common slopes (opt-in; 2026-11-20). Columns in `common` get one slope shared by
# all mixture classes, or a fixed (non-random) slope in the random-slope fits.
# ---------------------------------------------------------------------

def _split_cols(P, common):
    """(V, C): class-varying / random columns and common / fixed columns, as index arrays."""
    C = np.array(sorted({int(c) for c in common}), dtype=int)
    if len(C) == 0 or C.min() < 0 or C.max() >= P:
        raise ValueError(f"common columns {list(common)} out of range for P = {P}")
    V = np.array([j for j in range(P) if j not in set(C.tolist())], dtype=int)
    return V, C


def _clogit_common(X, y, W, betas, V, C, iters):
    """Joint damped Newton for K weighted conditional logits that share the slopes on columns C.

    Maximizes sum_k sum_m W[m, k] log p(y_m | b_k), with b_k[V] free per class and b_k[C] = gamma
    for every k. Parameters theta = (b_0[V], ..., b_{K-1}[V], gamma). The gradient and Hessian are
    assembled from the K per-class blocks: class blocks are [V, V]; the gamma block sums the
    classes' [C, C] blocks; the cross blocks are each class's [V, C] block. Same step, line search
    and stopping rule as `_clogit`. betas: (K, P) start, betas[:, C] taken from class 0.
    Returns betas (K, P) with betas[:, C] identical across classes, and the objective.
    """
    M, J, P = X.shape
    K = W.shape[1]; nV, nC = len(V), len(C); n = K * nV + nC
    Xy = X[np.arange(M), y]

    def unpack(th):
        B = np.empty((K, P))
        B[:, V] = th[:K * nV].reshape(K, nV); B[:, C] = th[K * nV:]
        return B

    def obj(B):
        return sum(float(W[:, k] @ (Xy @ B[k] - logsumexp(X @ B[k], 1))) for k in range(K))

    th = np.concatenate([np.asarray(betas)[:, V].ravel(), np.asarray(betas)[0, C]])
    B = unpack(th); f = obj(B)
    for _ in range(iters):
        g = np.zeros(n); H = np.zeros((n, n)); gc = K * nV
        for k in range(K):
            u = X @ B[k]; u -= u.max(1, keepdims=True)
            p = np.exp(u); p /= p.sum(1, keepdims=True)
            xbar = (p[:, :, None] * X).sum(1)
            gk = W[:, k] @ (Xy - xbar)
            Cm = (X - xbar[:, None, :]).reshape(M * J, P)
            Hk = (Cm * (W[:, k][:, None] * p).reshape(-1, 1)).T @ Cm
            s = slice(k * nV, (k + 1) * nV)
            g[s] = gk[V]; g[gc:] += gk[C]
            H[s, s] = Hk[np.ix_(V, V)]
            H[s, gc:] = Hk[np.ix_(V, C)]; H[gc:, s] = Hk[np.ix_(C, V)]
            H[gc:, gc:] += Hk[np.ix_(C, C)]
        step = np.linalg.solve(H + 1e-9 * np.eye(n), g)
        a = 1.0
        while obj(unpack(th + a * step)) < f - 1e-10 and a > 1e-6:
            a /= 2
        th = th + a * step; B = unpack(th); f = obj(B)
        if np.abs(a * step).max() < 1e-8:
            break
    return B, f


def _mixture_em_common(X, y, actor, K, rng, common, iters=300, tol=1e-7, start=None):
    """`_mixture_em` with the slopes on `common` shared by all classes (generalized EM).

    E-step as in `_mixture_em`. M-step: a few joint Newton steps (`_clogit_common`) on
    sum_k sum_m R[actor_m, k] log p(y_m | b_k), all class slopes and the common slopes together.
    start=None: random soft start (Dirichlet responsibilities, slopes from zero), as `_mixture_em`.
    start=(betas (K, P), pi): warm start, E-step first, as gh_fits' former `_em_from`.
    Returns beta (K, P) (common columns equal across classes), pi, resp, loglik, common.
    """
    M, J, P = X.shape
    D = actor.max() + 1
    V, C = _split_cols(P, common)
    Xy = X[np.arange(M), y]

    def estep(B, pi):
        L = np.stack([Xy @ b - logsumexp(X @ b, 1) for b in B], 1)
        La = np.zeros((D, K)); np.add.at(La, actor, L)
        La += np.log(np.maximum(pi, 1e-300))
        tot = logsumexp(La, 1)
        return np.exp(La - tot[:, None]), float(tot.sum())

    if K == 1:
        b, _, f = _clogit(X, y)
        return dict(beta=b[None], pi=np.ones(1), resp=np.ones((D, 1)), loglik=f, common=b[C].copy())
    prev = -np.inf
    if start is None:
        R = rng.dirichlet(np.ones(K), size=D)            # random soft start
        B = np.zeros((K, P))
        for it in range(iters):
            pi = R.mean(0)
            B, _ = _clogit_common(X, y, R[actor], B, V, C, iters=4 if it else 25)
            R, f = estep(B, pi)
            if f - prev < tol * abs(f):
                break
            prev = f
        pi = R.mean(0)
    else:
        B = np.array(start[0], dtype=float).copy(); pi = np.asarray(start[1], dtype=float).copy()
        B[:, C] = B[0, C]
        for it in range(iters):
            R, f = estep(B, pi)
            if f - prev < tol * abs(f):
                break
            prev = f
            pi = R.mean(0)
            B, _ = _clogit_common(X, y, R[actor], B, V, C, iters=4)
    return dict(beta=B, pi=pi, resp=R, loglik=f, common=B[0, C].copy())


def _mixture_common(X, y, actor, common, Ks=(1, 2, 3, 4), starts=20, seed=0):
    """`mixture` with common slopes. Same starts, stability rule and outputs, plus `common`
    (the shared slopes), `common_cols`, `varying_cols` and `n_par`. `beta` stays (K, P) with the
    common columns equal across classes, so `class_weighted_mean` is defined on every column
    (on a common column it equals the common slope).
    BIC parameter count: K * (P - |C|) class slopes + |C| common slopes + (K - 1) shares."""
    rng = np.random.default_rng(seed)
    D = actor.max() + 1
    M, J, P = X.shape
    V, C = _split_cols(P, common)
    out = {}
    for K in Ks:
        fits = [_mixture_em_common(X, y, actor, K, rng, C) for _ in range(1 if K == 1 else starts)]
        lls = np.array([f["loglik"] for f in fits])
        best = fits[int(lls.argmax())]
        n_par = K * len(V) + len(C) + (K - 1)
        part = best["resp"].argmax(1)
        near = [f["resp"].argmax(1) for f, l in zip(fits, lls) if lls.max() - l < 50]
        ari_min = min(_ari(part, q) for q in near) if K > 1 else 1.0
        out[K] = dict(beta=best["beta"], pi=best["pi"], loglik=best["loglik"],
                      bic=-2 * best["loglik"] + n_par * np.log(D), partition=part,
                      n_near=len(near), ari_min_near=ari_min,
                      class_weighted_mean=(best["pi"][:, None] * best["beta"]).sum(0),
                      common=best["common"], common_cols=C, varying_cols=V, n_par=n_par)
    return out


def _cll_off(b, Xi, o, off, ch, derivs=False):
    """mrem_continuous._choice_ll with a fixed per-row offset: utility = Xi @ b + o."""
    B = np.atleast_2d(b)
    eta = Xi @ B.T + o[:, None]                                     # (N, S)
    rep = np.diff(off)
    gmax = np.maximum.reduceat(eta, off[:-1], axis=0)
    e = np.exp(eta - np.repeat(gmax, rep, axis=0))
    den = np.add.reduceat(e, off[:-1], axis=0)
    ll = (eta[ch] - np.log(den) - gmax).sum(axis=0)
    if not derivs:
        return ll if b.ndim == 2 else ll[0]
    p = (e / np.repeat(den, rep, axis=0))[:, 0]
    xbar = np.add.reduceat(p[:, None] * Xi, off[:-1], axis=0)
    g = (Xi[ch] - xbar).sum(axis=0)
    xc = Xi - np.repeat(xbar, rep, axis=0)
    H = -(p[:, None] * xc).T @ xc
    return ll[0], g, H


def _fixed_q(delta, items):
    """Monte Carlo Q for the fixed slopes: sum_i sum_s w_is log p(y_i | theta_is, delta)."""
    tot = 0.0
    for XVi, XCi, off, ch, Bi, wi in items:
        tot += float(wi @ _cll_off(Bi, XVi, XCi @ delta, off, ch))
    return tot


def _random_slope_fixed(X, y, actor, common, S=64, seed=0, max_iter=100, tol=1e-6, par_tol=1e-3, logn=False,
                        z=None, report_iters=False):
    """Random slopes on the columns not in `common`, a fixed slope delta on the columns in `common`.

    theta_i[V] ~ N(m_i, diag sd^2) with m_i = mu (logn=False, as `random_slope`) or
    mu + gamma * z_i (logn=True, as `random_slope_logn`); utility = X_V theta_i + X_C delta.
    MCEM as in mrem_continuous._mcem_choice: per actor, Newton for the posterior mode in the
    V-subspace (X_C delta as an offset) and importance sampling with fixed t draws. M-step:
    mu, sd (and gamma) from the weighted draws as before; delta by one damped Newton step on
    Q(delta) = sum_i sum_s w_is log p(y_i | theta_is, delta) (generalized EM; Q is concave in
    delta). The gradient and Hessian of Q are accumulated in the importance-sampling pass, so
    the extra cost per iteration is the line-search check (usually one pass).
    Stops on the objective, or when no mean, SD, gamma or fixed slope moves by more than par_tol.
    Returns E2 (length P: mu on V, delta on C), sd / gamma (length |V|), fixed (delta), converged,
    random_cols, fixed_cols.
    z (opt-in, logn=True only; 2026-11-30): per-actor moderator in place of std. log n_i, under the
    convention of `_check_moderator`. report_iters (opt-in): add "<tag>_iters".
    """
    if z is not None and not logn:
        raise ValueError("_random_slope_fixed: a moderator z needs logn=True")
    if DA not in sys.path:
        sys.path.insert(0, DA)
    import mrem_continuous as mcn
    M, J, P = X.shape
    V, C = _split_cols(P, common)
    nV, nC = len(V), len(C)
    D = actor.max() + 1
    n = np.bincount(actor, minlength=D)
    bounds = np.searchsorted(actor, np.arange(D + 1))
    act = np.flatnonzero(n > 0)
    if z is not None:
        z = _check_moderator(z, act, D)
    else:
        z = np.zeros(D)
        if logn:
            ln = np.log(n[act]); z[act] = (ln - ln.mean()) / ln.std()
    data = {}
    for i in act:
        s, e = bounds[i], bounds[i + 1]
        off = np.arange(0, (e - s) * J + 1, J)
        Xi = X[s:e].reshape(-1, P)
        data[i] = (Xi[:, V], Xi[:, C], off, off[:-1] + y[s:e])
    rng = np.random.default_rng(seed)
    T = {i: mcn._t_draws(rng, S, nV) for i in act}
    b0 = pooled(X, y, actor)["E1"]
    mu, delta, sd, gam = b0[V].copy(), b0[C].copy(), np.full(nV, 0.3), np.zeros(nV)
    modes = {i: mu.copy() for i in act}
    Z = np.column_stack([np.ones(len(act)), z[act]])
    prev, ok, total = -np.inf, False, np.nan
    n_it = 0
    for it in range(max_iter):
        n_it = it + 1
        means, sq, items, total = [], [], [], 0.0
        g, Hn, q0 = np.zeros(nC), np.zeros((nC, nC)), 0.0
        for i in act:
            XVi, XCi, off, ch = data[i]
            o = XCi @ delta
            m_i = mu + gam * z[i]
            fd = lambda b: _cll_off(b, XVi, o, off, ch, derivs=True)
            modes[i], negH = mcn._mode(fd, modes[i], m_i, sd)
            cache = {}

            def fv(Bs):
                eta = XVi @ Bs.T + o[:, None]
                rep = np.diff(off)
                gmax = np.maximum.reduceat(eta, off[:-1], axis=0)
                ex = np.exp(eta - np.repeat(gmax, rep, axis=0))
                den = np.add.reduceat(ex, off[:-1], axis=0)
                cache["p"] = ex / np.repeat(den, rep, axis=0)        # (N, S) at the current delta
                cache["ll"] = (eta[ch] - np.log(den) - gmax).sum(axis=0)
                return cache["ll"]

            B, logw, lml = mcn._is_draws(fv, modes[i], negH, m_i, sd, T[i])
            w = np.exp(logw - logsumexp(logw)); total += lml
            means.append(w @ B); sq.append(w @ B ** 2)
            # gradient and (negative) Hessian of Q(delta) at the current delta, from this pass
            p = cache["p"]; pw = p @ w
            q0 += float(w @ cache["ll"])
            g += XCi[ch].sum(0) - XCi.T @ pw                       # w sums to 1
            xb = np.stack([np.add.reduceat(p * XCi[:, [c]], off[:-1], axis=0) for c in range(nC)], 2)
            Hn += (XCi * pw[:, None]).T @ XCi - np.einsum("nsc,nsd,s->cd", xb, xb, w)
            items.append((XVi, XCi, off, ch, B, w))
        means, sq = np.array(means), np.array(sq)
        old = np.concatenate([mu, gam, sd, delta])
        if logn:
            coef = np.linalg.lstsq(Z, means, rcond=None)[0]       # (2, nV): mu, gamma
            mu, gam = coef[0], coef[1]
            fit = Z @ coef
            sd = np.sqrt(np.maximum((sq - 2 * means * fit + fit ** 2).mean(0), 1e-8))
        else:
            mu = means.mean(0)
            sd = np.maximum(np.sqrt(np.maximum((sq - 2 * means * mu + mu ** 2).mean(0), 0.0)), 1e-4)
        step = np.linalg.solve(Hn + 1e-9 * np.eye(nC), g)
        a = 1.0
        while _fixed_q(delta + a * step, items) < q0 - 1e-10 and a > 1e-6:
            a /= 2
        delta = delta + a * step
        if abs(total - prev) < tol * max(1.0, abs(total)) or \
                np.abs(np.concatenate([mu, gam, sd, delta]) - old).max() < par_tol:
            ok = True; break
        prev = total
    E2 = np.empty(P); E2[V] = mu; E2[C] = delta
    tag = "random_slope_logn" if logn else "random_slope"
    out = {"E2": E2, f"{tag}_sd": sd, f"{tag}_converged": ok, f"{tag}_fixed": delta,
           "random_cols": V, "fixed_cols": C}
    if logn:
        out["random_slope_logn_gamma"] = gam
    if report_iters:
        out[f"{tag}_iters"] = n_it
    return out


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


ESTIMATORS = {"pooled": pooled, "interacted": interacted, "capped": capped, "subgroup": subgroup,
              "two_stage": two_stage, "random_slope": random_slope,
              "random_slope_logn": random_slope_logn, "mixture": mixture}
