"""
mrem_continuous.py

Continuous-heterogeneity comparator for the MREM ("degrees" in frame
section 8.2, F1): actors share one response function and differ around it
continuously.

  initiation: lambda_i(t) = u_i * exp(gamma + alpha_i' z_i(t)),
              alpha_i ~ N(mu_alpha, diag sd_alpha^2), u_i ~ Gamma(theta, theta)
  choice:     conditional logit with beta_i ~ N(mu_beta, diag sd_beta^2)

Estimation is Monte Carlo EM with adaptive importance sampling. For each
actor, draws come from a multivariate-t proposal centred on that actor's
posterior mode with the inverse Hessian as scale. Plain draws from the
population distribution fail for heavy-tailed activity data, where an
editor with thousands of events has a posterior far narrower than the
population spread. The frailty is integrated analytically given alpha_i.
The two sides share no parameters and are fit separately.

Held-out scoring weights each actor's posterior draws (from the training
fit) and integrates the frailty over its training posterior given each
draw, mirroring mrem_intensity.heldout_loglik_per_actor.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.optimize as so
from scipy.special import gammaln, digamma, logsumexp

import mrem_core as mc
from mrem_intensity import IntensityData, LOG_THETA_BOUNDS

NU = 5.0               # proposal degrees of freedom
INFLATE = 1.2          # proposal scale inflation


# ---------------------------------------------------------------------
# Per-actor data
# ---------------------------------------------------------------------

def _choice_by_actor(choice: mc.CondLogitData) -> list:
    """Per actor: (X rows, local offsets, local chosen index) or None."""
    out = [None] * choice.D
    sizes = np.diff(choice.offsets)
    for i in range(choice.D):
        gs = np.flatnonzero(choice.group_dev == i)
        if len(gs) == 0:
            continue
        rows = np.concatenate([np.arange(choice.offsets[g], choice.offsets[g + 1]) for g in gs])
        off = np.concatenate([[0], np.cumsum(sizes[gs])])
        out[i] = (choice.X[rows], off, off[:-1] + (choice.chosen_idx[gs] - choice.offsets[gs]))
    return out


def _init_by_actor(data: IntensityData) -> list:
    order = np.argsort(data.actor, kind="mergesort")
    bounds = np.searchsorted(data.actor[order], np.arange(data.D + 1))
    return [(data.X[order[s:e]], data.dt[order[s:e]], data.y[order[s:e]])
            for s, e in zip(bounds[:-1], bounds[1:])]


# ---------------------------------------------------------------------
# Per-actor log-likelihoods: value, gradient, Hessian
# ---------------------------------------------------------------------

def _choice_ll(b, Xi, off, ch, derivs=False):
    """b: (P,) or (S, P). Returns ll (and grad, Hessian for a single b)."""
    B = np.atleast_2d(b)
    eta = Xi @ B.T                                                  # (N, S)
    gmax = np.maximum.reduceat(eta, off[:-1], axis=0)
    e = np.exp(eta - np.repeat(gmax, np.diff(off), axis=0))
    den = np.add.reduceat(e, off[:-1], axis=0)
    ll = (eta[ch] - np.log(den) - gmax).sum(axis=0)
    if not derivs:
        return ll if b.ndim == 2 else ll[0]
    p = (e / np.repeat(den, np.diff(off), axis=0))[:, 0]
    xbar = np.add.reduceat(p[:, None] * Xi, off[:-1], axis=0)
    g = (Xi[ch] - xbar).sum(axis=0)
    xc = Xi - np.repeat(xbar, np.diff(off), axis=0)
    H = -(p[:, None] * xc).T @ xc
    return ll[0], g, H


def _init_ll(a, Xi, dt, y, gamma, theta, frailty, derivs=False):
    A = np.atleast_2d(a)
    eta = np.minimum(gamma + Xi @ A.T, 700.0)       # clip both terms (see mrem_intensity.ETA_CAP)
    mu = dt[:, None] * np.exp(eta)
    ev, lam, n = (y[:, None] * eta).sum(0), mu.sum(0), y.sum()
    if frailty:
        ll = ev + gammaln(theta + n) - gammaln(theta) + theta * np.log(theta) - (theta + n) * np.log(theta + lam)
    else:
        ll = ev - lam
    if not derivs:
        return ll if a.ndim == 2 else ll[0]
    mu, lam = mu[:, 0], lam[0]
    c = (theta + n) / (theta + lam) if frailty else 1.0
    s = Xi.T @ mu
    g = Xi.T @ y - c * s
    H = -c * (mu[:, None] * Xi).T @ Xi
    if frailty:
        H += (theta + n) / (theta + lam) ** 2 * np.outer(s, s)
    return ll[0], g, H


def _log_normal(B, mu, sd):
    return (-0.5 * (((B - mu) / sd) ** 2).sum(1) - np.log(sd).sum()
            - 0.5 * len(mu) * np.log(2 * np.pi))


def _mode(f_derivs, start, mu, sd, iters=50):
    """Newton for the actor's posterior mode under prior N(mu, sd^2)."""
    b = start.copy()
    prec = 1.0 / sd ** 2
    for _ in range(iters):
        _, g, H = f_derivs(b)
        g = g - prec * (b - mu)
        H = H - np.diag(prec)
        step = np.linalg.solve(H, g)
        b_new = b - step
        # backtrack if the step overshoots
        cur = f_derivs(b)[0] - 0.5 * (prec * (b - mu) ** 2).sum()
        t = 1.0
        while t > 1e-4:
            cand = b - t * step
            if f_derivs(cand)[0] - 0.5 * (prec * (cand - mu) ** 2).sum() >= cur - 1e-10:
                b_new = cand
                break
            t *= 0.5
        if np.max(np.abs(b_new - b)) < 1e-8:
            b = b_new
            break
        b = b_new
    _, _, H = f_derivs(b)
    return b, -(H - np.diag(prec))


def _is_draws(f_vec, mode, negH, mu, sd, T):
    """Importance sampling around the mode with a multivariate-t proposal.
    T: (S, P) fixed standard-t draws. Returns draws, log weights, log
    marginal-likelihood estimate."""
    P = len(mode)
    cov = INFLATE ** 2 * np.linalg.inv(negH)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(P))
    B = mode + T @ L.T
    z = np.linalg.solve(L, (B - mode).T).T
    logq = (gammaln((NU + P) / 2) - gammaln(NU / 2) - 0.5 * P * np.log(NU * np.pi)
            - np.log(np.diag(L)).sum() - 0.5 * (NU + P) * np.log1p((z ** 2).sum(1) / NU))
    logw = f_vec(B) + _log_normal(B, mu, sd) - logq
    return B, logw, float(logsumexp(logw) - np.log(len(logw)))


def _t_draws(rng, S, P):
    return rng.standard_normal((S, P)) / np.sqrt(rng.chisquare(NU, (S, 1)) / NU)


# ---------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------

@dataclass
class ContinuousFit:
    frailty: bool
    gamma: float
    mu_alpha: np.ndarray
    sd_alpha: np.ndarray
    theta: Optional[float]
    mu_beta: Optional[np.ndarray]
    sd_beta: Optional[np.ndarray]
    loglik_init: float
    loglik_choice: float
    converged: bool
    S: int
    # per-actor posterior draws and normalized weights from the training fit
    alpha_draws: list = field(default_factory=list, repr=False)
    alpha_w: list = field(default_factory=list, repr=False)
    beta_draws: list = field(default_factory=list, repr=False)
    beta_w: list = field(default_factory=list, repr=False)

    @property
    def obs_loglik(self) -> float:
        return self.loglik_init + self.loglik_choice

    @property
    def n_params(self) -> int:
        P_c = 0 if self.mu_beta is None else 2 * len(self.mu_beta)
        return 1 + 2 * len(self.mu_alpha) + int(self.frailty) + P_c


def _mcem_choice(by_actor, mu, sd, S, rng, max_iter, tol, par_tol=None):
    # par_tol (opt-in; the default None keeps the objective-only stop): also stop when no
    # mean or SD moves by more than par_tol in one iteration. Monte Carlo noise can keep
    # the objective criterion from triggering (ORM pilot, 2026-11-12; ORM ledger A018).
    P = len(mu)
    T = [_t_draws(rng, S, P) for _ in by_actor]
    modes = [mu.copy() for _ in by_actor]
    prev = -np.inf
    for it in range(max_iter):
        draws, ws, total = [], [], 0.0
        for i, dat in enumerate(by_actor):
            if dat is None:
                draws.append(None); ws.append(None)
                continue
            Xi, off, ch = dat
            fd = lambda b: _choice_ll(b, Xi, off, ch, derivs=True)
            modes[i], negH = _mode(fd, modes[i], mu, sd)
            B, logw, lml = _is_draws(lambda Bs: _choice_ll(Bs, Xi, off, ch), modes[i], negH, mu, sd, T[i])
            draws.append(B); ws.append(np.exp(logw - logsumexp(logw))); total += lml
        act = [i for i, d in enumerate(draws) if d is not None]
        old = np.concatenate([mu, sd])
        mu = np.mean([ws[i] @ draws[i] for i in act], axis=0)
        sd = np.sqrt(np.mean([ws[i] @ (draws[i] - mu) ** 2 for i in act], axis=0))
        sd = np.maximum(sd, 1e-4)
        if abs(total - prev) < tol * max(1.0, abs(total)) or \
                (par_tol is not None and np.abs(np.concatenate([mu, sd]) - old).max() < par_tol):
            return mu, sd, total, draws, ws, True
        prev = total
    return mu, sd, total, draws, ws, False


def _mcem_init(by_actor, gamma, theta, mu, sd, frailty, S, rng, max_iter, tol):
    P = len(mu)
    T = [_t_draws(rng, S, P) for _ in by_actor]
    modes = [mu.copy() for _ in by_actor]
    n = np.array([y.sum() for _, _, y in by_actor])
    prev = -np.inf
    for it in range(max_iter):
        draws, ws, total = [], [], 0.0
        for i, (Xi, dt, y) in enumerate(by_actor):
            if len(dt) == 0:
                draws.append(np.tile(mu, (S, 1))); ws.append(np.full(S, 1.0 / S))
                continue
            fd = lambda a: _init_ll(a, Xi, dt, y, gamma, theta, frailty, derivs=True)
            modes[i], negH = _mode(fd, modes[i], mu, sd)
            B, logw, lml = _is_draws(lambda As: _init_ll(As, Xi, dt, y, gamma, theta, frailty),
                                     modes[i], negH, mu, sd, T[i])
            draws.append(B); ws.append(np.exp(logw - logsumexp(logw))); total += lml
        act = [i for i, (_, dt, _) in enumerate(by_actor) if len(dt)]   # no exposure: no information
        mu = np.mean([ws[i] @ draws[i] for i in act], axis=0)
        sd = np.maximum(np.sqrt(np.mean([ws[i] @ (draws[i] - mu) ** 2 for i in act], axis=0)), 1e-4)
        # gamma, theta: maximize the weighted complete-data log-lik given the draws
        Ab = np.array([(dt[:, None] * np.exp(np.minimum(Xi @ B.T, 700.0))).sum(0)
                       if len(dt) else np.zeros(S) for (Xi, dt, _), B in zip(by_actor, draws)])
        Bb = np.array([(y[:, None] * np.minimum(Xi @ B.T, 700.0)).sum(0) if len(dt) else np.zeros(S)
                       for (Xi, dt, y), B in zip(by_actor, draws)])
        W = np.array(ws)

        def negq(x):
            g = x[0]
            lam = np.exp(g) * Ab
            if frailty:
                th = np.exp(x[1])
                ll = (g * n[:, None] + Bb + gammaln(th + n)[:, None] - gammaln(th)
                      + th * np.log(th) - (th + n)[:, None] * np.log(th + lam))
                c = (th + n)[:, None] / (th + lam)
                dg = n[:, None] - c * lam
                dt_ = (digamma(th + n)[:, None] - digamma(th) + np.log(th) + 1.0
                       - np.log(th + lam) - c)
                return -np.sum(W * ll), -np.array([np.sum(W * dg), np.sum(W * dt_) * th])
            ll = g * n[:, None] + Bb - lam
            return -np.sum(W * ll), -np.array([np.sum(W * (n[:, None] - lam))])

        x0 = [gamma] + ([np.log(theta)] if frailty else [])
        bnds = [(None, None)] + ([LOG_THETA_BOUNDS] if frailty else [])
        x = so.minimize(negq, x0, jac=True, method="L-BFGS-B", bounds=bnds).x
        gamma = x[0]
        theta = float(np.exp(x[1])) if frailty else None
        if abs(total - prev) < tol * max(1.0, abs(total)):
            return gamma, theta, mu, sd, total, draws, ws, True
        prev = total
    return gamma, theta, mu, sd, total, draws, ws, False


def fit_continuous(choice: Optional[mc.CondLogitData], idata: IntensityData,
                   frailty: bool = True, S: int = 64, seed: int = 0,
                   start_init: Optional[np.ndarray] = None,
                   start_beta: Optional[np.ndarray] = None,
                   max_iter: int = 200, tol: float = 1e-7, R: Optional[int] = None) -> ContinuousFit:
    """MCEM fit. start_init: pooled (gamma, alphas[, log theta]);
    start_beta: pooled betas. R is accepted as an alias for S."""
    S = R or S
    rng = np.random.default_rng(seed)
    P = idata.P
    s = np.zeros(P + 2) if start_init is None else np.asarray(start_init, float)
    theta0 = float(np.exp(s[P + 1])) if frailty else None
    g, th, mu_a, sd_a, ll_i, a_draws, a_w, ok_i = _mcem_init(
        _init_by_actor(idata), s[0], theta0, s[1:P + 1].copy(), np.full(P, 0.3),
        frailty, S, rng, max_iter, tol)
    mu_b = sd_b = None
    ll_c, b_draws, b_w, ok_c = 0.0, [], [], True
    if choice is not None:
        b0 = np.zeros(choice.P) if start_beta is None else np.asarray(start_beta, float)
        mu_b, sd_b, ll_c, b_draws, b_w, ok_c = _mcem_choice(
            _choice_by_actor(choice), b0.copy(), np.full(choice.P, 0.3), S, rng, max_iter, tol)
    return ContinuousFit(frailty=frailty, gamma=float(g), mu_alpha=mu_a, sd_alpha=sd_a,
                         theta=th, mu_beta=mu_b, sd_beta=sd_b, loglik_init=ll_i,
                         loglik_choice=ll_c, converged=bool(ok_i and ok_c), S=S,
                         alpha_draws=a_draws, alpha_w=a_w, beta_draws=b_draws, beta_w=b_w)


def heldout_loglik_per_actor_continuous(fit: ContinuousFit, train_idata: IntensityData,
                                        test_idata: IntensityData,
                                        train_choice: Optional[mc.CondLogitData] = None,
                                        test_choice: Optional[mc.CondLogitData] = None) -> np.ndarray:
    """(D,) predictive log-likelihood of each actor's test-window data,
    using the posterior draws stored by the training fit."""
    D = train_idata.D
    tr, te = _init_by_actor(train_idata), _init_by_actor(test_idata)
    out = np.zeros(D)
    th = fit.theta
    for i in range(D):
        B, w = fit.alpha_draws[i], fit.alpha_w[i]
        (Xt, dtt, yt), (Xe, dte, ye) = tr[i], te[i]
        if len(dte) == 0:
            continue
        lam_tr = (dtt[:, None] * np.exp(np.minimum(fit.gamma + Xt @ B.T, 700.0))).sum(0) if len(dtt) else np.zeros(len(w))
        eta_te = np.minimum(fit.gamma + Xe @ B.T, 700.0)
        ev_te = (ye[:, None] * eta_te).sum(0)
        lam_te = (dte[:, None] * np.exp(eta_te)).sum(0)
        if fit.frailty:
            a, b = th + yt.sum(), th + lam_tr
            n_te = ye.sum()
            ll = ev_te + gammaln(a + n_te) - gammaln(a) + a * np.log(b) - (a + n_te) * np.log(b + lam_te)
        else:
            ll = ev_te - lam_te
        out[i] = logsumexp(np.log(np.maximum(w, 1e-300)) + ll)
    if test_choice is not None and fit.mu_beta is not None:
        te_c = _choice_by_actor(test_choice)
        for i in range(D):
            if te_c[i] is None:
                continue
            Xi, off, ch = te_c[i]
            if fit.beta_draws[i] is None:          # no training choices: prior draws
                rng = np.random.default_rng(i)
                B = fit.mu_beta + fit.sd_beta * rng.standard_normal((fit.S, len(fit.mu_beta)))
                w = np.full(fit.S, 1.0 / fit.S)
            else:
                B, w = fit.beta_draws[i], fit.beta_w[i]
            out[i] += logsumexp(np.log(np.maximum(w, 1e-300)) + _choice_ll(B, Xi, off, ch))
    return out
