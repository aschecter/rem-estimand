"""
mrem_intensity.py

Actor-intensity initiation model for the MREM. Replaces the focal-actor
conditional logit on the initiation side; the choice side is unchanged
(mrem_core conditional logit).

Each actor i in latent class k has event intensity

    lambda_i(t) = u_i * exp(gamma_k + alpha_k' z_i(t)),

where z_i(t) are statistics of the actor's own history (by default
log1p of prior total events and log1p of events in the previous 7 days),
gamma_k is the class baseline log-rate, and u_i is an optional gamma
frailty with mean 1 and class-specific shape theta_k.

z_i(t) is constant between the actor's own events and the times those
events leave the recency window, so the log-likelihood is a sum over
intervals (piecewise-exponential form). With eta = gamma + alpha'z and
Lambda_i = sum_s dt_s exp(eta_s):

    no frailty:  l_i = sum_m eta_i(t_m) - Lambda_i
    frailty:     l_i = sum_m eta_i(t_m) + lgamma(theta + n_i) - lgamma(theta)
                       + theta log theta - (theta + n_i) log(theta + Lambda_i)

Each actor's likelihood depends only on its own class, so EM separates by
actor as in mrem_core, and gamma_k is identified. In the focal-actor
conditional logit a class intercept cancels from every risk set, so rate
differences between classes are absorbed into the slopes on activity
statistics (see sim_rate_heterogeneity.py).

The frailty absorbs continuous rate differences within a class, which
would otherwise also load onto the activity statistics (heterogeneity
mistaken for state dependence).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.optimize as so
from scipy.special import gammaln, digamma

import mrem_core as mc

LOG_THETA_BOUNDS = (np.log(1e-2), np.log(1e4))
# Log-rates are clipped here in BOTH the event term and the exposure term.
# Clipping only the exposure (as an earlier version did, at 50) creates a fake
# optimum as eta grows without bound under frailty, where the exposure
# penalty enters through a log; a nearly empty class could run off to it.
ETA_CAP = 700.0


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

@dataclass
class IntensityData:
    """Piecewise-constant exposure intervals for the initiation side."""
    X: np.ndarray          # (S, P) history statistics per interval
    dt: np.ndarray         # (S,) interval length
    y: np.ndarray          # (S,) 1 if an actor event ends the interval
    actor: np.ndarray      # (S,) actor index 0..D-1
    n_events: np.ndarray   # (D,) modeled events per actor
    exposure: np.ndarray   # (D,) total time at risk per actor
    n_actors: int
    predictor_names: list[str]
    center: np.ndarray     # (P,) standardization constants (0 if raw)
    scale: np.ndarray      # (P,) (1 if raw)

    @property
    def D(self) -> int: return self.n_actors
    @property
    def P(self) -> int: return self.X.shape[1]


def build_intensity_data(event_times, event_actors, n_actors: int,
                         t_end, entry=0.0,
                         recent_window: float = 7.0,
                         standardize: bool = True,
                         history_before_entry: bool = False,
                         center: Optional[np.ndarray] = None,
                         scale: Optional[np.ndarray] = None) -> IntensityData:
    """Build exposure intervals from an event log.

    Args:
      event_times: event times (days, or any unit consistent with t_end
                   and recent_window)
      event_actors: actor index 0..n_actors-1 for each event
      t_end: scalar or (n_actors,) end of each actor's observation (e.g.
             exit censoring). Events after it are ignored.
      entry: scalar or (n_actors,) time each actor enters the risk set.
             If an actor's entry is not before its first event, the first
             event is treated as the entry: it counts toward history but
             is not modeled as an outcome.
      standardize: center and scale each statistic by its exposure-
             weighted mean and SD. Use False to keep coefficients on the
             log1p scale (e.g. for simulation checks).
      history_before_entry: if True, events at or before entry count
             toward history only (burn-in), the risk period starts at
             entry, and the first-event rule above does not apply.
      center, scale: frozen standardization constants (e.g. from a
             training window) used instead of recomputing them here.

    Statistics on (left, right]: log1p(# own events at or before left) and
    log1p(# own events in (left - recent_window, left]).
    """
    event_times = np.asarray(event_times, dtype=float)
    event_actors = np.asarray(event_actors, dtype=int)
    entry = np.broadcast_to(np.asarray(entry, dtype=float), (n_actors,))
    t_end = np.broadcast_to(np.asarray(t_end, dtype=float), (n_actors,))
    Xs, dts, ys, acts = [], [], [], []
    for i in range(n_actors):
        ev = np.sort(event_times[event_actors == i])
        te = t_end[i]
        if history_before_entry:
            start, outcome = entry[i], ev[ev > entry[i]]
        elif len(ev) and entry[i] >= ev[0]:
            start, outcome = ev[0], ev[1:]
        else:
            start, outcome = entry[i], ev
        outcome = outcome[outcome <= te]
        if te <= start:                        # never at risk
            continue
        drop = ev + recent_window
        drop = drop[(drop > start) & (drop < te)]
        pts = np.concatenate([outcome, drop, [te]])
        is_ev = np.concatenate([np.ones(len(outcome), bool),
                                np.zeros(len(drop) + 1, bool)])
        order = np.lexsort((~is_ev, pts))      # by time; events first on ties
        pts, is_ev = pts[order], is_ev[order]
        left = np.concatenate([[start], pts[:-1]])
        n_tot = np.searchsorted(ev, left, side="right")
        n_rec = n_tot - np.searchsorted(ev, left - recent_window, side="right")
        Xs.append(np.column_stack([np.log1p(n_tot), np.log1p(n_rec)]))
        dts.append(pts - left)
        ys.append(is_ev.astype(float))
        acts.append(np.full(len(pts), i))
    X = np.vstack(Xs)
    dt = np.concatenate(dts)
    y = np.concatenate(ys)
    actor = np.concatenate(acts)

    if center is not None and scale is not None:
        X = (X - center) / scale
    elif standardize:
        w = dt / dt.sum()
        center = w @ X
        scale = np.sqrt(w @ (X - center) ** 2)
        X = (X - center) / scale
    else:
        center, scale = np.zeros(X.shape[1]), np.ones(X.shape[1])
    return IntensityData(
        X=X, dt=dt, y=y, actor=actor,
        n_events=np.bincount(actor, weights=y, minlength=n_actors),
        exposure=np.bincount(actor, weights=dt, minlength=n_actors),
        n_actors=n_actors,
        predictor_names=["log_total", "log_recent"],
        center=center, scale=scale)


# ---------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------

def intensity_loglik_per_actor(params: np.ndarray, data: IntensityData,
                               frailty: bool) -> np.ndarray:
    """(D,) log-likelihood per actor. params = (gamma, alpha..., [log theta])."""
    P = data.P
    eta = np.minimum(params[0] + data.X @ params[1:P + 1], ETA_CAP)
    ev_term = np.bincount(data.actor, weights=data.y * eta, minlength=data.D)
    Lam = np.bincount(data.actor, weights=data.dt * np.exp(eta), minlength=data.D)
    if not frailty:
        return ev_term - Lam
    th, n = np.exp(params[P + 1]), data.n_events
    return (ev_term + gammaln(th + n) - gammaln(th) + th * np.log(th)
            - (th + n) * np.log(th + Lam))


def _neg_ll_and_grad(params, data: IntensityData, w: np.ndarray,
                     frailty: bool, ridge: float):
    """Weighted negative log-lik and gradient for one class. Ridge applies
    to the slopes only."""
    P = data.P
    b = params[:P + 1]
    raw = b[0] + data.X @ b[1:]
    inside = raw < ETA_CAP                     # clipped rows contribute no gradient
    eta = np.minimum(raw, ETA_CAP)
    mu = data.dt * np.exp(eta)
    ev_term = np.bincount(data.actor, weights=data.y * eta, minlength=data.D)
    Lam = np.bincount(data.actor, weights=mu, minlength=data.D)
    n = data.n_events
    if frailty:
        th = np.exp(params[P + 1])
        ll = (ev_term + gammaln(th + n) - gammaln(th) + th * np.log(th)
              - (th + n) * np.log(th + Lam))
        c = (th + n) / (th + Lam)            # -d l_i / d Lambda_i
    else:
        ll = ev_term - Lam
        c = np.ones(data.D)
    # d l_i / d b = sum_s y_s x_s - c_i sum_s mu_s x_s, with x_s = (1, X_s)
    coef = w[data.actor] * (data.y - c[data.actor] * mu) * inside
    grad_b = np.concatenate([[coef.sum()], data.X.T @ coef])
    f = -np.sum(w * ll) + 0.5 * ridge * np.sum(b[1:] ** 2)
    g = -grad_b + ridge * np.concatenate([[0.0], b[1:]])
    if frailty:
        dth = (digamma(th + n) - digamma(th) + np.log(th) + 1.0
               - np.log(th + Lam) - (th + n) / (th + Lam))
        g = np.concatenate([g, [-np.sum(w * dth) * th]])
    return f, g


def fit_class_intensity(data: IntensityData, w: np.ndarray,
                        start: np.ndarray, frailty: bool,
                        ridge: float = 1e-4) -> np.ndarray:
    """One-class M-step: responsibility-weighted MLE."""
    bounds = [(None, None)] * (data.P + 1)
    if frailty:
        bounds.append(LOG_THETA_BOUNDS)
    res = so.minimize(_neg_ll_and_grad, start,
                      args=(data, w, frailty, ridge), jac=True,
                      method="L-BFGS-B", bounds=bounds,
                      options=dict(maxiter=500, ftol=1e-12, gtol=1e-8))
    return res.x


def pooled_start(data: IntensityData, frailty: bool) -> np.ndarray:
    """K=1 fit, used to warm-start each class."""
    rate = data.n_events.sum() / data.exposure.sum()
    start = np.concatenate([[np.log(rate)], np.zeros(data.P),
                            [0.0] if frailty else []])
    return fit_class_intensity(data, np.ones(data.D), start, frailty)


# ---------------------------------------------------------------------
# Two-part EM (choice side optional)
# ---------------------------------------------------------------------

@dataclass
class IntensityMREMFit:
    K: int
    frailty: bool
    pi: np.ndarray                  # (K,)
    init_params: np.ndarray         # (K, 1 + P [+ 1]): gamma, alphas, [log theta]
    betas: Optional[np.ndarray]     # (P_choice, K), or None without choice side
    responsibilities: np.ndarray    # (D, K)
    ll_dev: np.ndarray              # (D, K)
    obs_loglik: float
    converged: bool
    n_iter: int
    best_start: int
    n_params: int
    slope_groups: Optional[np.ndarray] = None   # (K,) classes sharing a label share slopes
    starts: Optional[list] = None               # per-start records when keep_all=True


def e_step(choice: Optional[mc.CondLogitData], idata: IntensityData,
           betas, params, pi, frailty: bool):
    D, K = idata.D, len(pi)
    ll_dev = np.zeros((D, K))
    for k in range(K):
        ll_dev[:, k] = intensity_loglik_per_actor(params[k], idata, frailty)
        if choice is not None:
            llg = mc.cond_logit_loglik_per_group(
                betas[:, k], choice.X, choice.offsets, choice.chosen_idx)
            ll_dev[:, k] += np.bincount(choice.group_dev, weights=llg, minlength=D)
    log_post = ll_dev + np.log(np.maximum(pi, 1e-300))[None, :]
    m = log_post.max(axis=1, keepdims=True)
    e = np.exp(log_post - m)
    s = e.sum(axis=1, keepdims=True)
    return e / s, ll_dev, float(np.sum(np.log(s) + m))


def fit_group_intensity(data: IntensityData, W: np.ndarray, starts: np.ndarray,
                        frailty: bool, ridge: float = 1e-4) -> np.ndarray:
    """Joint M-step for classes that share slopes: each class keeps its own
    baseline gamma (and frailty shape), the alphas are common.

    W: (D, M) responsibilities of the member classes; starts: (M, 1+P[+1]).
    Returns (M, 1+P[+1]) with the shared alphas copied to every row."""
    M, P = W.shape[1], data.P
    x0 = np.concatenate([starts[:, 0], starts[0, 1:P + 1]]
                        + ([starts[:, P + 1]] if frailty else []))

    def f(x):
        a = x[M:M + P]
        F, G = 0.0, np.zeros_like(x)
        for m in range(M):
            pm = np.concatenate([[x[m]], a] + ([[x[M + P + m]]] if frailty else []))
            fm, gm = _neg_ll_and_grad(pm, data, W[:, m], frailty, ridge / M)
            F += fm
            G[m] += gm[0]
            G[M:M + P] += gm[1:P + 1]
            if frailty:
                G[M + P + m] += gm[P + 1]
        return F, G

    bounds = [(None, None)] * (M + P) + ([LOG_THETA_BOUNDS] * M if frailty else [])
    x = so.minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                    options=dict(maxiter=500, ftol=1e-12, gtol=1e-8)).x
    out = np.column_stack([x[:M], np.tile(x[M:M + P], (M, 1))]
                          + ([x[M + P:]] if frailty else []))
    return out


def _slope_members(K: int, slope_groups: Optional[np.ndarray]) -> list[np.ndarray]:
    if slope_groups is None:
        return [np.array([k]) for k in range(K)]
    sg = np.asarray(slope_groups)
    return [np.flatnonzero(sg == g) for g in np.unique(sg)]


def m_step(choice, idata, resp, betas, params, frailty, ridge, slope_groups=None):
    K = resp.shape[1]
    pi = resp.mean(axis=0)
    new_params = params.copy()
    new_betas = None if betas is None else betas.copy()
    for members in _slope_members(K, slope_groups):
        members = [k for k in members if resp[:, k].sum() >= 1e-6]   # skip empty classes
        if not members:
            continue
        if len(members) == 1:
            k = members[0]
            new_params[k] = fit_class_intensity(idata, resp[:, k], params[k],
                                                frailty, ridge)
            if choice is not None:
                new_betas[:, k] = mc.fit_class_mstep(
                    choice.X, choice.offsets, choice.chosen_idx, choice.group_dev,
                    resp[:, k], betas[:, k], ridge=ridge)
        else:
            new_params[members] = fit_group_intensity(
                idata, resp[:, members], params[members], frailty, ridge)
            if choice is not None:
                b = mc.fit_class_mstep(
                    choice.X, choice.offsets, choice.chosen_idx, choice.group_dev,
                    resp[:, members].sum(axis=1), betas[:, members[0]], ridge=ridge)
                new_betas[:, members] = b[:, None]
    return pi, new_params, new_betas


def _start_responsibilities(idata: IntensityData, K: int, s: int,
                            rng: np.random.Generator) -> np.ndarray:
    """Start 0 splits actors at quantiles of their observed log rate; other
    starts use random hard assignments, so classes are not forced to
    differ in rate alone."""
    D = idata.D
    if s == 0:
        log_rate = np.log((idata.n_events + 0.5) / idata.exposure)
        cuts = np.quantile(log_rate, np.linspace(0, 1, K + 1)[1:-1])
        hard = np.searchsorted(cuts, log_rate)
    else:
        hard = rng.integers(0, K, size=D)
    r = np.full((D, K), 1e-3)
    r[np.arange(D), hard] = 1.0
    return r / r.sum(axis=1, keepdims=True)


def count_params(K: int, P_init: int, frailty: bool, P_choice: int = 0,
                 n_slope_groups: Optional[int] = None) -> int:
    G = K if n_slope_groups is None else n_slope_groups
    return K * (1 + int(frailty)) + G * (P_init + P_choice) + (K - 1)


def run_em(choice: Optional[mc.CondLogitData], idata: IntensityData, K: int,
           frailty: bool = False, n_starts: int = 6, max_iter: int = 300,
           tol: float = 1e-8, ridge: float = 1e-4, seed: int = 0,
           pooled: Optional[np.ndarray] = None,
           pooled_beta: Optional[np.ndarray] = None,
           slope_groups: Optional[np.ndarray] = None,
           start_resp: Optional[np.ndarray] = None,
           keep_all: bool = False) -> IntensityMREMFit:
    """Multi-start EM; returns the start with the highest log-likelihood.

    slope_groups: (K,) labels; classes with the same label share slopes
      (alphas and betas) but keep their own baseline and frailty shape.
    start_resp: (D, K) responsibilities used for start 0 (e.g. to warm-start
      a constrained fit from an unconstrained one).
    keep_all: attach per-start records (log-lik, hard partition,
      convergence) as fit.starts, for the mode checks in frame section 8.1.
    """
    rng = np.random.default_rng(seed)
    if pooled is None:
        pooled = pooled_start(idata, frailty)
    if choice is not None and pooled_beta is None:
        pooled_beta, _ = mc.fit_pooled_init(choice, choice)
    n_groups = None if slope_groups is None else len(np.unique(slope_groups))
    n_par = count_params(K, idata.P, frailty, 0 if choice is None else choice.P,
                         n_groups)
    best, records = None, []
    for s in range(n_starts if K > 1 else 1):
        if K == 1:
            resp = np.ones((idata.D, 1))
        elif s == 0 and start_resp is not None:
            resp = np.asarray(start_resp, dtype=float)
        else:
            resp = _start_responsibilities(idata, K, s, rng)
        params = np.tile(pooled, (K, 1))
        betas = None if choice is None else np.tile(pooled_beta[:, None], (1, K))
        prev, converged = -np.inf, False
        for it in range(max_iter):
            pi, params, betas = m_step(choice, idata, resp, betas, params,
                                       frailty, ridge, slope_groups)
            resp, ll_dev, ll = e_step(choice, idata, betas, params, pi, frailty)
            if abs(ll - prev) < tol * max(1.0, abs(prev)):
                converged = True
                break
            prev = ll
        if keep_all:
            records.append(dict(start=s, loglik=ll, hard=resp.argmax(axis=1),
                                converged=converged))
        if best is None or ll > best.obs_loglik:
            best = IntensityMREMFit(
                K=K, frailty=frailty, pi=pi, init_params=params, betas=betas,
                responsibilities=resp, ll_dev=ll_dev, obs_loglik=ll,
                converged=converged, n_iter=it + 1, best_start=s,
                n_params=n_par, slope_groups=slope_groups)
    if keep_all:
        best.starts = records
    return best


def bic(fit: IntensityMREMFit, D: int) -> float:
    return -2 * fit.obs_loglik + np.log(D) * fit.n_params


# ---------------------------------------------------------------------
# Tools for the decision rules (revision_loop/config/frame.md section 8)
# ---------------------------------------------------------------------

def ari(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index between two hard partitions."""
    a = np.unique(np.asarray(a), return_inverse=True)[1]
    b = np.unique(np.asarray(b), return_inverse=True)[1]
    n = len(a)
    ct = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(ct, (a, b), 1)
    c2 = lambda x: x * (x - 1) / 2.0
    s_ij, s_a, s_b = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum()
    expected = s_a * s_b / c2(n)
    denom = 0.5 * (s_a + s_b) - expected
    return 1.0 if denom == 0 else float((s_ij - expected) / denom)


def distinct_modes(starts: list, same_ari: float = 0.999) -> list:
    """Collapse per-start records into distinct partitions, best first."""
    modes = []
    for r in sorted(starts, key=lambda r: -r["loglik"]):
        if all(ari(r["hard"], m["hard"]) < same_ari for m in modes):
            modes.append(r)
    return modes


def reproducibility(starts: list, window: float = 50.0) -> dict:
    """Minimum ARI between the best partition and every distinct mode
    within `window` nats of it (frame 8.1 step 2)."""
    modes = distinct_modes(starts)
    best = modes[0]
    near = [m for m in modes[1:] if best["loglik"] - m["loglik"] <= window]
    return dict(n_starts=len(starts), n_modes=len(modes), n_near=len(near),
                min_ari=min((ari(best["hard"], m["hard"]) for m in near), default=1.0),
                gap_to_next=(best["loglik"] - modes[1]["loglik"]) if len(modes) > 1 else np.inf,
                n_unconverged=sum(not r["converged"] for r in starts))


def align_perm(ref_resp: np.ndarray, resp: np.ndarray) -> np.ndarray:
    """Hungarian matching of classes by posterior overlap; perm[k_ref] is the
    matching class in `resp`."""
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-(ref_resp.T @ resp))
    return cols[np.argsort(rows)]


def permute_fit(fit: IntensityMREMFit, perm: np.ndarray) -> IntensityMREMFit:
    from dataclasses import replace
    return replace(
        fit, pi=fit.pi[perm], init_params=fit.init_params[perm],
        betas=None if fit.betas is None else fit.betas[:, perm],
        responsibilities=fit.responsibilities[:, perm], ll_dev=fit.ll_dev[:, perm],
        slope_groups=None if fit.slope_groups is None else np.asarray(fit.slope_groups)[perm])


def _intensity_parts(params: np.ndarray, data: IntensityData):
    P = data.P
    eta = np.minimum(params[0] + data.X @ params[1:P + 1], ETA_CAP)
    ev = np.bincount(data.actor, weights=data.y * eta, minlength=data.D)
    lam = np.bincount(data.actor, weights=data.dt * np.exp(eta), minlength=data.D)
    return ev, lam


def heldout_loglik_per_actor(fit: IntensityMREMFit, train_idata: IntensityData,
                             test_idata: IntensityData,
                             test_choice: Optional[mc.CondLogitData] = None) -> np.ndarray:
    """(D,) predictive log-likelihood of each actor's test-window data given
    a fit to the training window.

    Class membership is weighted by the training posterior. With frailty,
    each actor's frailty is integrated over its training posterior,
    Gamma(theta + n_train, theta + Lambda_train). The test IntensityData
    must use the training standardization constants and the same actor
    indexing. Actors with no test exposure contribute 0."""
    D, K, P = train_idata.D, fit.K, train_idata.P
    ll = np.zeros((D, K))
    for k in range(K):
        p = fit.init_params[k]
        ev_te, lam_te = _intensity_parts(p, test_idata)
        n_te = test_idata.n_events
        if fit.frailty:
            _, lam_tr = _intensity_parts(p, train_idata)
            th = np.exp(p[P + 1])
            a, b = th + train_idata.n_events, th + lam_tr
            ll[:, k] = (ev_te + gammaln(a + n_te) - gammaln(a) + a * np.log(b)
                        - (a + n_te) * np.log(b + lam_te))
        else:
            ll[:, k] = ev_te - lam_te
        if test_choice is not None and fit.betas is not None:
            llg = mc.cond_logit_loglik_per_group(
                fit.betas[:, k], test_choice.X, test_choice.offsets, test_choice.chosen_idx)
            ll[:, k] += np.bincount(test_choice.group_dev, weights=llg, minlength=D)
    logw = np.log(np.maximum(fit.responsibilities, 1e-300)) + ll
    m = logw.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(logw - m).sum(axis=1, keepdims=True))).ravel()


def cluster_bootstrap_ci(diff_per_actor: np.ndarray, n_boot: int = 2000,
                         level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Total of a per-actor difference with an actor-resampling bootstrap CI."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diff_per_actor, dtype=float)
    totals = d[rng.integers(0, len(d), size=(n_boot, len(d)))].sum(axis=1)
    lo, hi = np.quantile(totals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.sum()), float(lo), float(hi)


# Initiation columns that are part of the baseline, not of the response
# function: the time-away baseline b(d) (model_spec section 1, 2026-11-02;
# mrem_stats.AWAY_NAMES). Like gamma_k and frailty, it is a rate difference.
BASELINE_PREFIXES = ("away_",)


def response_columns(predictor_names) -> np.ndarray:
    """Mask of initiation columns that belong to the response function."""
    return np.array([not str(n).startswith(BASELINE_PREFIXES) for n in predictor_names], bool)


def behavioral_distance(fit: IntensityMREMFit, j: int, k: int, idata: IntensityData,
                        choice: Optional[mc.CondLogitData] = None) -> dict:
    """Counterfactual behavioral distance between classes j and k (ISR frame
    8.1 item 4): both response functions applied to the same observed
    situations. Baselines are excluded: the class baseline gamma_k, frailty,
    and the time-away baseline columns (response_columns; fixed 2026-11-09,
    before which init_logint also counted class differences in the time-away
    baseline).

      init_logint: exposure-weighted mean |X_s (alpha_j - alpha_k)| over the
                   response columns, the slope-driven difference in log intensity
      choice_tv:   mean over observed choice sets of the total-variation
                   distance between the two classes' choice probabilities
    """
    P = idata.P
    resp = response_columns(idata.predictor_names)
    assert len(resp) == P, "predictor_names must name every initiation column"
    da = (fit.init_params[j, 1:P + 1] - fit.init_params[k, 1:P + 1]) * resp
    w = idata.dt / idata.dt.sum()
    out = dict(init_logint=float(w @ np.abs(idata.X @ da)), choice_tv=None)
    if choice is not None and fit.betas is not None:
        def probs(beta):
            eta = choice.X @ beta
            e = np.exp(eta - mc.expand_group(mc.grouped_max(eta, choice.offsets), choice.offsets))
            return e / mc.expand_group(mc.grouped_sum(e, choice.offsets), choice.offsets)
        tv = 0.5 * mc.grouped_sum(np.abs(probs(fit.betas[:, j]) - probs(fit.betas[:, k])),
                                  choice.offsets)
        out["choice_tv"] = float(tv.mean())
    return out
