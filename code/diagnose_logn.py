"""
diagnose_logn.py: why random_slope_logn is biased for E2 in the S2 cells when r2 > 0
(diagnosis on single worlds, laptop only; 2026-11-30).

Reads est.csv only, as data, for the reproduction check. Does not modify any project file
other than writing outputs/sim_full/diagnosis_logn.txt. Fits are cached (pickle) in a
scratch folder (--cache), so a rerun only redoes the cheap analyses.

`fit_logn` below is a line-for-line copy of sim_estimators.random_slope_logn (default
arguments give the same arithmetic and the same random-number stream) with four additions
that do not change the default path:
  - z_override: use a different per-actor moderator in place of z = std. log n_i
  - par_tol: the parameter-change stopping threshold (hard-coded 1e-3 in the original)
  - use_obj_stop: whether the objective-change stop is active (True in the original)
  - it records the trajectory (mu, gamma, sd, objective per iteration) and, from the last
    E-step, each actor's posterior mean, variance and importance-sampling ESS.
Section 0 shows that the default path reproduces the stored cluster estimate.

Usage:  PYTHONUTF8=1 python diagnose_logn.py [--cache DIR]
"""
from __future__ import annotations
import argparse, csv, io, json, os, pickle, sys, tempfile, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_semisynth as ss
import sim_estimators as se
import sim_run as sr

DA = os.path.join(HERE, "..", "..", "Data and Analysis")
sys.path.insert(0, DA)
import mrem_continuous as mcn

EST = os.path.join(HERE, "..", "outputs", "sim_full", "ormsim_collected", "est.csv")
OUT = os.path.join(HERE, "..", "outputs", "sim_full", "diagnosis_logn.txt")
STATS = ss.STATS
FOC = [0, 1]                       # prior_edge, popularity
CELLS = {c[0]: c for c in sr.cells()}

_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); _buf.write(s + "\n")


def f3(v):
    return "[" + ", ".join(f"{x:+.3f}" for x in np.atleast_1d(v)) + "]"


# ---------------------------------------------------------------------------
# instrumented copy of sim_estimators.random_slope_logn
# ---------------------------------------------------------------------------

def fit_logn(X, y, actor, S=64, seed=0, max_iter=100, tol=1e-6, par_tol=1e-3, use_obj_stop=True,
             z_override=None):
    M, J, P = X.shape
    D = actor.max() + 1
    n = np.bincount(actor, minlength=D)
    bounds = np.searchsorted(actor, np.arange(D + 1))
    act = np.flatnonzero(n > 0)
    z = np.zeros(D); ln = np.log(n[act]); z[act] = (ln - ln.mean()) / ln.std()
    if z_override is not None:
        z = np.asarray(z_override, float).copy()
    data = {}
    for i in act:
        s, e = bounds[i], bounds[i + 1]
        off = np.arange(0, (e - s) * J + 1, J)
        data[i] = (X[s:e].reshape(-1, P), off, off[:-1] + y[s:e])
    rng = np.random.default_rng(seed)
    T = {i: mcn._t_draws(rng, S, P) for i in act}
    mu = se.pooled(X, y, actor)["E1"].copy(); gam = np.zeros(P); sd = np.full(P, 0.3)
    modes = {i: mu.copy() for i in act}
    Z = np.column_stack([np.ones(len(act)), z[act]])
    prev, ok, total = -np.inf, False, np.nan
    traj = []
    for it in range(max_iter):
        means, sq, ess, total = [], [], [], 0.0
        for i in act:
            Xi, off, ch = data[i]
            m_i = mu + gam * z[i]
            fd = lambda b: mcn._choice_ll(b, Xi, off, ch, derivs=True)
            modes[i], negH = mcn._mode(fd, modes[i], m_i, sd)
            B, logw, lml = mcn._is_draws(lambda Bs: mcn._choice_ll(Bs, Xi, off, ch), modes[i], negH, m_i, sd, T[i])
            wts = np.exp(logw - logsumexp(logw)); total += lml
            means.append(wts @ B); sq.append(wts @ B ** 2); ess.append(1.0 / (wts ** 2).sum())
        means, sq = np.array(means), np.array(sq)
        coef = np.linalg.lstsq(Z, means, rcond=None)[0]
        old = np.concatenate([mu, gam, sd])
        mu, gam = coef[0], coef[1]
        fit = Z @ coef
        sd = np.sqrt(np.maximum((sq - 2 * means * fit + fit ** 2).mean(0), 1e-8))
        traj.append(dict(it=it, mu=mu.copy(), gam=gam.copy(), sd=sd.copy(), total=total,
                         dmax=float(np.abs(np.concatenate([mu, gam, sd]) - old).max())))
        if (use_obj_stop and abs(total - prev) < tol * max(1.0, abs(total))) or \
                np.abs(np.concatenate([mu, gam, sd]) - old).max() < par_tol:
            ok = True; break
        prev = total
    return dict(E2=mu, gamma=gam, sd=sd, converged=ok, iters=len(traj), traj=traj,
                post_mean=means, post_var=sq - means ** 2, ess=np.array(ess), z=z[act], act=act, S=S)


def cached_fit(cache, tag, base, world, **kw):
    fn = os.path.join(cache, tag + ".pkl")
    if os.path.exists(fn):
        with open(fn, "rb") as f:
            r = pickle.load(f)
        say(f"  [{tag}] loaded from cache ({r['seconds']:.0f} s when fitted)")
        return r
    t = time.time()
    r = fit_logn(base.X, world["y"], base.actor, **kw)
    r["seconds"] = time.time() - t
    with open(fn, "wb") as f:
        pickle.dump(r, f)
    say(f"  [{tag}] fitted in {r['seconds']:.0f} s, {r['iters']} iterations, converged={r['converged']}")
    return r


def world_for(base, ci, r):
    _, cell, pars = CELLS[ci]
    return ss.make_world(base, cell, pars, sr.world_seed(ci, r))


def stored(ci, r, est="random_slope_logn"):
    out = {}
    with open(EST, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cell_index"] == str(ci) and row["rep"] == str(r) and row["estimator"] == est:
                out.setdefault(row["key"], {})[row["stat"]] = float(row["value"])
    return out


def report_fit(tag, r, theta):
    tm = theta.mean(0)
    say(f"  {tag}: E2-hat  {f3(r['E2'])}   bias vs mean true theta {f3(r['E2'] - tm)}")
    say(f"  {'':{len(tag)}}  gamma  {f3(r['gamma'])}")
    say(f"  {'':{len(tag)}}  sd     {f3(r['sd'])}   iters {r['iters']} conv {r['converged']}")


# ---------------------------------------------------------------------------
# normal-approximation pseudo-true value (no Monte Carlo): what any exact
# implementation of N(mu + gamma*m_i, sd^2) converges to, to first order
# ---------------------------------------------------------------------------

def actor_info_var(base, theta, act):
    """Per actor: diagonal of the inverse Fisher information of the actor's choice
    likelihood at the actor's true theta (expected = observed for the logit)."""
    J, P = base.X.shape[1], base.X.shape[2]
    bounds = np.searchsorted(base.actor, np.arange(len(base.n) + 1))
    V = np.zeros((len(act), P))
    for k, i in enumerate(act):
        s, e = bounds[i], bounds[i + 1]
        Xi = base.X[s:e].reshape(-1, P); off = np.arange(0, (e - s) * J + 1, J)
        ch = off[:-1]                                   # chosen index irrelevant for the Hessian
        _, _, H = mcn._choice_ll(theta[i], Xi, off, ch, derivs=True)
        V[k] = np.diag(np.linalg.pinv(-H + 1e-6 * np.eye(P)))
    return V


def pseudo_true(t, m, v, iters=500):
    """Maximize sum_i E[log N(t_i + e_i; mu + g m_i, s^2 + v_i)] over (mu, g, s), e_i ~ N(0, v_i).
    = sum_i -0.5 log(s^2+v_i) - 0.5 ((t_i - mu - g m_i)^2 + v_i) / (s^2+v_i). One statistic."""
    Z = np.column_stack([np.ones_like(m), m])
    s2 = t.var()
    for _ in range(iters):
        w = 1.0 / (s2 + v)
        c = np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ t)
        r2 = (t - Z @ c) ** 2 + v
        # fixed point for s2 (EM-type update for the variance component)
        s2_new = max(np.sum(w ** 2 * (r2 - v)) / np.sum(w ** 2), 1e-8)
        if abs(s2_new - s2) < 1e-12:
            s2 = s2_new; break
        s2 = s2_new
    return c[0], c[1], np.sqrt(s2)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "diagnose_logn_cache"))
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    np.set_printoptions(precision=3, suppress=True)
    say("diagnose_logn.py:", time.strftime("%Y-%m-%d %H:%M"))
    say("cache:", a.cache)
    base = ss.load_base()
    D = len(base.n)
    z = np.log(base.n); z = (z - z.mean()) / z.std()
    w = base.w

    # --- 0. reproduction --------------------------------------------------------
    say("\n=== 0. Reproduction of the stored cluster estimate (cell 6 = S2 sd 1 r2 0.9, rep 0) ===")
    W6 = world_for(base, 6, 0)
    say(f"  world seed {sr.world_seed(6, 0)}, y hash {sr._yhash(W6['y'])}, fit seed 0 (= rep)")
    R6 = cached_fit(a.cache, "c6r0_default", base, W6, seed=0)
    st = stored(6, 0)
    for key, mine in (("E2", R6["E2"]), ("random_slope_logn_gamma", R6["gamma"]), ("random_slope_logn_sd", R6["sd"])):
        sv = np.array([st[key][s] for s in STATS])
        say(f"  {key:26s} stored {f3(sv)}")
        say(f"  {'':26s} refit  {f3(np.round(mine, 5))}  max|diff| {np.abs(np.round(mine, 5) - sv).max():.1e}")

    # --- 1. the moderator: generator w vs estimator z ---------------------------
    say("\n=== 1. Generator moderator w vs estimator moderator z (no fitting) ===")
    say("  sim_semisynth.load_base line 100-101: w = std. log(n_burnin) from actor_meta.csv (burn-in activity)")
    say("  random_slope_logn line 167:          z = std. log(n_i), n_i = model-period events in the choice data")
    say(f"  actors {D}; corr(z, w) = {np.corrcoef(z, w)[0, 1]:.3f}; OLS w = a + b z: b = {np.polyfit(z, w, 1)[0]:.3f}")
    q = np.quantile(z, np.linspace(0, 1, 9)); bins = np.clip(np.searchsorted(q, z, side='right') - 1, 0, 7)
    cl = np.polyfit(z, w, 1)
    say("  z-octile  actors  median n  mean z  mean w  linear E[w|z]  mean(w - linear)")
    for k in range(8):
        s = bins == k
        say(f"  {k:8d} {s.sum():7d} {np.median(base.n[s]):9.0f} {z[s].mean():7.2f} {w[s].mean():7.3f}"
            f" {np.polyval(cl, z[s]).mean():14.3f} {(w[s] - np.polyval(cl, z[s])).mean():+17.3f}")
    say(f"  quadratic w ~ z: {np.polyfit(z, w, 2)}  (convex: w rises steeply among heavy actors)")
    s100 = base.n >= 100
    say(f"  OLS w ~ z among actors with n >= 100 ({s100.sum()}): slope, intercept {np.polyfit(z[s100], w[s100], 1)}")

    # --- 2. oracle on the true theta ----------------------------------------------
    say("\n=== 2. Oracle: the true theta of the world (cell 6 rep 0) ===")
    th = W6["theta"]
    say(f"  mean true theta (= E2)               {f3(th.mean(0)[FOC])}")
    for lab, m in (("z", z), ("w", w)):
        Z = np.column_stack([np.ones(D), m]); c = np.linalg.lstsq(Z, th, rcond=None)[0]
        res = th - Z @ c
        say(f"  OLS true theta ~ {lab}: intercept {f3(c[0][FOC])} slope {f3(c[1][FOC])} resid SD {f3(res.std(0)[FOC])}")
    say("  (the M-step fed the true theta as posterior means with zero variance is exactly this OLS:")
    say("   with m = z its intercept is E2 exactly, because z is centred over the same actors)")
    Z = np.column_stack([np.ones(s100.sum()), z[s100]]); c = np.linalg.lstsq(Z, th[s100], rcond=None)[0]
    say(f"  OLS true theta ~ z among n >= 100:  intercept {f3(c[0][FOC])} slope {f3(c[1][FOC])}")

    # --- 3. the fit itself: trajectory, posterior means by volume, ESS -------------
    say("\n=== 3. The reproduced fit (cell 6 rep 0, S = 64): trajectory ===")
    say("  it   mu(pe)  mu(pop)  gam(pe) gam(pop)  sd(pe)  sd(pop)   objective   max|dpar|")
    for t in R6["traj"]:
        if t["it"] < 5 or t["it"] % 5 == 0 or t is R6["traj"][-1]:
            say(f"  {t['it']:3d} {t['mu'][0]:7.3f} {t['mu'][1]:8.3f} {t['gam'][0]:8.3f} {t['gam'][1]:8.3f}"
                f" {t['sd'][0]:7.3f} {t['sd'][1]:8.3f} {t['total']:12.2f} {t['dmax']:10.4f}")
    act = R6["act"]; pm = R6["post_mean"]; pv = R6["post_var"]
    line = R6["E2"] + R6["gamma"] * z[act][:, None]
    say("\n  posterior means against the true theta by event volume (prior_edge | popularity)")
    say("  n range       actors  med ESS  min ESS  mean(post-true)  mean(line-true)  mean post SD")
    for lo, hi in ((1, 2), (2, 5), (5, 20), (20, 100), (100, 500), (500, 10 ** 6)):
        s = (base.n[act] >= lo) & (base.n[act] < hi)
        say(f"  [{lo:4d},{hi:7d}) {s.sum():6d} {np.median(R6['ess'][s]):8.1f} {R6['ess'][s].min():8.1f}"
            f"  {f3((pm[s] - th[act][s]).mean(0)[FOC])}  {f3((line[s] - th[act][s]).mean(0)[FOC])}"
            f"  {f3(np.sqrt(pv[s]).mean(0)[FOC])}")
    say(f"  overall: mean(post) - mean(true) {f3((pm - th[act]).mean(0)[FOC])}  (mu-hat = mean(post) by construction)")

    # --- 4. an attempted shortcut that failed its control ---------------------------
    say("\n=== 4. Attempted no-Monte-Carlo pseudo-true value: FAILED ITS CONTROL, not used as evidence ===")
    say("  Idea: treat each actor's data as theta_i + N(0, v_i), v_i = diag inverse Fisher information at the")
    say("  true theta_i, and maximize the expected Gaussian marginal likelihood (function pseudo_true).")
    W4 = world_for(base, 4, 0); st4 = stored(4, 0)
    V4 = actor_info_var(base, W4["theta"], np.arange(D))
    r = [pseudo_true(W4["theta"][:, j], z, V4[:, j]) for j in FOC]
    say(f"  control, cell 4 (sd 1, r2 0: model correctly specified) rep 0: approximation mu {f3([x[0] for x in r])},")
    say(f"  stored MCEM fit E2 {f3([st4['E2'][s] for s in STATS[:2]])}, mean true theta {f3(W4['theta'].mean(0)[FOC])}.")
    wt = 1 / (1 + V4[:, 0])
    say(f"  Cause: v_i evaluated at theta_i grows with |theta_i| (saturated choice probabilities carry less")
    say(f"  information), so the approximation down-weights large slopes: precision-weighted mean of true")
    say(f"  prior_edge slopes {(wt * W4['theta'][:, 0]).sum() / wt.sum():.3f} vs 1.000 although theta is independent of n.")
    say("  The exact likelihood does not do this (the cell 4 fit is unbiased), so the shortcut is dropped.")

    # --- 5. refits that discriminate ------------------------------------------------
    say("\n=== 5. Refits on the same world (cell 6 rep 0) ===")
    R6w = cached_fit(a.cache, "c6r0_zw", base, W6, seed=0, z_override=w)
    report_fit("m = w (generator moderator), S 64", R6w, th)
    R6S = cached_fit(a.cache, "c6r0_S256", base, W6, seed=0, S=256)
    report_fit("m = z, S 256, original stopping rule", R6S, th)
    say(f"  ESS at S 256: median {np.median(R6S['ess']):.1f}, 5th pct {np.percentile(R6S['ess'], 5):.1f}, min {R6S['ess'].min():.1f}")
    R6L = cached_fit(a.cache, "c6r0_long120", base, W6, seed=0, S=64, max_iter=120, par_tol=1e-5, use_obj_stop=False)
    report_fit("m = z, S 64, run on to 120 iterations (par_tol 1e-5, no objective stop)", R6L, th)
    say("  long-run trajectory (every 20th iteration):")
    for t in R6L["traj"]:
        if t["it"] % 20 == 0 or t is R6L["traj"][-1]:
            say(f"  {t['it']:3d} mu {f3(t['mu'][FOC])} gam {f3(t['gam'][FOC])} sd {f3(t['sd'][FOC])} obj {t['total']:.2f} dmax {t['dmax']:.5f}")
    R6wL = cached_fit(a.cache, "c6r0_zw_long120", base, W6, seed=0, S=64, max_iter=120, par_tol=1e-5, use_obj_stop=False,
                      z_override=w)
    report_fit("m = w, S 64, run on to 120 iterations", R6wL, th)

    # world whose slopes depend on z itself: the estimator's form exactly
    say("\n  'z-world': cell 6 seed, generator moderator replaced by z (same draws otherwise)")
    import copy
    bz = copy.copy(base); bz.w = z
    W6z = ss.make_world(bz, "S2", CELLS[6][2], sr.world_seed(6, 0))
    R6z = cached_fit(a.cache, "c6r0_zworld", bz, W6z, seed=0)
    report_fit("z-world, m = z, S 64", R6z, W6z["theta"])
    Zz = np.column_stack([np.ones(D), z]); c = np.linalg.lstsq(Zz, W6z["theta"], rcond=None)[0]
    say(f"  z-world oracle: slope {f3(c[1][FOC])} resid SD {f3((W6z['theta'] - Zz @ c).std(0)[FOC])}")

    # --- 6. contrast cells ----------------------------------------------------------
    say("\n=== 6. Contrast: cell 3 (S2 sd 0.5 r2 0.9) rep 0 ===")
    W3 = world_for(base, 3, 0)
    R3 = cached_fit(a.cache, "c3r0_default", base, W3, seed=0)
    st3 = stored(3, 0)
    say(f"  cell 3 reproduction: max|diff| E2 {np.abs(np.round(R3['E2'], 5) - np.array([st3['E2'][s] for s in STATS])).max():.1e}")
    report_fit("cell 3, m = z", R3, W3["theta"])
    R3w = cached_fit(a.cache, "c3r0_zw", base, W3, seed=0, z_override=w)
    report_fit("cell 3, m = w", R3w, W3["theta"])

    # --- 7. S3, one check -----------------------------------------------------------
    say("\n=== 7. S3 (cell 8 = rho 0.5, rep 0), one check: reproduced fit, posterior means by volume ===")
    W8 = world_for(base, 8, 0); th8 = W8["theta"]
    cls = W8["cls"].astype(float)
    st8 = stored(8, 0)
    R8 = cached_fit(a.cache, "c8r0_default", base, W8, seed=0)
    say(f"  reproduction: max|diff| E2 {np.abs(np.round(R8['E2'], 5) - np.array([st8['E2'][s] for s in STATS])).max():.1e}")
    report_fit("cell 8, m = z", R8, th8)
    Z = np.column_stack([np.ones(D), z]); c = np.linalg.lstsq(Z, th8, rcond=None)[0]
    say(f"  oracle OLS true theta ~ z: intercept {f3(c[0][FOC])} slope {f3(c[1][FOC])} resid SD {f3((th8 - Z @ c).std(0)[FOC])}")
    say("  share of class B by z-octile: " + " ".join(f"{cls[bins == k].mean():.2f}" for k in range(8)))
    pm8 = R8["post_mean"]; line8 = R8["E2"] + R8["gamma"] * z[act][:, None]
    say("  n range       actors  share B  mean(post-true)  mean(line-true)")
    for lo, hi in ((1, 2), (2, 5), (5, 20), (20, 100), (100, 500), (500, 10 ** 6)):
        s = (base.n[act] >= lo) & (base.n[act] < hi)
        say(f"  [{lo:4d},{hi:7d}) {s.sum():6d} {cls[act][s].mean():8.2f}  {f3((pm8[s] - th8[act][s]).mean(0)[FOC])}"
            f"  {f3((line8[s] - th8[act][s]).mean(0)[FOC])}")
    say(f"  overall: mean(post) - mean(true) {f3((pm8 - th8[act]).mean(0)[FOC])}")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
    say(f"\nwritten {OUT}")


if __name__ == "__main__":
    main()
