"""VALIDATION ONLY: a Python reference fit of the target random-intercept conditional logit.

This is not an estimator for the paper. It exists so that the first cluster run of refit_fit.R
(coxme) can be compared with an independent implementation of the same model.

Model: P(chosen = i | stratum s) = exp(x_i'beta + b_t(i)) / sum_{j in s} exp(x_j'beta + b_t(j)),
b_t ~ N(0, sigma^2) independently over targets t.

Method (the same estimator coxme computes, written independently):
  1. For fixed sigma^2, maximize the penalized log partial likelihood
        PPL(beta, b) = PL(beta, b) - b'b / (2 sigma^2)
     jointly over (beta, b) by Newton-Raphson with the EXACT sparse Hessian (scipy sparse LU).
  2. Laplace approximation of the integrated log-likelihood at that maximum:
        ilik(sigma^2) = PPL - 0.5 log det(H_bb) - 0.5 q log sigma^2,
     where H_bb = -d2 PPL / db db' (it includes I / sigma^2). Two versions are computed:
        exact : the log determinant of the full sparse H_bb;
        diag  : the log determinant of its diagonal only. coxme stores the random-effect block of
                a large grouping factor as a sparse (diagonal) matrix ("sparse" control, levels with
                < 2% of the data), so its integrated likelihood should equal the diag version if it
                ignores the off-diagonal elements; refit_fit.R reports which one it matches.
  3. Profile ilik over log sigma^2 (grid, then bounded golden-section search), separately for the
     two versions. beta at the profiled sigma^2 is the fixed-effect estimate.
  Fixed-effect SEs: (H_beta,beta - H_beta,b H_bb^-1 H_b,beta)^-1, with H_bb exact or diagonal.

Expected accuracy against coxme: at a FIXED sigma^2 the PPL maximizer is unique and both programs
solve the same equations, so beta and PPL should agree to the inner convergence tolerances (about
1e-6 to 1e-5 in beta; coxme stops on a relative PPL change of 1e-8). The profiled sigma^2 is less
precise: coxme's outer BFGS stops at a relative change of 1e-5 in ilik on a flat profile, so its
sigma^2 may differ from this grid + golden search by about 1% (more on small subsamples where the
profile is flat), and beta then differs by the slope d beta / d sigma^2 times that difference
(about 1e-3). If coxme uses the diagonal H_bb, its sigma^2 will match the diag version, not exact.

  python refit_reference.py build-tests --export-dir <dir with the sklearn export> --tests <dir>
"""
import argparse, json, math, os, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refit_export as rx

SIM_TRUTH = {"sigma2": 1.0, "beta": {"prior_edge": 0.8, "popularity": -0.3, "popularity_sq": 0.15, "four_cycle": 0.2,
                                     "target_age": -1.5, "response": 0.1, "is_pr": 0.3, "own_target": 1.0, "out_in": 0.0}}


class Data:
    pass


def from_export(fgz, cols, quick=False):
    df = pd.read_csv(fgz, compression="gzip")
    S = df.set.max()
    if quick:
        keep, _ = rx.quick_keep(S)
        df = df[keep[df.set.to_numpy() - 1]]
    df = df.sort_values(["set", "chosen"], ascending=[True, False], kind="stable")
    return make_data(df[cols].to_numpy(float), df.target.to_numpy(), df.chosen.to_numpy(), cols)


def make_data(Xlong, target, chosen, cols):
    D = Data()
    N = len(target); S = N // 8
    assert N == 8 * S and (chosen.reshape(S, 8)[:, 0] == 1).all()
    D.cols = cols; D.S = S; D.N = N; D.P = Xlong.shape[1]
    D.X = Xlong
    codes, uniq = pd.factorize(target)
    D.t = codes.astype(np.int64); D.q = len(uniq)
    D.y = chosen.astype(float)
    # Z = [X | indicator of target] (N x (P + q)), stratum aggregation G (S x N)
    E = sp.csr_matrix((np.ones(N), (np.arange(N), D.t)), shape=(N, D.q))
    D.Z = sp.hstack([sp.csr_matrix(Xlong), E], format="csr")
    D.G = sp.csr_matrix((np.ones(N), (np.repeat(np.arange(S), 8), np.arange(N))), shape=(S, N))
    return D


def at(D, theta, s2):
    """PL, PPL, gradient and Hessian (both of -PPL; sparse) at theta = (beta, b)."""
    P = D.P
    eta = (D.Z @ theta).reshape(D.S, 8)
    lse = logsumexp(eta, 1)
    p = np.exp(eta - lse[:, None]).ravel()
    PL = float((eta[:, 0] - lse).sum())
    b = theta[P:]
    PPL = PL - 0.5 * float(b @ b) / s2
    g = D.Z.T @ (D.y - p); g[P:] -= b / s2
    Zp = sp.diags(p) @ D.Z
    Zbar = D.G @ Zp                                           # S x (P+q): sum_i p_i z_i per stratum
    H = (D.Z.T @ Zp - Zbar.T @ Zbar).tocsc()
    H = H + sp.diags(np.r_[np.zeros(P), np.full(D.q, 1.0 / s2)])
    return PL, PPL, g, H.tocsc()


def fit_fixed(D, s2, start=None, tol=1e-10, iters=60):
    P = D.P
    theta = np.zeros(P + D.q) if start is None else start.copy()
    PL, PPL, g, H = at(D, theta, s2)
    for it in range(iters):
        step = spla.spsolve(H, g)
        a = 1.0
        while True:
            PLn, PPLn, gn, Hn = at(D, theta + a * step, s2)
            if PPLn >= PPL - 1e-12 or a < 1e-8:
                break
            a /= 2
        theta = theta + a * step
        PL, PPL, g, H = PLn, PPLn, gn, Hn
        if np.abs(a * step).max() < tol:
            break
    Hbb = H[P:, P:].tocsc(); Hbt = H[P:, :P].toarray(); Htt = H[:P, :P].toarray()
    lu = spla.splu(Hbb)
    logdet_exact = float(np.log(np.abs(lu.U.diagonal())).sum())
    dg = Hbb.diagonal()
    logdet_diag = float(np.log(dg).sum())
    V_exact = np.linalg.inv(Htt - Hbt.T @ lu.solve(Hbt))
    V_diag = np.linalg.inv(Htt - Hbt.T @ (Hbt / dg[:, None]))
    q = D.q
    return {"theta": theta, "beta": theta[:P].copy(), "PL": PL, "PPL": PPL, "iters": it + 1,
            "max_grad": float(np.abs(g).max()),
            "ilik_exact": PPL - 0.5 * logdet_exact - 0.5 * q * math.log(s2),
            "ilik_diag": PPL - 0.5 * logdet_diag - 0.5 * q * math.log(s2),
            "se_exact": np.sqrt(np.diag(V_exact)), "se_diag": np.sqrt(np.diag(V_diag))}


def plain(D):
    import sim_estimators as se
    b, H, ll = se._clogit(D.X.reshape(D.S, 8, D.P), np.zeros(D.S, dtype=int))
    return b, ll


def profile(D, form, cache):
    """Maximize ilik_<form> over log sigma^2: grid on [1e-3, 30], then bounded golden search."""
    def f(ls2):
        key = round(float(ls2), 12)
        if key not in cache:
            near = min(cache, key=lambda k: abs(k - key)) if cache else None
            cache[key] = fit_fixed(D, math.exp(ls2), start=cache[near]["theta"] if near is not None else None)
        return -cache[key][f"ilik_{form}"]
    grid = np.log(np.array([1e-3, 0.01, 0.03, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.2, 3.3, 5.0, 8.0, 13.0, 20.0, 30.0]))
    vals = [f(x) for x in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-5})
    f(r.x)
    best = cache[round(float(r.x), 12)]
    return math.exp(r.x), best, {"grid_sigma2": np.exp(grid).tolist(), "grid_ilik": [-v for v in vals],
                                 "at_grid_edge": i in (0, len(grid) - 1)}


def reference(D, fixed_s2=1.0, truth=None, label=""):
    t0 = time.time()
    bp, llp = plain(D)
    cache = {}
    fx = fit_fixed(D, fixed_s2)
    rows = [("meta", "label", label), ("meta", "strata", D.S), ("meta", "rows", D.N), ("meta", "targets", D.q),
            ("meta", "columns", ";".join(D.cols)), ("plain", "loglik", llp)]
    rows += [("plain_beta", c, v) for c, v in zip(D.cols, bp)]
    rows += [("fixed", "sigma2", fixed_s2), ("fixed", "PL", fx["PL"]), ("fixed", "ppl", fx["PPL"]),
             ("fixed", "ilik_laplace_diag", fx["ilik_diag"]), ("fixed", "ilik_laplace_exact", fx["ilik_exact"]),
             ("fixed", "newton_iters", fx["iters"]), ("fixed", "max_grad", fx["max_grad"])]
    rows += [("fixed_beta", c, v) for c, v in zip(D.cols, fx["beta"])]
    summary = {"label": label, "S": D.S, "q": D.q, "plain_beta": dict(zip(D.cols, bp)), "plain_loglik": llp}
    for form in ("diag", "exact"):
        s2, best, info = profile(D, form, cache)
        rows += [(f"profiled_{form}", "sigma2", s2), (f"profiled_{form}", "ilik", best[f"ilik_{form}"]),
                 (f"profiled_{form}", "ppl", best["PPL"]), (f"profiled_{form}", "lr_vs_plain", 2 * (best[f"ilik_{form}"] - llp)),
                 (f"profiled_{form}", "at_grid_edge", info["at_grid_edge"])]
        rows += [(f"profiled_{form}_beta", c, v) for c, v in zip(D.cols, best["beta"])]
        rows += [(f"profiled_{form}_se_{f2}", c, v) for f2 in ("diag", "exact") for c, v in zip(D.cols, best[f"se_{f2}"])]
        summary[form] = {"sigma2": s2, "sd": math.sqrt(s2), "ilik": best[f"ilik_{form}"], "lr": 2 * (best[f"ilik_{form}"] - llp),
                         "beta": dict(zip(D.cols, best["beta"])), "se_diag": dict(zip(D.cols, best["se_diag"])),
                         "se_exact": dict(zip(D.cols, best["se_exact"])), "grid": info}
    if truth:
        rows += [("truth", "sigma2", truth["sigma2"])] + [("truth", c, truth["beta"][c]) for c in D.cols]
        summary["truth"] = truth
    summary["seconds"] = round(time.time() - t0, 1); summary["fixed_check"] = {"sigma2": fixed_s2, "beta": dict(zip(D.cols, fx["beta"])),
                                                                               "ppl": fx["PPL"], "ilik_diag": fx["ilik_diag"], "ilik_exact": fx["ilik_exact"]}
    out = pd.DataFrame([(a, b, repr(float(v)) if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool) else str(v))
                        for a, b, v in rows], columns=["section", "name", "value"])
    return out, summary


def simulate(seed=20261201, S=3000, q=400, s2=1.0):
    rng = np.random.default_rng(seed)
    cols = rx.E5
    btrue = np.array([SIM_TRUTH["beta"][c] for c in cols])
    u = rng.normal(0, math.sqrt(s2), q)
    T = np.array([rng.choice(q, 8, replace=False) for _ in range(S)])      # S x 8 targets, distinct
    X = rng.normal(size=(S, 8, len(cols)))
    X[:, :, cols.index("is_pr")] = rng.random((S, 8)) < 0.4
    X[:, :, cols.index("own_target")] = rng.random((S, 8)) < 0.1
    eta = X @ btrue + u[T]
    p = np.exp(eta - logsumexp(eta, 1, keepdims=True))
    ch = np.array([rng.choice(8, p=pp) for pp in p])
    order = np.argsort(np.arange(8)[None, :] != ch[:, None], axis=1, kind="stable")   # chosen first
    T = np.take_along_axis(T, order, 1); X = np.take_along_axis(X, order[:, :, None], 1)
    long = pd.DataFrame({"set": np.repeat(np.arange(1, S + 1), 8), "chosen": np.tile([1] + [0] * 7, S),
                         "tkey": np.asarray([f"sim|{v}" for v in T.ravel()], dtype=object), "project": 1})
    for k, c in enumerate(cols):
        long[c] = X[:, :, k].ravel()
    codes, _ = pd.factorize(long["tkey"].to_numpy(dtype=object))
    long.insert(2, "target", codes + 1)
    return long, X, {"seed": seed, "S": S, "q": q, "sigma2": s2, "realized_sd_u": float(u.std())}


def build_tests(a):
    os.makedirs(a.tests, exist_ok=True)
    log = {}
    # 1. simulated unit "sim" (export + reference, spec E1 = E5 without out_in, whose true slope is 0)
    long, X, sim = simulate()
    rx.write_export("sim", a.tests, long, X, {"sim": 0}, time.time(), extra={"simulated": sim, "truth": SIM_TRUTH})
    exp_dir = os.path.join(a.tests, "export")
    D = from_export(os.path.join(exp_dir, "sim.csv.gz"), rx.E1)
    ref, summ = reference(D, 1.0, truth={"sigma2": SIM_TRUTH["sigma2"], "beta": {c: SIM_TRUTH["beta"][c] for c in rx.E1}}, label="sim E1")
    ref.to_csv(os.path.join(a.tests, "ref_sim__E1.csv"), index=False, lineterminator="\n")
    log["sim__E1"] = summ; print_summary(summ)
    # 2. scikit-learn E1, QUICK subsample (what setup_check.sh runs in R)
    fgz = os.path.join(a.export_dir, "scikit-learn__scikit-learn.csv.gz")
    D = from_export(fgz, rx.E1, quick=True)
    ref, summ = reference(D, 1.0, label="scikit-learn E1 quick")
    ref.to_csv(os.path.join(a.tests, "ref_scikit-learn__scikit-learn__E1__quick.csv"), index=False, lineterminator="\n")
    log["scikit-learn__E1__quick"] = summ; print_summary(summ)
    # 3. scikit-learn E1 and E5, full data (compared with the full cluster fits later)
    if not a.skip_full:
        for spec, cols in (("E1", rx.E1), ("E5", rx.E5)):
            D = from_export(fgz, cols)
            ref, summ = reference(D, 1.0, label=f"scikit-learn {spec} full")
            ref.to_csv(os.path.join(a.tests, f"ref_scikit-learn__scikit-learn__{spec}.csv"), index=False, lineterminator="\n")
            log[f"scikit-learn__{spec}"] = summ; print_summary(summ)
    with open(os.path.join(a.tests, "reference_summary.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, default=float)


def print_summary(s):
    cols = list(s["plain_beta"])
    print(f"\n== {s['label']}: strata {s['S']}, targets {s['q']}, {s['seconds']} s")
    print(f"{'':>16}" + "".join(f"{c[:12]:>13}" for c in cols))
    print(f"{'plain':>16}" + "".join(f"{s['plain_beta'][c]:13.4f}" for c in cols))
    if "truth" in s:
        print(f"{'truth':>16}" + "".join(f"{s['truth']['beta'][c]:13.4f}" for c in cols) + f"   sigma2 {s['truth']['sigma2']}")
    for form in ("diag", "exact"):
        r = s[form]
        print(f"{'RI (' + form + ')':>16}" + "".join(f"{r['beta'][c]:13.4f}" for c in cols)
              + f"   sigma2 {r['sigma2']:.4f} sd {r['sd']:.4f} LR {r['lr']:.2f}{'  AT GRID EDGE' if r['grid']['at_grid_edge'] else ''}")
        print(f"{'  se diag/exact':>16}" + "".join(f"{r['se_diag'][c]:6.3f}/{r['se_exact'][c]:<6.3f}" for c in cols))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-tests"); p.add_argument("--export-dir", required=True); p.add_argument("--tests", required=True)
    p.add_argument("--skip-full", action="store_true")
    a = ap.parse_args()
    build_tests(a)


if __name__ == "__main__":
    main()
