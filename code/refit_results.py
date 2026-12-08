"""Read the target random-intercept refits (frame §6.1 robustness) brought back from the cluster.

  python refit_results.py <collected folder> [--boot boot.csv] [--refs <tests folder>] [--csv out.csv]

<collected folder> is the unpacked ormr_results.tar.gz (ormr_collected/, with fits/*.result.csv) or
the cluster output folder itself. For each unit and specification it prints, statistic by
statistic: the plain stratified-model coefficient and SE, the random-intercept coefficient and SE,
the shift (random intercept minus plain), the shift in plain-model SE units, whether the sign
changed, and (with --boot) whether |shift| exceeds the bootstrap CI half-width. Then the
random-intercept variance and SD, the likelihood-ratio statistic for the variance (boundary
p-value: half a chi-square(1) tail), the checks the R script recorded (coxph vs Python, inner
convergence, profile, warnings, retry), time and memory.

--boot: a CSV with columns unit, spec, stat and either half_width, or lo and hi (half width =
(hi - lo) / 2). unit may be written owner/repo, owner__repo or all; spec E1 or E5. Missing rows
show as "-". Without --boot the half-width columns are omitted.

--refs: the bundle's tests folder; for any unit/spec with a Python reference file
(ref_<tag>__<spec>.csv, validation only, refit_reference.py) the coxme estimates are compared with
it (profiled sigma^2 and beta, diagonal and exact Laplace forms).

The paper's rule (frame §6.1): report whether any core coefficient changes sign or shifts by more
than its bootstrap CI half-width. This script reports both; it decides nothing.
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd

UNITS = ["pytorch/pytorch", "home-assistant/core", "scikit-learn/scikit-learn", "rust-lang/rust", "all"]
SPECS = ["E1", "E5"]
E1 = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response", "is_pr", "own_target"]
E5 = E1 + ["out_in"]


def tag(u):
    return u.replace("/", "__")


def find_fits(root):
    for c in (os.path.join(root, "fits"), os.path.join(root, "ormr_collected", "fits"), root):
        if glob.glob(os.path.join(c, "*.result.csv")):
            return c
    raise SystemExit(f"no *.result.csv under {root} (expected <root>/fits or <root>/ormr_collected/fits)")


def read_result(fn):
    r = pd.read_csv(fn, dtype=str, keep_default_na=False)
    if list(r.columns) != ["section", "name", "value"]:
        raise SystemExit(f"{fn}: unexpected columns {list(r.columns)}")
    if r.section.iloc[-1] != "status" or r.value.iloc[-1] != "complete":
        raise SystemExit(f"{fn}: last row is not status=complete; the file is not a complete result")
    out = {}
    for s, n, v in zip(r.section, r.name, r.value):
        out.setdefault(s, {})[n] = v
    return out


def num(d, sec, name, default=np.nan):
    try:
        return float(d[sec][name])
    except (KeyError, ValueError):
        return default


def read_boot(fn):
    b = pd.read_csv(fn)
    need = {"unit", "spec", "stat"}
    if not need <= set(b.columns):
        raise SystemExit(f"{fn}: needs columns unit, spec, stat and half_width (or lo, hi)")
    if "half_width" not in b.columns:
        if not {"lo", "hi"} <= set(b.columns):
            raise SystemExit(f"{fn}: needs half_width, or lo and hi")
        b["half_width"] = (b["hi"] - b["lo"]) / 2
    b["unit"] = b["unit"].astype(str).map(lambda u: u.replace("/", "__"))
    return {(u, s, st): float(h) for u, s, st, h in zip(b.unit, b.spec, b.stat, b.half_width)}


def table(res, unit, spec, boot):
    cols = E1 if spec == "E1" else E5
    rows = []
    for c in cols:
        bp, sp_ = num(res, "plain_beta", c), num(res, "plain_se", c)
        br, sr = num(res, "me_beta", c), num(res, "me_se", c)
        sh = br - bp
        row = {"unit": unit, "spec": spec, "stat": c, "plain": bp, "plain_se": sp_, "ri": br, "ri_se": sr,
               "shift": sh, "shift_in_plain_se": sh / sp_ if sp_ > 0 else np.nan,
               "sign_change": bool(np.sign(bp) != np.sign(br) and bp != 0 and br != 0)}
        if boot is not None:
            h = boot.get((tag(unit), spec, c), np.nan)
            row["boot_half_width"] = h
            row["shift_exceeds_half_width"] = (abs(sh) > h) if np.isfinite(h) else None
        rows.append(row)
    return pd.DataFrame(rows)


def summary_lines(res):
    s2 = num(res, "me", "sigma2"); lr = num(res, "me", "lr_variance")
    f = res.get("flag", {})
    L = [f"  random intercept: variance {s2:.4f}, SD {np.sqrt(s2):.4f}; LR (variance) {lr:.2f}, boundary p {num(res, 'me', 'lr_p_boundary'):.3g}",
         f"  log-likelihoods: plain {num(res, 'me', 'loglik_plain'):.3f}, integrated {num(res, 'me', 'loglik_integrated'):.3f}, "
         f"penalized {num(res, 'me', 'loglik_penalized'):.3f}; coxme iter (outer;inner) {res.get('me', {}).get('iter_outer_inner', res.get('me', {}).get('iter', '?'))}, n {res.get('me', {}).get('n', '?')}",
         f"  counts: rows {res['meta'].get('rows')}, strata {res['meta'].get('strata')}, targets {res['meta'].get('targets')} "
         f"(random effects fitted {res.get('me', {}).get('n_targets_fitted')})",
         f"  checks: coxph vs Python max |diff| {num(res, 'check', 'max_abs_diff_beta_coxph_python'):.1e}, loglik diff "
         f"{num(res, 'check', 'loglik_diff_coxph_python'):.1e}; recomputed PPL - coxme {num(res, 'recompute', 'ppl_minus_coxme_loglik3'):.1e}; "
         f"Laplace(diag) - coxme integrated {num(res, 'recompute', 'ilik_diag_minus_coxme_loglik2'):.2e}",
         f"  inner convergence: Newton step left on beta {num(res, 'gradient', 'newton_step_beta_max'):.1e}, PPL gain left "
         f"{num(res, 'gradient', 'ppl_gain_left'):.1e}; retry: {res.get('retry', {}).get('status', '?')}",
         f"  profile: integrated at 0.5x {num(res, 'profile', 'ilik_at_0.5x_minus_hat'):+.3f}, at 2x {num(res, 'profile', 'ilik_at_2x_minus_hat'):+.3f} "
         f"(relative to the estimate; both should be <= 0){'; ERROR ' + res['profile']['error'] if 'error' in res.get('profile', {}) else ''}",
         f"  flags: " + ", ".join(f"{k}={v}" for k, v in f.items()),
         f"  time: coxme {num(res, 'time', 'coxme'):.0f} s (+ retry {num(res, 'time', 'coxme_retry', 0):.0f} s, profile {num(res, 'time', 'profile'):.0f} s); "
         f"memory: gc max {num(res, 'memory', 'gc_max_used_mb'):.0f} MB, VmHWM {num(res, 'memory', 'vmhwm_mb'):.0f} MB; "
         f"R {res['version'].get('R', '?')}, survival {res['version'].get('survival')}, coxme {res['version'].get('coxme')}"]
    w = res.get("warning", {})
    if w:
        L.append(f"  warnings ({len(w)}): " + " | ".join(list(w.values())[:5]))
    if res["version"].get("coxme") == "MOCK":
        L.append("  *** MOCK coxme (laptop plumbing test): these are not estimates ***")
    return L


def compare_ref(res, fn, spec):
    r = pd.read_csv(fn, dtype=str)
    g = lambda s, n: float(r[(r.section == s) & (r.name == n)].value.iloc[0])
    cols = E1 if spec == "E1" else E5
    L = [f"  Python reference ({os.path.basename(fn)}; validation only):"]
    s2 = num(res, "me", "sigma2")
    for form in ("diag", "exact"):
        s2r = g(f"profiled_{form}", "sigma2")
        db = max(abs(num(res, "me_beta", c) - g(f"profiled_{form}_beta", c)) for c in cols)
        L.append(f"    {form:>5} Laplace: sigma^2 {s2r:.4f} (coxme {s2:.4f}, ratio {s2 / s2r:.3f}); max |beta coxme - reference| {db:.2e}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--boot"); ap.add_argument("--refs"); ap.add_argument("--csv")
    ap.add_argument("--quick", action="store_true", help="read the __quick results (wiring test)")
    a = ap.parse_args()
    fits = find_fits(a.root)
    boot = read_boot(a.boot) if a.boot else None
    pd.set_option("display.width", 200)
    allt = []
    for u in UNITS:
        for s in SPECS:
            fn = os.path.join(fits, f"{tag(u)}__{s}{'__quick' if a.quick else ''}.result.csv")
            print("\n" + "=" * 100 + f"\n{u} | {s}")
            if not os.path.exists(fn):
                fl = fn.replace(".result.csv", ".failed.txt")
                print("  no result" + (": FAILED: " + open(fl, encoding="utf-8").read().strip() if os.path.exists(fl) else " (missing)"))
                continue
            res = read_result(fn)
            t = table(res, u, s, boot)
            allt.append(t)
            show = t.drop(columns=["unit", "spec"]).copy()
            for c in ("plain", "plain_se", "ri", "ri_se", "shift", "boot_half_width"):
                if c in show:
                    show[c] = show[c].map(lambda x: f"{x:.4f}")
            show["shift_in_plain_se"] = show["shift_in_plain_se"].map(lambda x: f"{x:+.2f}")
            print(show.to_string(index=False))
            print("\n".join(summary_lines(res)))
            if a.refs:
                rf = os.path.join(a.refs, f"ref_{tag(u)}__{s}{'__quick' if a.quick else ''}.csv")
                if os.path.exists(rf):
                    print("\n".join(compare_ref(res, rf, s)))
    if allt:
        T = pd.concat(allt, ignore_index=True)
        print("\n" + "=" * 100)
        print(f"sign changes: {int(T.sign_change.sum())} of {len(T)} (unit x spec x statistic)"
              + ("" if T.sign_change.sum() == 0 else ": " + ", ".join(f"{a}|{b}|{c}" for a, b, c in T[T.sign_change][["unit", "spec", "stat"]].values)))
        if boot is not None:
            ex = T[T.shift_exceeds_half_width == True]   # noqa: E712
            nb = int(T.boot_half_width.notna().sum())
            print(f"shifts larger than the bootstrap CI half-width: {len(ex)} of {nb} with a half-width"
                  + ("" if ex.empty else ": " + ", ".join(f"{a}|{b}|{c}" for a, b, c in ex[["unit", "spec", "stat"]].values)))
        else:
            print("no --boot file: the half-width comparison is not made")
        if a.csv:
            T.to_csv(a.csv, index=False)
            print("wrote", a.csv)


if __name__ == "__main__":
    main()
