"""
status_sim.py: what is actually done (audit 2026-11-11). Counting files is not enough.

For each mode it reports tasks that are complete, partial (some piece failed or is
missing), exhausted (a piece failed MAX_ATTEMPTS times; resubmitting will not help),
or missing (no file). It also counts unconverged random-slope fits and unstable
mixture K (near modes with ARI < 0.80), which are results to read, not failures.

Usage: python status_sim.py <sim_out_dir> [--write <report.txt>]
Exit code 0 only if every task in every mode is complete.
"""
from __future__ import annotations
import argparse, json, os
from collections import Counter

import sim_run as sr


def scan(src):
    rep, lines, all_ok = {}, [], True
    for mode in ("main", "boot_cheap", "boot_rs"):
        c, unconv, unstable, exhausted, bad = Counter(), Counter(), Counter(), [], []
        for ci, r, ch in sr.tasks(mode):
            fn = os.path.join(src, mode, sr.task_file(mode, ci, r, ch))
            if not os.path.exists(fn):
                c["missing"] += 1; continue
            try:
                res = json.load(open(fn))
            except Exception:
                c["unreadable"] += 1; bad.append(os.path.basename(fn)); continue
            st = sr.status_of(res)
            c[st] += 1
            att = res.get("attempts", {})
            if st != "complete":
                if mode == "main":
                    failed = [n for n in sr.se.ESTIMATORS if n not in res.get("est", {}) or "error" in res["est"][n]]
                    if "diag" not in res or "error" in res.get("diag", {}):
                        failed.append("diag")
                else:
                    names = sr.CHEAP if mode == "boot_cheap" else sr.RS
                    failed = [str(b) for b, bt in enumerate(res.get("boot", [])) if not sr._boot_ok(bt, names)]
                if any(att.get(f, 0) >= sr.MAX_ATTEMPTS for f in failed):
                    exhausted.append(f"{os.path.basename(fn)}: {failed}")
                else:
                    bad.append(f"{os.path.basename(fn)}: {failed}")
            fits = res.get("est", {}).items() if mode == "main" else \
                [(n, v) for bt in res.get("boot", []) if bt for n, v in bt.items()]
            for nm, v in fits:
                for flag in ("random_slope_converged", "random_slope_logn_converged"):
                    if v.get(flag) is False:
                        unconv[flag] += 1
                if nm == "mixture":
                    for K, m in v.items():
                        if isinstance(m, dict) and m.get("ari_min_near", 1.0) < 0.80:
                            unstable[f"K{K}"] += 1
        n = len(sr.tasks(mode))
        ok = c["complete"] == n
        all_ok &= ok
        rep[mode] = dict(total=n, **c, unconverged=dict(unconv), unstable_mixture=dict(unstable))
        lines.append(f"{mode}: {c['complete']}/{n} complete, {c['partial']} partial, {c['missing']} missing"
                     + (f", {c['unreadable']} unreadable" if c["unreadable"] else "")
                     + f"; exhausted {len(exhausted)}; unconverged {dict(unconv)}; unstable mixture K {dict(unstable)}")
        lines += [f"   retryable: {x}" for x in bad[:20]] + [f"   EXHAUSTED: {x}" for x in exhausted[:20]]
    lines.append("ALL COMPLETE" if all_ok else "NOT COMPLETE: resubmit the arrays to fill partial/missing tasks")
    return rep, lines, all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--write", default=None)
    a = ap.parse_args()
    _, lines, ok = scan(a.src)
    txt = "\n".join(lines)
    print(txt)
    if a.write:
        open(a.write, "w").write(txt + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
