"""
collect_sim.py: merge sim_run.py task files into compact CSVs (revised 2026-11-11:
keeps convergence flags, bootstrap errors, partial and missing tasks).

  status.csv       one row per expected task: mode, cell_index, rep, chunk, status, runs, file
  truth.csv        cell_index, cell, pars, rep, key, stat, value
  est.csv          cell_index, cell, pars, rep, status, estimator, key, stat, value, seconds
                   (booleans such as *_converged are kept as 0/1; scalar keys have stat "")
  mixture.csv      cell_index, rep, K, loglik, bic, n_near, ari_min_near, ari_vs_class,
                   ari_vs_label, pi, beta (JSON)
  diag.csv         cell_index, rep, key, stat, value   (work plan 2.7 concentration diagnostics)
  boot.csv         cell_index, rep, estimator, key, stat, n_boot, n_failed, boot_sd, lo95, hi95
  problems.txt     estimator errors (main and bootstrap), partial and missing tasks,
                   and the status_sim.py summary

Usage: python collect_sim.py <sim_out_dir> <dest_dir> [--present-only]   (pilot: skip absent tasks)
"""
from __future__ import annotations
import json, os, sys
from collections import defaultdict
import numpy as np
import pandas as pd

import sim_run as sr
import status_sim
from sim_estimators import _ari

STATS = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response"]


def _rows(base, key, v):
    if isinstance(v, bool):
        return [dict(base, key=key, stat="", value=float(v))]
    if isinstance(v, (int, float)):
        return [dict(base, key=key, stat="", value=float(v))]
    if isinstance(v, list) and len(v) == len(STATS) and all(isinstance(x, (int, float)) for x in v):
        return [dict(base, key=key, stat=STATS[j], value=float(x)) for j, x in enumerate(v)]
    return []


def _load(fn):
    try:
        return json.load(open(fn))
    except Exception:
        return None


def main(src, dest, present_only=False):
    os.makedirs(dest, exist_ok=True)
    status, truth, est, mix, diag, problems = [], [], [], [], [], []
    for ci, r, ch in sr.tasks("main"):
        fn = os.path.join(src, "main", sr.task_file("main", ci, r, ch))
        if present_only and not os.path.exists(fn):
            continue
        res = _load(fn) if os.path.exists(fn) else None
        st = "missing" if res is None else sr.status_of(res)
        status.append(dict(mode="main", cell_index=ci, rep=r, chunk="", status=st,
                           runs=(res or {}).get("runs"), file=os.path.basename(fn)))
        if res is None:
            problems.append(f"missing main {os.path.basename(fn)}"); continue
        if st != "complete":
            problems.append(f"partial main {os.path.basename(fn)}")
        b = dict(cell_index=ci, cell=res["cell"], pars=json.dumps(res["pars"]), rep=r)
        for k, v in res.get("truth", {}).items():
            truth += _rows(b, k, v)
        for k, v in res.get("diag", {}).items():
            if k == "error":
                problems.append(f"diag error {os.path.basename(fn)}: {v.splitlines()[-1]}")
            else:
                diag += _rows(b, k, v)
        cls, lab = np.array(res.get("true_class", [])), np.array(res.get("label", []))
        for nm, out in res.get("est", {}).items():
            if "error" in out:
                problems.append(f"error main {os.path.basename(fn)} {nm} (attempts "
                                f"{res.get('attempts', {}).get(nm)}): {out['error'].strip().splitlines()[-1]}")
                continue
            eb = dict(b, status=st, estimator=nm, seconds=out.get("seconds"))
            if nm == "mixture":
                for K, m in out.items():
                    if not isinstance(m, dict):
                        continue
                    part = np.array(m["partition"])
                    mix.append(dict(cell_index=ci, rep=r, K=int(K), loglik=m["loglik"], bic=m["bic"],
                                    n_near=m["n_near"], ari_min_near=m["ari_min_near"],
                                    ari_vs_class=_ari(part, cls) if cls.size and cls.std() > 0 else np.nan,
                                    ari_vs_label=_ari(part, lab), pi=json.dumps(m["pi"]),
                                    beta=json.dumps(m["beta"]), seconds=out.get("seconds")))
                    est += _rows(dict(eb, estimator=f"mixture_K{K}"), "class_weighted_mean", m["class_weighted_mean"])
                continue
            for k, v in out.items():
                if k != "seconds":
                    est += _rows(eb, k, v)

    acc, nfail = defaultdict(list), defaultdict(int)
    for mode in ("boot_cheap", "boot_rs"):
        names = sr.CHEAP if mode == "boot_cheap" else sr.RS
        for ci, r, ch in sr.tasks(mode):
            fn = os.path.join(src, mode, sr.task_file(mode, ci, r, ch))
            if present_only and not os.path.exists(fn):
                continue
            res = _load(fn) if os.path.exists(fn) else None
            st = "missing" if res is None else sr.status_of(res)
            status.append(dict(mode=mode, cell_index=ci, rep=r, chunk="" if ch is None else ch, status=st,
                               runs=(res or {}).get("runs"), file=os.path.basename(fn)))
            if res is None:
                problems.append(f"missing {mode} {os.path.basename(fn)}"); continue
            if st != "complete":
                problems.append(f"partial {mode} {os.path.basename(fn)}")
            for bi, bt in enumerate(res.get("boot", [])):
                for nm in names:
                    out = (bt or {}).get(nm)
                    if out is None or "error" in out:
                        nfail[(ci, r, nm)] += 1
                        if out is not None:
                            problems.append(f"error {mode} {os.path.basename(fn)} resample {bi} {nm}: "
                                            f"{out['error'].strip().splitlines()[-1]}")
                        continue
                    for k, v in out.items():
                        if isinstance(v, list) and len(v) == len(STATS):
                            for j, x in enumerate(v):
                                acc[(ci, r, nm, k, STATS[j])].append(x)
                        elif isinstance(v, bool):
                            acc[(ci, r, nm, k, "")].append(float(v))
    boot = [dict(cell_index=ci, rep=r, estimator=nm, key=k, stat=s, n_boot=len(v), n_failed=nfail[(ci, r, nm)],
                 boot_sd=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                 lo95=float(np.quantile(v, .025)), hi95=float(np.quantile(v, .975)))
            for (ci, r, nm, k, s), v in acc.items()]

    for name, rows in (("status", status), ("truth", truth), ("est", est), ("mixture", mix),
                       ("diag", diag), ("boot", boot)):
        pd.DataFrame(rows).to_csv(os.path.join(dest, f"{name}.csv"), index=False)
    _, lines, ok = status_sim.scan(src)
    open(os.path.join(dest, "problems.txt"), "w").write("\n".join(lines) + "\n\n" + "\n".join(problems) + "\n")
    print("\n".join(lines))
    print(f"est rows {len(est)}, diag rows {len(diag)}, boot rows {len(boot)}, problems {len(problems)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], present_only="--present-only" in sys.argv)
