"""Gate G4 runs approved on 2026-12-03 (outputs/G4_decisions_2026-12-03.md; ledger A048).
Laptop, pooled conditional-logit fits only; reuses gh_fits (frozen data rules, same estimator, same
resample seeds as boot_cheap). Results: outputs/round_b/full/g4/.

  check        reproduce stored fits before anything new is trusted:
               no-bots pooled E1/E5 point estimates (all 5 units) and the first two primary boot_cheap
               resamples of rust (pooled E1 and the login_bot subgroups)
  rustext      item 8: rust E3 on the extended bot flag (any_bot_ext = frozen any_bot OR manual list),
               full data plus B = 200 resamples, the same resamples as boot_cheap (primary data)
  e5w          item 3 (POST HOC): pooled fit with the six network statistics each interacted with
               standardized log burn-in activity w, the S2 E5 specification (sim_estimators.interacted;
               sim_semisynth: w = std(log n_burnin), STATS = the six network statistics). is_pr and
               own_target enter as main effects only. Point estimates. In the pooled unit, w is
               standardized two ways: over all actors (as in the S2 base) and within project (as the
               statistics are); both are reported.
  nobots_boot  item 2: no-bots pooled E1 and E5, B = 200 actor resamples within project, seeds as boot_cheap
               ([seed0, 7, g]) on the no-bots actors. Checkpointed every 10 resamples; resumable.
  summarize    one CSV of point estimates and 95% percentile intervals: g4_summary.csv

  PYTHONUTF8=1 OMP_NUM_THREADS=1 python gh_g4_runs.py check
"""
import argparse, csv, json, os, sys, time, traceback
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gh_fits as G
import sim_estimators as se

OUT = os.path.join(HERE, "..", "outputs", "round_b", "full", "g4")
STORED = os.path.join(HERE, "..", "outputs", "round_b", "full", "gh")
NET = G.VARY                                   # the six network statistics (S2's STATS)
assert NET == ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response"]


def seed0(u):
    return 20261116 + 1000 * G.UNITS.index(u)


def save(obj, fn):
    """Atomic write; retries because Dropbox briefly locks a file it is syncing (as gh_fits._save)."""
    tmp = fn + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    for i in range(30):
        try:
            os.replace(tmp, fn); return
        except PermissionError:
            if i == 29:
                raise
            time.sleep(0.5)


def subgroup_on(d, flag):
    """Same as gh_fits.p_subgroup, for one stored flag (not one of the frozen PARTITIONS)."""
    X = d.X[:, :, G._cols(G.E1)]
    lab = np.asarray(d.meta[flag].values)
    out = {}
    for g in np.unique(lab):
        s = lab[d.actor] == g
        rec = {"n_actors": int((lab == g).sum()), "n_events": int(s.sum())}
        if rec["n_events"] < G.MIN_SUB_EVENTS or rec["n_actors"] < 2:
            rec["skipped"] = "too few events or actors"
        else:
            Xs = X[s]
            live = [j for j in range(len(G.E1)) if Xs[:, :, j].std(1).max() > 1e-10]
            b, H, _ = se._clogit(Xs[:, :, live], d.y[s], ridge=1e-6)
            rec["beta"] = G._named([G.E1[j] for j in live], b)
        out[f"{flag}={int(g)}"] = rec
    return out


def w_actor(d, within_project):
    lw = np.log(np.asarray(d.meta["n_burnin"].values, dtype=float))
    if not within_project:
        return (lw - lw.mean()) / lw.std()
    w = np.empty_like(lw)
    for p in np.unique(d.project):
        m = d.project == p
        w[m] = (lw[m] - lw[m].mean()) / lw[m].std()
    return w


def interacted(d, within_project):
    """S2 E5 on GitHub: X (eight E1 columns) plus the six network statistics x w_i."""
    w = w_actor(d, within_project)
    X = d.X[:, :, G._cols(G.E1)]
    Xi = X[:, :, [G.E1.index(c) for c in NET]] * w[d.actor][:, None, None]
    b, H, ll = se._clogit(np.concatenate([X, Xi], 2), d.y)
    se_ = np.sqrt(np.diag(np.linalg.inv(H)))
    names = G.E1 + [c + "_x_w" for c in NET]
    return {"beta": G._named(names, b), "se_naive": G._named(names, se_), "loglik": ll,
            "w": "std log n_burnin " + ("within project" if within_project else "over all actors"),
            "n_burnin_min": int(d.meta["n_burnin"].min())}


# ---------------------------------------------------------------------

def cmd_check(a):
    ok = True
    for u in G.UNITS:
        st = json.load(open(os.path.join(STORED, "main", f"{G.tag(u)}__nobots.json")))
        d = G.load(u, "nobots")
        assert st["n_actors"] == len(d.n) and st["n_events"] == int(d.n.sum()), u
        for piece, names in (("pooled_E1", G.E1), ("pooled_E5", G.E5)):
            mine = G.p_pooled(d, names)["beta"]
            diff = max(abs(mine[k] - v) for k, v in st["fits"][piece]["beta"].items())
            ok &= diff < 1e-6
            print(f"{u:28s} nobots {piece}: max |diff| vs stored {diff:.2e}")
    u = "rust-lang/rust"
    d = G.load(u, "primary")
    st = json.load(open(os.path.join(STORED, "boot_cheap", f"{G.tag(u)}__k00.json")))
    for g in (0, 1):
        db = G.resample(d, np.random.default_rng([seed0(u), 7, g]))
        e1 = G.p_pooled(db, G.E1)["beta"]
        sub = G.p_subgroup(db)
        d1 = max(abs(e1[k] - v) for k, v in st["boot"][g]["pooled_E1"]["beta"].items())
        d2 = max(abs(sub[k]["beta"][s] - v) for k in ("login_bot=0", "login_bot=1") if "beta" in st["boot"][g]["subgroup"][k]
                 for s, v in st["boot"][g]["subgroup"][k]["beta"].items())
        ok &= d1 < 1e-6 and d2 < 1e-6
        print(f"rust boot_cheap resample {g}: pooled E1 max |diff| {d1:.2e}; login_bot subgroups {d2:.2e}")
    print("CHECK PASSED" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


def cmd_rustext(a):
    u = "rust-lang/rust"
    fn = os.path.join(OUT, "rust_any_bot_ext.json")
    res = json.load(open(fn)) if os.path.exists(fn) else None
    d = G.load(u, "primary")
    if res is None:
        res = {"unit": u, "flag": "any_bot_ext", "manual_bots": G.MANUAL, "full": subgroup_on(d, "any_bot_ext"),
               "boot": [None] * G.B}
        # the frozen login_bot = 0 group, for comparison on the same data
        res["full_login_bot"] = G.p_subgroup(d)["login_bot=0"]
        save(res, fn)
    for g in range(G.B):
        if res["boot"][g] is not None:
            continue
        db = G.resample(d, np.random.default_rng([seed0(u), 7, g]))
        try:
            res["boot"][g] = subgroup_on(db, "any_bot_ext")
        except Exception:
            res["boot"][g] = {"error": traceback.format_exc(limit=3)}
        if g % 20 == 19:
            save(res, fn)
    save(res, fn)
    print("rustext done", fn)


def cmd_e5w(a):
    fn = os.path.join(OUT, "e5w_posthoc.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    for u in G.UNITS:
        d = None
        for within in ((False, True) if u == "all" else (False,)):
            k = f"{u}|{'within' if within else 'pooled'}"
            if k in res and "error" not in res[k]:
                continue
            d = d or G.load(u, "primary")
            t0 = time.time()
            try:
                r = interacted(d, within)
            except Exception:
                r = {"error": traceback.format_exc(limit=3)}
            r["seconds"] = round(time.time() - t0, 1); r["n_actors"] = len(d.n); r["n_events"] = int(d.n.sum())
            res[k] = r; save(res, fn)
            print(k, r["seconds"], "s", r.get("beta", {}).get("prior_edge"), flush=True)
    print("e5w done", fn)


def cmd_nobots_boot(a):
    units = a.units.split(",") if a.units else G.UNITS
    for u in units:
        fn = os.path.join(OUT, f"nobots_boot__{G.tag(u)}.json")
        res = json.load(open(fn)) if os.path.exists(fn) else None
        d = G.load(u, "nobots")
        if res is None:
            res = {"unit": u, "version": "nobots", "manual_bots": G.MANUAL, "n_actors": len(d.n),
                   "n_events": int(d.n.sum()), "removed": d.removed, "boot": [None] * G.B}
        assert res["n_actors"] == len(d.n) and res["manual_bots"]["sha256"] == G.MANUAL["sha256"], u
        t0 = time.time()
        for g in range(G.B):
            if res["boot"][g] is not None and all(G._ok(res["boot"][g].get(p)) for p in ("pooled_E1", "pooled_E5")):
                continue
            db = G.resample(d, np.random.default_rng([seed0(u), 7, g]))
            res["boot"][g] = {"pooled_E1": G.fit_piece("pooled_E1", db, seed=g),
                              "pooled_E5": G.fit_piece("pooled_E5", db, seed=g)}
            if g % 10 == 9:
                save(res, fn)
        save(res, fn)
        print(u, "nobots boot done", round(time.time() - t0, 1), "s", flush=True)


def _pct(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)) if len(v) else (None, None, 0)


def cmd_summarize(a):
    rows = []
    for u in G.UNITS:
        fn = os.path.join(OUT, f"nobots_boot__{G.tag(u)}.json")
        if not os.path.exists(fn):
            continue
        res = json.load(open(fn))
        st = json.load(open(os.path.join(STORED, "main", f"{G.tag(u)}__nobots.json")))["fits"]
        for piece, names in (("pooled_E1", G.E1), ("pooled_E5", G.E5)):
            for s in names:
                lo, hi, n = _pct([bt[piece]["beta"].get(s) if bt and G._ok(bt.get(piece)) else None for bt in res["boot"]])
                rows.append(["nobots_boot", u, piece, s, st[piece]["beta"][s], lo, hi, n])
    fn = os.path.join(OUT, "rust_any_bot_ext.json")
    if os.path.exists(fn):
        res = json.load(open(fn))
        for grp, rec in res["full"].items():
            for s, v in rec.get("beta", {}).items():
                lo, hi, n = _pct([bt[grp]["beta"].get(s) if bt and "beta" in bt.get(grp, {}) else None for bt in res["boot"]])
                rows.append(["rust_any_bot_ext", "rust-lang/rust", grp + f" ({rec['n_actors']} actors)", s, v, lo, hi, n])
        for s, v in res["full_login_bot"]["beta"].items():
            rows.append(["rust_any_bot_ext", "rust-lang/rust", "login_bot=0 (frozen, for comparison)", s, v, None, None, 0])
    fn = os.path.join(OUT, "e5w_posthoc.json")
    if os.path.exists(fn):
        for k, r in json.load(open(fn)).items():
            for s, v in r.get("beta", {}).items():
                rows.append(["e5w_posthoc", k.split("|")[0], "interacted, w " + k.split("|")[1], s, v,
                             v - 1.96 * r["se_naive"][s], v + 1.96 * r["se_naive"][s], "naive SE"])
    out = os.path.join(OUT, "g4_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "unit", "fit", "stat", "estimate", "lo95", "hi95", "n_resamples"])
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("check", cmd_check), ("rustext", cmd_rustext), ("e5w", cmd_e5w), ("summarize", cmd_summarize)):
        sub.add_parser(n).set_defaults(fn=f)
    p = sub.add_parser("nobots_boot"); p.add_argument("--units", default=None); p.set_defaults(fn=cmd_nobots_boot)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    a.fn(a)


if __name__ == "__main__":
    main()
