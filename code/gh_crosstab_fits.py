"""Subgroup fits for the best cross-tabulations of the declared partitions (frame §6.1 / §6.5, "E3").

For each unit with a stable K and each stable K: the best cross-tab under the "cells of at least 10 actors"
rule (ari_drop_small) and, where it differs, the best under "small cells merged" (ari_merge_small), both
from outputs/round_b/full/tables/meta_crosstab_best.csv (rank 1).  Every cell with >= 10 actors (and a merged
residual cell with >= 10 actors) gets a pooled E1 fit with gh_fits' own subgroup routine.  Cells under 10
actors are listed, not fitted.  Optional: actor bootstrap (same resamples as the main run) for cells with
>= 20 actors.

Usage (from code/):  PYTHONUTF8=1 OMP_NUM_THREADS=1 python gh_crosstab_fits.py [--boot] [--time-boot N]
Reads only; writes only under outputs/round_b/full/crosstab/.  Edits nothing existing.
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gh_fits as G
import sim_estimators as se

P = os.path.normpath(os.path.join(HERE, ".."))
FULL = os.path.join(P, "outputs", "round_b", "full")
OUT = os.path.join(FULL, "crosstab")
MERGED = "(cells < 10 merged)"
CELL_MIN, BOOT_MIN = 10, 20
RULES = {"ari_drop_small": "drop", "ari_merge_small": "merge"}
E1 = G.E1
CL = G._cols(E1)
SEL = ["prior_edge", "target_age"]


def ari(a, b):
    return float(adjusted_rand_score(np.asarray(a), np.asarray(b)))


def jl(fn):
    with open(fn, encoding="utf-8") as f:
        return json.load(f)


def cell_labels(meta, sub):
    return meta[list(sub)].astype(str).agg("|".join, axis=1).values


def fit_cell(X, y, na, ne):
    """The body of gh_fits.p_subgroup for one subgroup, plus naive SEs and the sample counts."""
    rec = {"n_actors": int(na), "n_events": int(ne)}
    if ne < G.MIN_SUB_EVENTS or na < 2:
        rec["skipped"] = "too few events or actors"
        return rec
    live = [j for j in range(len(E1)) if X[:, :, j].std(1).max() > 1e-10]
    b, H, _ = se._clogit(X[:, :, live], y, ridge=1e-6)
    names = [E1[j] for j in live]
    rec["beta"] = G._named(names, b)
    rec["se_naive"] = G._named(names, np.sqrt(np.diag(np.linalg.inv(H))))
    rec["cond"] = float(np.linalg.cond(H))
    return rec


# ---------------------------------------------------------------------------------------------
def plan():
    best = pd.read_csv(os.path.join(FULL, "tables", "meta_crosstab_best.csv"))
    best = best[(best.stable) & (best["rank"] == 1) & (best.rule.isin(RULES))]
    items = []                                            # (unit, K, rule, subset, ari_csv)
    for (u, K), g in best.groupby(["unit", "K"], sort=False):
        drop = g[g.rule == "ari_drop_small"].iloc[0]
        mer = g[g.rule == "ari_merge_small"].iloc[0]
        items.append((u, int(K), "drop", drop.subset, float(drop.ari)))
        if mer.subset != drop.subset:
            items.append((u, int(K), "merge", mer.subset, float(mer.ari)))
        else:
            items.append((u, int(K), "merge(=drop)", mer.subset, float(mer.ari)))   # same cross-tab; ARI differs by rule
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", action="store_true")
    ap.add_argument("--time-boot", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    items = plan()
    cells_csv = pd.read_csv(os.path.join(FULL, "tables", "meta_crosstab_cells.csv"), dtype={"cell": str})
    checks = []
    fits_rows, vs_rows, unfit_rows = [], [], []
    xt_info = {}                                           # (unit, subset) -> dict with cells, fits
    D = {}
    t_start = time.time()
    units = list(dict.fromkeys(i[0] for i in items))
    for u in units:
        d = G.load(u, "primary"); D[u] = d
        main_json = jl(os.path.join(FULL, "gh", "main", f"{G.tag(u)}__primary.json"))["fits"]
        mx = main_json["mixture"]
        assert list(mx["actors"]) == list(d.actors), f"{u}: mixture actors differ from data load"
        assert (np.array(mx["actor_n"]) == d.n).all()
        Xe = d.X[:, :, CL]
        # --- decide the cross-tabs of this unit, fit each once
        subs = list(dict.fromkeys(i[3] for i in items if i[0] == u))
        for sub in subs:
            parts = sub.split(" x ")
            lab = cell_labels(d.meta, parts)
            vc = pd.Series(lab).value_counts()
            big = [c for c, n in vc.items() if n >= CELL_MIN]
            small = [c for c, n in vc.items() if n < CELL_MIN]
            n_small_actors = int(vc[small].sum()) if small else 0
            cellname = np.array([x if x in big else MERGED for x in lab], dtype=object)   # label used by the merge rule
            fit_names = list(big)
            if n_small_actors >= CELL_MIN:
                fit_names.append(MERGED)
            cellfits = {}
            for c in fit_names:
                s = cellname[d.actor] == c
                na = int((cellname == c).sum())
                cellfits[c] = fit_cell(Xe[s], d.y[s], na, int(s.sum()))
            xt_info[(u, sub)] = dict(parts=parts, lab=lab, cellname=cellname, big=big, small=small, fit=cellfits,
                                     vc=vc, n_small_actors=n_small_actors)
            # check against the cell table: counts, events
            for c, n in vc.items():
                ev = int(d.n[lab == c].sum())
                hit = cells_csv[(cells_csv.unit == u) & (cells_csv.subset == sub) & (cells_csv.cell == c)]
                for _, h in hit.drop_duplicates(["K", "cell"]).iterrows():
                    checks.append(dict(unit=u, crosstab=sub, cell=c, K=int(h.K), actors_mine=int(n), actors_table=int(h.actors),
                                       events_mine=ev, events_table=int(h.events),
                                       ok=bool(n == h.actors and ev == h.events)))
            # single-partition cross-tab: compare with the stored fits.subgroup
            if len(parts) == 1:
                for c in big:
                    key = f"{parts[0]}={c}"
                    st = main_json["subgroup"].get(key)
                    f = cellfits[c]
                    if st is None:
                        checks.append(dict(unit=u, crosstab=sub, cell=c, stored_key=key, ok=False, note="no stored key"))
                        continue
                    row = dict(unit=u, crosstab=sub, cell=c, stored_key=key, n_actors_mine=f["n_actors"],
                               n_actors_stored=st["n_actors"], n_events_mine=f["n_events"], n_events_stored=st["n_events"])
                    if "beta" in f and "beta" in st:
                        dif = max(abs(f["beta"][k] - st["beta"][k]) for k in st["beta"])
                        row.update(prior_edge_mine=f["beta"]["prior_edge"], prior_edge_stored=st["beta"]["prior_edge"],
                                   max_abs_diff_all_coef=dif, cond_mine=f["cond"], cond_stored=st["cond"],
                                   ok=bool(dif < 1e-5 and f["n_actors"] == st["n_actors"] and f["n_events"] == st["n_events"]))
                    else:
                        row.update(ok=bool(("beta" in f) == ("beta" in st)), note="skipped in both" if "beta" not in f else "")
                    checks.append(row)
        # --- also run gh_fits.p_subgroup itself on every single partition to confirm the stored values (all cells)
        for part_ in G.PARTITIONS:                       # my cell routine on every single-partition cell vs the stored fits
            lab_ = d.meta[part_].values
            for g_ in np.unique(lab_):
                st = main_json["subgroup"][f"{part_}={g_}"]
                s_ = lab_[d.actor] == g_
                f = fit_cell(Xe[s_], d.y[s_], int((lab_ == g_).sum()), int(s_.sum()))
                if "beta" in f and "beta" in st:
                    dif = max(abs(f["beta"][k] - st["beta"][k]) for k in st["beta"])
                    okk = bool(dif < 1e-5 and set(f["beta"]) == set(st["beta"]))
                    pe, pes = f["beta"]["prior_edge"], st["beta"]["prior_edge"]
                else:
                    dif, okk, pe, pes = np.nan, ("beta" in f) == ("beta" in st), np.nan, np.nan
                checks.append(dict(unit=u, crosstab="(all single-partition cells)", cell=f"{part_}={g_}", stored_key=f"{part_}={g_}",
                                   n_actors_mine=f["n_actors"], n_actors_stored=st["n_actors"], prior_edge_mine=pe,
                                   prior_edge_stored=pes, max_abs_diff_all_coef=dif, ok=okk))
        d_sub = G.p_subgroup(d)
        for k, st in main_json["subgroup"].items():
            if k == "seconds":
                continue
            same = (st.get("beta") is None and d_sub[k].get("beta") is None) or (
                st.get("beta") is not None and d_sub[k].get("beta") is not None and
                max(abs(st["beta"][c] - d_sub[k]["beta"][c]) for c in st["beta"]) < 1e-9)
            checks.append(dict(unit=u, crosstab="(p_subgroup rerun)", cell=k, stored_key=k, ok=bool(same)))

    # --- ARI per (unit, K, rule), classes, vs-class tables
    summary = []
    for (u, K, rule, sub, ari_csv) in items:
        d = D[u]
        main_json = jl(os.path.join(FULL, "gh", "main", f"{G.tag(u)}__primary.json"))["fits"]
        mx = main_json["mixture"]; mK = mx[str(K)]
        part = np.array(mK["partition"]); X = xt_info[(u, sub)]
        lab = X["lab"]
        vc = X["vc"]
        inb = np.isin(lab, X["big"])
        rkey = "drop" if rule == "drop" else "merge"
        if rkey == "drop":
            a_me = ari(part[inb], lab[inb])
        else:
            a_me = ari(part, X["cellname"])
        checks.append(dict(unit=u, K=K, crosstab=sub, rule=rule, ari_mine=a_me, ari_table=ari_csv,
                           ok=bool(abs(a_me - ari_csv) < 1e-9)))
        cl_beta = [{k: float(v) for k, v in b.items()} for b in mK["beta"]]          # six varying columns, per class
        cn = np.array([c for c in X["cellname"]], dtype=object)
        pe_cells, rows_cells = [], []
        for c, f in X["fit"].items():
            sel = cn == c
            cnt = np.bincount(part[sel], minlength=K)
            for k in range(K):
                vs_rows.append(dict(unit=u, K=K, rule=rule, crosstab=sub, kind="count", cell=c, cls=k, n_actors=int(cnt[k]),
                                    stat="", cell_est="", class_est="", extra=""))
            modal = int(cnt.argmax()); share = cnt[modal] / cnt.sum()
            for st in SEL:
                ce = f.get("beta", {}).get(st, np.nan)
                wm = float(sum(cnt[k] * cl_beta[k][st] for k in range(K)) / cnt.sum())
                vs_rows.append(dict(unit=u, K=K, rule=rule, crosstab=sub, kind="cell_vs_class", cell=c, cls=modal,
                                    n_actors=int(cnt.sum()), stat=st, cell_est=ce, class_est=cl_beta[modal][st],
                                    extra=f"modal_share={share:.3f}; actor_weighted_class_mean={wm:.4f}"))
        # cells not fitted (under 10 actors, and not part of a fitted merged cell)
        for c in X["small"]:
            sel = lab == c
            cnt = np.bincount(part[sel], minlength=K)
            unfit_rows.append(dict(unit=u, K=K, rule=rule, crosstab=sub, cell=c, n_actors=int(sel.sum()),
                                   n_events=int(d.n[sel].sum()), class_counts=str(cnt.tolist()),
                                   note="in merged residual cell (fitted)" if MERGED in X["fit"] else "under 10 actors; not fitted"))
        # ranges on prior_edge, target_age
        fitted = {c: f for c, f in X["fit"].items() if "beta" in f}
        for st in SEL:
            cv = [f["beta"][st] for f in fitted.values() if st in f["beta"]]
            cls_all = [b[st] for b in cl_beta]
            cls_ge10 = [cl_beta[k][st] for k in range(K) if mK["sizes"][k] >= 10]
            rs = main_json["random_slope"]["beta"][st]
            summary.append(dict(unit=u, K=K, rule=rule, crosstab=sub, stat=st, n_cells_fitted=len(cv),
                                cell_range=(max(cv) - min(cv)) if len(cv) > 1 else np.nan,
                                class_range_all=max(cls_all) - min(cls_all),
                                class_range_ge10=(max(cls_ge10) - min(cls_ge10)) if len(cls_ge10) > 1 else np.nan,
                                class_sizes=str(list(mK["sizes"])),
                                pooled_E1=main_json["pooled_E1"]["beta"][st], random_slope_mean=rs))
    # --- fits long table (one set of rows per (unit, crosstab)); K / rule listed
    boot = {}
    if a.boot or a.time_boot:
        boot = run_boot(D, xt_info, a.time_boot if a.time_boot else G.B, timing_only=bool(a.time_boot))
    for (u, sub), X in xt_info.items():
        Ks = sorted({i[1] for i in items if i[0] == u and i[3] == sub})
        rules = sorted({i[2].replace("(=drop)", "") for i in items if i[0] == u and i[3] == sub})
        Ks_s = ";".join(map(str, Ks)); rules_s = ";".join(rules)
        for c, f in X["fit"].items():
            base = dict(unit=u, K=Ks_s, rule=rules_s, crosstab=sub, cell=c, n_actors=f["n_actors"], n_events=f["n_events"])
            if "beta" not in f:
                fits_rows.append(dict(base, stat="skipped", estimate=np.nan, note=f["skipped"]))
                continue
            for k in E1:
                if k in f["beta"]:
                    bt = boot.get((u, sub, c, k))
                    r = dict(base, stat=k, estimate=f["beta"][k], se_naive=f["se_naive"][k])
                    if bt is not None and len(bt):
                        r.update(boot_lo=float(np.percentile(bt, 2.5)), boot_hi=float(np.percentile(bt, 97.5)), boot_n=len(bt))
                    fits_rows.append(r)
                else:
                    fits_rows.append(dict(base, stat=k, estimate=np.nan, note="constant column in this cell (dropped)"))
            fits_rows.append(dict(base, stat="cond", estimate=f["cond"]))
        for c in X["small"]:
            sel = X["lab"] == c
            if MERGED in X["fit"]:
                continue
            fits_rows.append(dict(unit=u, K=Ks_s, rule=rules_s, crosstab=sub, cell=c, n_actors=int(sel.sum()),
                                  n_events=int(D[u].n[sel].sum()), stat="not_fitted", estimate=np.nan,
                                  note="under 10 actors"))
    cols = ["unit", "K", "rule", "crosstab", "cell", "n_actors", "n_events", "stat", "estimate", "se_naive", "boot_lo", "boot_hi",
            "boot_n", "note"]
    pd.DataFrame(fits_rows).reindex(columns=cols).to_csv(os.path.join(OUT, "crosstab_fits.csv"), index=False)
    VS = pd.DataFrame(vs_rows)
    SM = pd.DataFrame(summary)
    VS.to_csv(os.path.join(OUT, "crosstab_vs_classes.csv"), index=False)
    SM.to_csv(os.path.join(OUT, "crosstab_ranges.csv"), index=False)
    pd.DataFrame(unfit_rows).to_csv(os.path.join(OUT, "crosstab_cells_not_fitted.csv"), index=False)
    CK = pd.DataFrame(checks)
    CK.to_csv(os.path.join(OUT, "crosstab_checks.csv"), index=False)
    write_md(items, xt_info, D, VS, SM, pd.DataFrame(unfit_rows), CK, boot, time.time() - t_start)
    print("checks ok:", int(CK.ok.sum()), "of", len(CK), "; failed:", int((~CK.ok).sum()))
    print("seconds", round(time.time() - t_start, 1))


# ---------------------------------------------------------------------------------------------
def run_boot(D, xt_info, nB, timing_only=False):
    """Same resamples as the main run (resample(d, default_rng([seed0, 7, g])), g = 0..nB-1). Returns
    {(unit, crosstab, cell, stat): array of resample estimates}."""
    out = {}
    for u in D:
        d = D[u]
        seed0 = 20261116 + 1000 * G.UNITS.index(u)
        xs = {k: v for k, v in xt_info.items() if k[0] == u}
        todo = {k: [c for c, f in v["fit"].items() if f["n_actors"] >= BOOT_MIN and "beta" in f] for k, v in xs.items()}
        if not any(todo.values()):
            continue
        t0 = time.time()
        for g in range(nB):
            rng = np.random.default_rng([seed0, 7, g])
            db = G.resample(d, rng)
            Xb = db.X[:, :, CL]
            for k, cl in todo.items():
                cellb = xs[k]["cellname"][db.pick]            # a resampled actor keeps its original cell
                for c in cl:
                    s = cellb[db.actor] == c
                    na = int((cellb == c).sum()); ne = int(s.sum())
                    if na < 2 or ne < G.MIN_SUB_EVENTS:
                        continue
                    f = fit_cell(Xb[s], db.y[s], na, ne)
                    for st, v in f["beta"].items():
                        out.setdefault((u, k[1], c, st), []).append(v)
        dt = time.time() - t0
        print(f"boot {u}: {nB} resamples, {dt:.1f}s, {dt / nB:.2f}s per resample", flush=True)
        out[("__time__", u)] = dt / nB
    if timing_only:
        return {k: np.array([]) for k in out if k[0] != "__time__"}
    return {k: np.array(v) for k, v in out.items() if k[0] != "__time__"}


# ---------------------------------------------------------------------------------------------
def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_md(items, xt_info, D, VS, SM, UF, CK, boot, secs):
    L = ["# Cross-tabulation subgroup fits (frame §6.1 / §6.5, E3)", "",
         "Generated by `code/gh_crosstab_fits.py`. Best cross-tab per stable K from `tables/meta_crosstab_best.csv` (rank 1): "
         "`drop` = cells of at least 10 actors only (ARI over actors in those cells); `merge` = small cells pooled into a residual "
         "cell (ARI over all actors). A cross-tab that is best for several K, or under both rules, is fitted once. Pooled E1 "
         "conditional logit per cell with `gh_fits` routine (ridge 1e-6, skip under 400 events). Slopes are on the project-standardized "
         "scale of the main run. Naive SEs are model-based (not cluster-robust); intervals, where present, are actor-bootstrap "
         "percentile 95% from the main run's resamples. Class slopes are the stored mixture class slopes.", "",
         f"Checks (`crosstab_checks.csv`): {int(CK.ok.sum())} of {len(CK)} pass.", ""]
    for u in D:
        L += [f"## {u}", ""]
        d = D[u]
        for (uu, K, rule, sub, ari_csv) in [i for i in items if i[0] == u]:
            X = xt_info[(u, sub)]
            mK = jl(os.path.join(FULL, "gh", "main", f"{G.tag(u)}__primary.json"))["fits"]["mixture"][str(K)]
            L += [f"### K = {K}, rule {rule}: {sub} (ARI with mixture partition {ari_csv:.3f}); mixture class sizes {list(mK['sizes'])}", ""]
            L += ["| cell | actors | events | prior_edge | (naive SE) | target_age | modal class (share) | prior_edge class slope | target_age class slope | cell x class counts |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for c, f in X["fit"].items():
                v = VS[(VS.unit == u) & (VS.K == K) & (VS.rule == rule) & (VS.crosstab == sub) & (VS.cell == c)]
                cnt = v[v.kind == "count"].sort_values("cls").n_actors.tolist()
                cv = v[v.kind == "cell_vs_class"].set_index("stat")
                modal = int(cv.cls.iloc[0]) if len(cv) else ""
                share = cv.extra.iloc[0].split(";")[0].replace("modal_share=", "") if len(cv) else ""
                def iv(st):
                    b = f.get("beta", {})
                    if st not in b:
                        return ""
                    r = fmt(b[st], 2)
                    bl = boot.get((u, sub, c, st))
                    if bl is not None and len(bl):
                        r += f" [{np.percentile(bl, 2.5):.2f}, {np.percentile(bl, 97.5):.2f}] (n={len(bl)})"
                    return r
                if "beta" in f:
                    L.append(f"| {c} | {f['n_actors']} | {f['n_events']} | {iv('prior_edge')} | {fmt(f['se_naive']['prior_edge'], 2)} | {iv('target_age')} | "
                             f"{modal} ({share}) | {fmt(cv.loc['prior_edge', 'class_est'], 2)} | {fmt(cv.loc['target_age', 'class_est'], 2)} | {cnt} |")
                else:
                    L.append(f"| {c} | {f['n_actors']} | {f['n_events']} | skipped ({f['skipped']}) |  |  |  |  |  | {cnt} |")
            uf = UF[(UF.unit == u) & (UF.K == K) & (UF.rule == rule) & (UF.crosstab == sub)]
            if len(uf):
                L += ["", "Cells under 10 actors: " + "; ".join(f"{r.cell}: {r.n_actors} actors, {r.n_events} events, classes {r.class_counts}"
                                                                 + ("" if r.note.startswith("under") else " (inside merged residual cell)") for r in uf.itertuples())]
            L.append("")
            L += ["Class slopes: " + "; ".join(f"class {k}: prior_edge {mK['beta'][k]['prior_edge']:.2f}, target_age {mK['beta'][k]['target_age']:.2f}"
                                               for k in range(K)), ""]
            sm = SM[(SM.unit == u) & (SM.K == K) & (SM.rule == rule) & (SM.crosstab == sub)]
            for r in sm.itertuples():
                L.append(f"- {r.stat}: range over {r.n_cells_fitted} fitted cell(s) {fmt(r.cell_range)}; range over classes {fmt(r.class_range_all)} "
                         f"(classes of 10+ actors {fmt(r.class_range_ge10)}); pooled E1 {r.pooled_E1:.3f}; random-slope mean {r.random_slope_mean:.3f}")
            L.append("")
    L += ["", f"Run time {secs:.0f} s."]
    with open(os.path.join(OUT, "crosstab.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
