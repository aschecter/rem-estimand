"""GitHub fits and actor bootstrap (work plan 3.3-3.4; frame §6; frozen design_api.json).

Units: each of the four projects, and "all" (the four pooled, statistics
standardized within project, bootstrap stratified by project).

Data versions (one main task per unit x version):
  primary    all choosers, every action in history, log scaling
  nobots     choosers flagged platform-bot OR login-bot removed          (frame §6.1 bot sensitivity)
             (and accounts on the manual bot list, if any; see below)
  humanhist  history statistics without bot actions (*_h columns)        (frame §6.1 bot sensitivity)
  chooser10  choosers with >= 10 model-period events; selects on the
             outcome period and is reported as such                      (frame §6.1 chooser sensitivity)
  butts      Butts/Quintane share scaling                                (robustness; frame §9.6)

Pieces by version (each checkpointed; a task is complete only if all succeeded):
  primary    pooled_E1 (no out-in), pooled_E5 (with out-in), capped (c = 85th pct of n_i),
             subgroup (5 declared partitions), two_stage (>= 100 events; E2_n100),
             random_slope, random_slope_logn (E2), mixture K = 1..4 with 50 starts and the
             §6.2 stability rule, diag (first-order effective-sample concentration)
  nobots     pooled_E1, pooled_E5, random_slope, random_slope_logn, mixture (K = 1..4, 50 starts,
             stability rule, common slopes: exactly as in primary; added 2026-12-01; the
             decision: bots stay in the primary fits, the no-bots fits are a sensitivity; no bootstrap)
  humanhist, butts   pooled_E1, pooled_E5
  chooser10  random_slope, random_slope_logn, mixture

Bootstrap (B = 200 actors-within-project resamples of the primary version):
  boot_cheap  pooled_E1, pooled_E5, capped, subgroup, two_stage      4 chunks of 50 per unit
  boot_rs     random_slope, random_slope_logn                        20 chunks of 10 per unit
  boot_mix    mixture K = 2..4, warm start from the full-data fit plus 5 random starts,
              classes matched to the full-data classes               20 chunks of 10 per unit
              (needs the unit's complete primary main task in the same --out)

Common slopes (2026-11-20): is_pr and own_target (COMMON) get one slope shared by all mixture
classes and a fixed (non-random) slope in both random-slope fits; the six network statistics keep
class-specific / random slopes. Stored as `common` (mixture, per K) and `fixed` (random slopes),
apart from the class slopes / random-slope means in `beta`. Task files carry "common": COMMON;
a task file without it (written before the change) is refused rather than resumed.

Stored fields added 2026-11-30 (no estimate changes): mixture.actor_n and mixture.actor_flags
(platform_bot, login_bot, any_bot, core; aligned with mixture.actors and each K's partition);
two_stage.per_actor in main tasks (the per-actor fits behind the two-stage mean); "quick" in every
task header (True when written under GH_QUICK=1).

Manual bot list (2026-12-01): github_api/manual_bots.json, {"accounts": ["owner/repo|login", ...]},
read once at import; EMPTY by default, and with an empty list every fit is what it was before.
Entries are removed in the nobots version and set two stored flags next to the frozen ones:
manual_bot, and any_bot_ext = any_bot OR manual_bot. platform_bot / login_bot / any_bot and the five
subgroup partitions are unchanged; the *_h history statistics are built upstream and not touched.
Every task file carries "manual_bots": {"accounts", "sha256"}; a task file written under a different
list, or before the list existed, is refused (exit 5), like a file without the common-slope tag.

Stored fields added 2026-12-01 (no estimate changes):
  every task header       manual_bots {accounts, sha256}; removed (nobots only: actors and events
                          dropped, split into any_bot and manual-only)
  mixture                 actor_flags.manual_bot, actor_flags.any_bot_ext;
                          per K ari_vs_partition.manual_bot, ari_vs_partition.any_bot_ext
  diag                    per statistic share_manual_bot, share_any_bot_ext;
                          event_share.manual_bot, event_share.any_bot_ext
  boot_mix, per K         ari_full: ARI between the resample's partition and the full-data partition
                          on the resampled actors (a duplicated actor counts once per copy);
                          sizes, event_share: the resample's classes (hard partition), in the matched
                          order; full_sizes: the full-data classes of the resampled actors;
                          agree_matched: share of resampled actors whose matched class is their
                          full-data class

The target random-intercept refit (frame §6.1 robustness; coxme) is NOT here.

  python gh_fits.py run --mode main --task 0 --out /scratch/$USER/ormgh
  python gh_fits.py status  <out>
  python gh_fits.py collect <out> <dest> [--present-only]
  python gh_fits.py preflight <out>      (exit 6 if <out> holds task files this code would refuse)
"""
import argparse, csv, hashlib, json, os, sys, time, traceback
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import sim_estimators as se
from phase1_numcheck import probs, moments
from profile_choice_stats import scaled

ROOT = os.path.join(HERE, "..", "outputs", "choice_api")
REPOS = ["pytorch/pytorch", "home-assistant/core", "scikit-learn/scikit-learn", "rust-lang/rust"]
UNITS = REPOS + ["all"]
VERSIONS = ["primary", "nobots", "humanhist", "chooser10", "butts"]
E1 = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response", "is_pr", "own_target"]
E5 = E1 + ["out_in"]
# Target covariates with one slope for everyone (2026-11-20, decided after the pilot showed
# separation on them): a slope shared by all classes in the mixture, a fixed (non-random) slope in
# random_slope / random_slope_logn. The six network statistics keep class-specific / random slopes.
COMMON = ["is_pr", "own_target"]
VARY = [c for c in E1 if c not in COMMON]
CIDX = [E1.index(c) for c in COMMON]
PARTITIONS = ["platform_bot", "login_bot", "core", "activity_tier", "effort_high"]
QUICK = os.environ.get("GH_QUICK") == "1"
FAIL_TEST = os.environ.get("GH_FAIL")
MIX_STARTS = 2 if QUICK else 50
MIX_KS = (1, 2) if QUICK else (1, 2, 3, 4)
B = 200
CHUNKS = {"boot_cheap": 4, "boot_rs": 20, "boot_mix": 20}
PER_CHUNK = {m: (2 if QUICK else B // c) for m, c in CHUNKS.items()}
BOOT_MIX_RANDOM = 1 if QUICK else 5
MAX_ATTEMPTS = 3
MIN_SUB_EVENTS = 400            # a subgroup with fewer events is recorded as skipped (8 parameters)
PIECES = {"primary": ["pooled_E1", "pooled_E5", "capped", "subgroup", "two_stage", "diag",
                      "random_slope", "random_slope_logn", "mixture"],
          "nobots": ["pooled_E1", "pooled_E5", "random_slope", "random_slope_logn", "mixture"],
          "humanhist": ["pooled_E1", "pooled_E5"],
          "butts": ["pooled_E1", "pooled_E5"],
          "chooser10": ["random_slope", "random_slope_logn", "mixture"]}
BOOT_PIECES = {"boot_cheap": ["pooled_E1", "pooled_E5", "capped", "subgroup", "two_stage"],
               "boot_rs": ["random_slope", "random_slope_logn"], "boot_mix": ["mixture"]}
# Stored actor flags (mixture.actor_flags, diag shares). FLAGS0 are the frozen ones; the manual-list
# flags (2026-12-01) are reported next to them and are never part of PARTITIONS (the subgroup fits).
FLAGS0 = ("platform_bot", "login_bot", "any_bot", "core")
FLAGS_EXT = ("manual_bot", "any_bot_ext")
MANUAL_FILE = os.path.join(HERE, "github_api", "manual_bots.json")


def read_manual(fn=MANUAL_FILE):
    """The manual bot list: {"accounts": sorted unique "owner/repo|login" entries, "sha256": hash of
    that sorted list as JSON}. The note is not hashed. A malformed entry stops the program."""
    with open(fn, encoding="utf-8") as f:
        m = json.load(f)
    acc = m.get("accounts")
    if not isinstance(acc, list):
        raise ValueError(f"{fn}: 'accounts' must be a list")
    for a in acc:
        if not isinstance(a, str) or a.count("|") != 1 or a.split("|")[0] not in REPOS or not a.split("|")[1]:
            raise ValueError(f"{fn}: entry {a!r} is not 'owner/repo|login' with owner/repo one of {REPOS}")
    acc = sorted(set(acc))
    return {"accounts": acc, "sha256": hashlib.sha256(json.dumps(acc).encode("utf-8")).hexdigest()}


MANUAL = read_manual()          # read once; recorded in every task file


def stale_reason(res):
    """Why a task file must not be resumed or collected with this code and list (None if it may)."""
    if res.get("common") != COMMON:
        return f"written without the common slopes {COMMON} (before 2026-11-20)"
    mb = res.get("manual_bots")
    if not isinstance(mb, dict) or "sha256" not in mb:
        return "written before the manual bot list existed (no 'manual_bots' record, before 2026-12-01)"
    if mb["sha256"] != MANUAL["sha256"]:
        return (f"written under a different manual bot list: file {mb.get('accounts')} (sha256 {mb['sha256'][:12]}), "
                f"now {MANUAL['accounts']} (sha256 {MANUAL['sha256'][:12]})")
    return None


def tasks(mode):
    if mode == "main":
        return [(u, v) for u in UNITS for v in VERSIONS]
    return [(u, c) for u in UNITS for c in range(CHUNKS[mode])]


def tag(u):
    return u.replace("/", "__")


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

class Data:
    pass


def load(unit, version):
    """Events grouped by actor. X has the E5 columns; the E1 fits drop out_in."""
    repos = REPOS if unit == "all" else [unit]
    Xs, ys, keys, metas, dropped = [], [], [], [], 0
    for r in repos:
        d = os.path.join(ROOT, tag(r))
        df = pd.read_parquet(os.path.join(d, "choice_rows.parquet")).sort_values(["event_id", "chosen"],
                                                                                  ascending=[True, False])
        if QUICK:
            df = df[df.event_id.isin(df.event_id.drop_duplicates().iloc[::25])]
        if version == "humanhist":
            for c in ("popularity", "n_total", "four_cycle", "response"):
                df[c] = df[c + "_h"]
        sizes = df.groupby("event_id").size()
        dropped += int((sizes != 8).sum())
        df = df[df.event_id.isin(sizes[sizes == 8].index)].reset_index(drop=True)
        x = scaled(df, "butts" if version == "butts" else "log")       # standardized within project
        x["is_pr"] = df.is_pr.values.astype(float); x["own_target"] = df.own_target.values.astype(float)
        M = len(df) // 8
        assert (df.chosen.values.reshape(M, 8)[:, 0] == 1).all() and df.chosen.sum() == M
        Xs.append(x[E5].values.reshape(M, 8, len(E5)))
        # object arrays: pandas 3 returns Arrow-backed strings, which cannot be reshaped
        keys.append(np.asarray(r + "|" + df.actor.astype(str), dtype=object).reshape(M, 8)[:, 0])
        m = pd.read_csv(os.path.join(d, "actor_meta.csv"), dtype={"actor": str})
        m["akey"] = r + "|" + m.actor; m["project"] = r; metas.append(m)
    X = np.concatenate(Xs); key = np.concatenate(keys)
    meta = pd.concat(metas, ignore_index=True)
    for c in meta.columns:                                   # plain object strings on every pandas version
        if not pd.api.types.is_numeric_dtype(meta[c]) and not pd.api.types.is_bool_dtype(meta[c]):
            meta[c] = meta[c].astype(object)
    meta = meta.set_index("akey")
    # manual bot list (2026-12-01): extra flags; the frozen platform_bot / login_bot / any_bot are untouched
    missing = [a for a in MANUAL["accounts"] if a.split("|")[0] in repos and a not in meta.index]
    if missing:
        raise ValueError(f"manual bot list: {missing} not among the choosers in actor_meta.csv (typo?)")
    meta["manual_bot"] = np.asarray(meta.index.isin(list(MANUAL["accounts"])), dtype=int)
    meta["any_bot_ext"] = ((meta["any_bot"].values == 1) | (meta["manual_bot"].values == 1)).astype(int)
    keep = np.ones(len(key), bool)
    removed = None
    if version == "nobots":
        keep = meta.loc[key, "any_bot_ext"].values == 0
        ab = meta.loc[key, "any_bot"].values == 1
        ext = ~keep
        removed = {"actors_any_bot": int(len(set(key[ab]))), "events_any_bot": int(ab.sum()),
                   "actors_manual_only": int(len(set(key[ext & ~ab]))), "events_manual_only": int((ext & ~ab).sum()),
                   "manual_actors": sorted(set(key[ext & ~ab].tolist()))}
    if version == "chooser10":
        n_all = pd.Series(key).map(pd.Series(key).value_counts()).values
        keep = n_all >= (2 if QUICK else 10)
    X, key = X[keep], key[keep]
    codes, uniq = pd.factorize(key)
    o = np.argsort(codes, kind="stable")
    D_ = Data()
    D_.X, D_.actor = X[o], codes[o]
    D_.y = np.zeros(len(codes), dtype=int)                  # the chosen row is first in every set
    D_.actors = list(uniq); D_.n = np.bincount(codes)
    D_.meta = meta.loc[D_.actors]
    D_.project = np.asarray(D_.meta["project"], dtype=object)
    D_.dropped_sets = dropped
    D_.removed = removed
    return D_


def _shuffle_alternatives(X, rng):
    """The chosen row is first in every set. Estimators index y, so order is irrelevant; kept as is."""
    return X


# ---------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------

def _cols(names):
    return [E5.index(c) for c in names]


def _named(names, v):
    return {c: float(x) for c, x in zip(names, np.asarray(v))}


def p_pooled(d, names):
    X = d.X[:, :, _cols(names)]
    b, H, ll = se._clogit(X, d.y)
    return {"beta": _named(names, b), "se_naive": _named(names, np.sqrt(np.diag(np.linalg.inv(H)))),
            "loglik": ll, "cond": float(np.linalg.cond(H))}


def p_capped(d):
    X = d.X[:, :, _cols(E1)]
    c = float(np.quantile(d.n[d.n > 0], 0.85))
    b, _, _ = se._clogit(X, d.y, w=np.minimum(1.0, c / d.n[d.actor]))
    return {"beta": _named(E1, b), "c": c}


def p_subgroup(d):
    X = d.X[:, :, _cols(E1)]
    out = {}
    for part in PARTITIONS:
        lab = d.meta[part].values
        for g in np.unique(lab):
            s = lab[d.actor] == g
            rec = {"n_actors": int((lab == g).sum()), "n_events": int(s.sum())}
            if rec["n_events"] < MIN_SUB_EVENTS or rec["n_actors"] < 2:
                rec["skipped"] = "too few events or actors"
            else:
                Xs = X[s]
                live = [j for j in range(len(E1)) if Xs[:, :, j].std(1).max() > 1e-10]   # e.g. is_pr in review-only groups
                b, H, _ = se._clogit(Xs[:, :, live], d.y[s], ridge=1e-6)
                rec["beta"] = _named([E1[j] for j in live], b)
                rec["cond"] = float(np.linalg.cond(H))
            out[f"{part}={g}"] = rec
    return out


def p_two_stage(d, detail=False):
    if (d.n >= 100).sum() < 2:
        return {"n_actors": int((d.n >= 100).sum()), "skipped": "fewer than 2 actors with >= 100 events"}
    r = se.two_stage(d.X[:, :, _cols(E1)], d.y, d.actor)
    out = {"beta": _named(E1, r["E2"]), "beta_precision_weighted": _named(E1, r["E2_precision_weighted"]),
           "n_actors": int(r["two_stage_actors"]), "slope_var": _named(E1, r["two_stage_slope_var"])}
    if detail:
        out["per_actor"] = _two_stage_per_actor(d, r["E2"])
    return out


def _two_stage_per_actor(d, e2):
    """Stored field only (2026-11-30, main tasks): the per-actor fits behind se.two_stage, refit with
    its own min_events and ridge defaults so that the separation of single-actor fits can be read.
    Nothing here feeds any estimate; mean_matches_E2 confirms the refit is the same set of fits."""
    import inspect
    prm = inspect.signature(se.two_stage).parameters
    m_ev, ridge = prm["min_events"].default, prm["ridge"].default
    X = d.X[:, :, _cols(E1)]
    bounds = np.searchsorted(d.actor, np.arange(len(d.n) + 1))
    keep = [i for i in range(len(d.n)) if bounds[i + 1] - bounds[i] >= m_ev]
    Bk = np.array([se._clogit(X[bounds[i]:bounds[i + 1]], d.y[bounds[i]:bounds[i + 1]], ridge=ridge)[0] for i in keep])
    return {"columns": E1, "actors": [d.actors[i] for i in keep], "n": [int(d.n[i]) for i in keep],
            "beta": Bk.tolist(), "min_events": int(m_ev), "ridge": float(ridge),
            "mean_matches_E2": bool(np.allclose(Bk.mean(0), e2, rtol=0, atol=1e-8))}


def p_random_slope(d, logn, seed=0):
    """beta = random-slope means of the six statistics (VARY); fixed = the COMMON slopes;
    E2 = all eight columns (mean on VARY, fixed slope on COMMON); sd / gamma on VARY only."""
    X = d.X[:, :, _cols(E1)]
    kw = {"max_iter": 3} if QUICK else {}
    fn, tg = (se.random_slope_logn, "random_slope_logn") if logn else (se.random_slope, "random_slope")
    r = fn(X, d.y, d.actor, seed=seed, common=CIDX, **kw)
    out = {"beta": _named(VARY, r["E2"][r["random_cols"]]),
           "fixed": _named(COMMON, r[f"{tg}_fixed"]), "E2": _named(E1, r["E2"]),
           "sd": _named(VARY, r[f"{tg}_sd"]), "converged": bool(r[f"{tg}_converged"]),
           "fixed_columns": COMMON}
    if logn:
        out["gamma"] = _named(VARY, r["random_slope_logn_gamma"])
    return out


def p_mixture(d, seed=0):
    """Per K: beta = class slopes on VARY; common = the COMMON slopes shared by every class;
    class_weighted_mean on all eight columns (= the common slope on COMMON); n_par counts the
    common slopes once (BIC)."""
    X = d.X[:, :, _cols(E1)]
    r = se.mixture(X, d.y, d.actor, Ks=MIX_KS, starts=MIX_STARTS, seed=seed, common=CIDX)
    out = {}
    for K, f in r.items():
        part = np.asarray(f["partition"])
        V = f["varying_cols"]
        rec = {"loglik": float(f["loglik"]), "bic": float(f["bic"]), "pi": np.asarray(f["pi"]).tolist(),
               "beta": [_named(VARY, b[V]) for b in f["beta"]], "common": _named(COMMON, f["common"]),
               "common_columns": COMMON, "n_par": int(f["n_par"]), "n_near": int(f["n_near"]),
               "ari_min_near": float(f["ari_min_near"]), "stable": bool(f["ari_min_near"] >= 0.80),
               "partition": part.tolist(), "sizes": np.bincount(part, minlength=K).tolist(),
               "event_share": (np.bincount(part, weights=d.n, minlength=K) / d.n.sum()).tolist(),
               "class_weighted_mean": _named(E1, f["class_weighted_mean"]),
               "ari_vs_partition": {p: se._ari(part, d.meta[p].values) for p in PARTITIONS}}
        rec["ari_vs_partition"].update({p: se._ari(part, d.meta[p].values) for p in FLAGS_EXT})   # stored only
        out[str(K)] = rec
    out["actors"] = d.actors
    # stored fields only (2026-11-30): per-actor event counts and flags, aligned with `actors` and
    # `partition`, so that small or separated classes can be read without the data files
    out["actor_n"] = [int(v) for v in d.n]
    out["actor_flags"] = {p: [int(v) for v in d.meta[p].values] for p in FLAGS0 + FLAGS_EXT}
    return out


def p_diag(d):
    """First-order effective-sample weights at the pooled E1 estimate (frame §3 remark):
    who carries the pooled estimate's weight. A concentration diagnostic, not a predictor of E1."""
    X = d.X[:, :, _cols(E1)]
    b, _, _ = se._clogit(X, d.y)
    _, _, S = moments(X, probs(X, b))
    Iinv = np.linalg.inv(S.sum(0))
    D = len(d.n)
    out = {}
    for k, nm in enumerate(E1):
        w = np.bincount(d.actor, weights=S[:, :, k] @ Iinv[k], minlength=D)
        srt = np.sort(w)[::-1]
        rec = {f"top{int(q * 100)}pct_share": float(srt[:max(1, int(round(q * D)))].sum()) for q in (0.01, 0.05, 0.10)}
        rec["actors_for_50pct"] = int((np.cumsum(srt) < 0.5).sum() + 1)
        rec["lorenz"] = np.interp(np.linspace(0, 1, 21), np.arange(1, D + 1) / D, np.cumsum(np.sort(w))).round(4).tolist()
        for p in FLAGS0 + FLAGS_EXT:                  # FLAGS_EXT: stored fields added 2026-12-01
            rec[f"share_{p}"] = float(w[d.meta[p].values == 1].sum())
        rec["min_actor_weight"] = float(w.min())
        out[nm] = rec
    out["event_share"] = {p: float(d.n[d.meta[p].values == 1].sum() / d.n.sum()) for p in FLAGS0 + FLAGS_EXT}
    return out


def fit_piece(name, d, seed=0, detail=False):
    """detail=True (main tasks only) adds stored per-actor fields to two_stage; no estimate changes."""
    t0 = time.time()
    try:
        if FAIL_TEST == name and not os.environ.get("_GH_FAILED"):
            os.environ["_GH_FAILED"] = "1"; raise RuntimeError("forced failure (wiring test)")
        out = {"pooled_E1": lambda: p_pooled(d, E1), "pooled_E5": lambda: p_pooled(d, E5),
               "capped": lambda: p_capped(d), "subgroup": lambda: p_subgroup(d),
               "two_stage": lambda: p_two_stage(d, detail), "diag": lambda: p_diag(d),
               "random_slope": lambda: p_random_slope(d, False, seed),
               "random_slope_logn": lambda: p_random_slope(d, True, seed),
               "mixture": lambda: p_mixture(d, seed)}[name]()
    except Exception:
        out = {"error": traceback.format_exc(limit=4)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------

def resample(d, rng):
    """Draw actors with replacement within each project; duplicates become new actors."""
    D = len(d.n)
    pick = np.concatenate([rng.choice(np.flatnonzero(d.project == p), (d.project == p).sum(), replace=True)
                           for p in pd.unique(d.project)])
    bounds = np.searchsorted(d.actor, np.arange(D + 1))
    idx = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in pick])
    b = Data()
    b.X, b.y = d.X[idx], d.y[idx]
    b.actor = np.repeat(np.arange(D), d.n[pick]); b.n = d.n[pick]
    b.meta = d.meta.iloc[pick]; b.project = d.project[pick]; b.actors = [d.actors[i] for i in pick]
    b.pick = pick                          # full-data actor index of each resampled actor (stored fields only)
    return b


def boot_mixture(b, full, rng):
    """K = 2..4: EM from the full-data class and common slopes plus random starts, all with the
    COMMON slopes shared by the classes (se._mixture_em_common). Classes are matched to the full
    fit by the Hungarian method on squared distance over the class-varying columns (VARY) only;
    match_dist is each matched class's Euclidean distance on VARY."""
    from scipy.optimize import linear_sum_assignment
    X = b.X[:, :, _cols(E1)]
    V = [E1.index(c) for c in VARY]
    out = {}
    for K in [k for k in MIX_KS if k > 1]:
        fk = full[str(K)]
        ref = np.array([[c[nm] for nm in VARY] for c in fk["beta"]])          # (K, |VARY|)
        start = np.empty((K, len(E1)))
        start[:, V] = ref; start[:, CIDX] = [fk["common"][nm] for nm in COMMON]
        fits = [se._mixture_em_common(X, b.y, b.actor, K, None, CIDX, start=(start, np.asarray(fk["pi"])))]
        fits += [se._mixture_em_common(X, b.y, b.actor, K, rng, CIDX) for _ in range(BOOT_MIX_RANDOM)]
        best = max(fits, key=lambda f: f["loglik"])
        Bv = best["beta"][:, V]
        cost = ((Bv[None, :, :] - ref[:, None, :]) ** 2).sum(2)                # (ref class, fitted class)
        _, perm = linear_sum_assignment(cost)
        out[str(K)] = {"loglik": float(best["loglik"]), "pi": best["pi"][perm].tolist(),
                       "beta": [_named(VARY, x) for x in Bv[perm]],
                       "common": _named(COMMON, best["common"]),
                       "match_dist": np.sqrt(cost[np.arange(K), perm]).tolist(),
                       "warm_start_won": bool(best is fits[0]),
                       "class_weighted_mean": _named(E1, (best["pi"][:, None] * best["beta"]).sum(0))}
        # stored fields only (2026-12-01): does the resample reproduce the full-data partition?
        # Partitions over the resampled actors, each copy of a duplicated actor counted once.
        fpart = np.asarray(fk["partition"])[b.pick]                       # full-data class of each copy
        bpart = np.asarray(best["resp"]).argmax(1)                        # the resample's class
        relabel = np.empty(K, dtype=int); relabel[perm] = np.arange(K)    # fitted class -> matched class
        mpart = relabel[bpart]
        out[str(K)].update({"ari_full": se._ari(bpart, fpart),
                            "sizes": np.bincount(mpart, minlength=K).tolist(),
                            "event_share": (np.bincount(mpart, weights=b.n, minlength=K) / b.n.sum()).tolist(),
                            "full_sizes": np.bincount(fpart, minlength=K).tolist(),
                            "agree_matched": float((mpart == fpart).mean())})
    return out


# ---------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------

def _save(res, fn):
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    for i in range(5):
        try:
            os.replace(tmp, fn); return
        except PermissionError:
            if i == 4:
                raise
            time.sleep(0.2)


def task_file(mode, u, x):
    return f"{tag(u)}__{x}.json" if mode == "main" else f"{tag(u)}__k{x:02d}.json"


def _ok(rec):
    return rec is not None and "error" not in rec


def status_of(res):
    if res["mode"] == "main":
        return "complete" if all(_ok(res["fits"].get(p)) for p in PIECES[res["version"]]) else "partial"
    names = BOOT_PIECES[res["mode"]]
    boot = res.get("boot", [])
    ok = len(boot) == PER_CHUNK[res["mode"]] and all(bt is not None and all(_ok(bt.get(n)) for n in names) for bt in boot)
    return "complete" if ok else "partial"


def run(a):
    T = tasks(a.mode)
    k = a.task if a.task is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]) - 1
    if a.tasks_file:
        k = [int(x) for x in open(a.tasks_file).read().split()][k]
    u, x = T[k]
    odir = os.path.join(a.out, a.mode); os.makedirs(odir, exist_ok=True)
    fn = os.path.join(odir, task_file(a.mode, u, x))
    res = json.load(open(fn)) if os.path.exists(fn) else None
    why = stale_reason(res) if res is not None else None
    if why:
        # written before the common-slope change (2026-11-20), before the manual bot list (2026-12-01), or
        # under another manual list: do not resume it or mix it with new fits
        print("stale:", why, "; refusing", fn, "; move the old folder aside and use an empty --out"); sys.exit(5)
    if res is not None and res.get("status") == "complete":
        print("complete", fn); return
    t0 = time.time()
    version = x if a.mode == "main" else "primary"
    d = load(u, version)
    if res is None:
        res = {"mode": a.mode, "unit": u, "version": version, "chunk": None if a.mode == "main" else x,
               "n_actors": len(d.n), "n_events": int(d.n.sum()), "dropped_sets": d.dropped_sets,
               "attempts": {}, "status": "partial", "common": COMMON, "quick": QUICK,
               "manual_bots": MANUAL}
        if d.removed is not None:
            res["removed"] = d.removed
    res["runs"] = res.get("runs", 0) + 1
    seed0 = 20261116 + 1000 * UNITS.index(u)
    if a.mode == "main":
        fits = res.setdefault("fits", {})
        for p in PIECES[version]:
            if _ok(fits.get(p)) or res["attempts"].get(p, 0) >= MAX_ATTEMPTS:
                continue
            fits[p] = fit_piece(p, d, seed=seed0, detail=True)
            res["attempts"][p] = res["attempts"].get(p, 0) + 1
            _save(res, fn)
    else:
        names, n_b = BOOT_PIECES[a.mode], PER_CHUNK[a.mode]
        full = None
        if a.mode == "boot_mix":
            mf = os.path.join(a.out, "main", task_file("main", u, "primary"))
            mres = json.load(open(mf)) if os.path.exists(mf) else {}
            full = mres.get("fits", {}).get("mixture")
            if mres and stale_reason(mres):
                print("stale: the primary main task for", u, "was", stale_reason(mres), "; refusing", mf); sys.exit(5)
            if not _ok(full):
                print("waiting: the primary main task for", u, "has no mixture fit with common slopes yet; run main first")
                sys.exit(4)
            if full["actors"] != d.actors:
                print("stale: the primary main task's actors differ from this data load; refusing", mf); sys.exit(5)
        boot = res.setdefault("boot", [None] * n_b)
        for b in range(n_b):
            if boot[b] is not None and all(_ok(boot[b].get(n)) for n in names):
                continue
            key = str(b)
            if res["attempts"].get(key, 0) >= MAX_ATTEMPTS:
                continue
            g = x * n_b + b            # global resample index 0..B-1: the same resample in every mode
            rng = np.random.default_rng([seed0, 7, g])
            db = resample(d, rng)
            rec = boot[b] or {}
            for n in names:
                if _ok(rec.get(n)):
                    continue
                if n == "mixture":
                    t1 = time.time()
                    try:
                        rec[n] = boot_mixture(db, full, np.random.default_rng([seed0, 11, g]))
                    except Exception:
                        rec[n] = {"error": traceback.format_exc(limit=4)}
                    rec[n]["seconds"] = round(time.time() - t1, 1)
                else:
                    rec[n] = fit_piece(n, db, seed=g)
            boot[b] = rec
            res["attempts"][key] = res["attempts"].get(key, 0) + 1
            _save(res, fn)
    res["status"] = status_of(res)
    res["seconds_last_run"] = round(time.time() - t0, 1)
    _save(res, fn)
    print(res["status"], fn, res["seconds_last_run"], "s")
    if res["status"] != "complete":
        sys.exit(3)


# ---------------------------------------------------------------------
# Status and collection
# ---------------------------------------------------------------------

MODES = ["main", "boot_cheap", "boot_rs", "boot_mix"]


def scan(out):
    rows = []
    for mode in MODES:
        for u, x in tasks(mode):
            fn = os.path.join(out, mode, task_file(mode, u, x))
            res = None
            if os.path.exists(fn):
                try:
                    res = json.load(open(fn))
                except Exception:
                    rows.append(dict(mode=mode, unit=u, x=x, status="unreadable", res=None)); continue
            if res is None:
                rows.append(dict(mode=mode, unit=u, x=x, status="missing", res=None)); continue
            if stale_reason(res):              # never counted, resumed or collected with current results
                rows.append(dict(mode=mode, unit=u, x=x, status="stale", res=None, why=stale_reason(res))); continue
            st = status_of(res)
            if st == "partial":
                if mode == "main":
                    todo = [p for p in PIECES[res["version"]] if not _ok(res["fits"].get(p))]
                else:
                    names = BOOT_PIECES[mode]
                    todo = [str(b) for b, bt in enumerate(res.get("boot", []))
                            if bt is None or not all(_ok(bt.get(n)) for n in names)]
                if todo and all(res["attempts"].get(p, 0) >= MAX_ATTEMPTS for p in todo):
                    st = "exhausted"
            rows.append(dict(mode=mode, unit=u, x=x, status=st, res=res))
    return rows


def _flags(res):
    """Unconverged random-slope fits and unstable mixture K in one task."""
    out = []
    recs = [res.get("fits", {})] if res["mode"] == "main" else [bt for bt in res.get("boot", []) if bt]
    for fits in recs:
        for p in ("random_slope", "random_slope_logn"):
            if _ok(fits.get(p)) and not fits[p].get("converged", True):
                out.append(p + "_unconverged")
        if res["mode"] == "main" and _ok(fits.get("mixture")):
            out += [f"mixture_K{K}_unstable" for K, f in fits["mixture"].items()
                    if K.isdigit() and not f["stable"]]        # other keys: actors, actor_n, actor_flags, seconds
    return out


def summary_lines(rows):
    lines = [f"manual bot list: {MANUAL['accounts']} (sha256 {MANUAL['sha256'][:12]})"]
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        n = {s: sum(x["status"] == s for x in r) for s in ("complete", "partial", "exhausted", "missing", "unreadable", "stale")}
        fl = {}
        for x in r:
            for f in (_flags(x["res"]) if x["res"] else []):
                fl[f] = fl.get(f, 0) + 1
        lines.append(f"{mode}: {n['complete']}/{len(r)} complete, {n['partial']} partial, {n['exhausted']} exhausted, "
                     f"{n['missing']} missing, {n['unreadable']} unreadable, {n['stale']} stale; flags {fl}")
    st = [x for x in rows if x["status"] == "stale"]
    if st:
        lines.append(f"STALE: {len(st)} task file(s) were written by older code or under another manual bot list and are"
                     f" refused (exit 5), e.g. {st[0]['mode']} {st[0]['unit']} {st[0]['x']}: {st[0]['why']}."
                     " Move the folder aside and rerun into an empty one; resubmitting cannot fix them.")
    lines.append("ALL COMPLETE" if all(x["status"] == "complete" for x in rows) else
                 "NOT COMPLETE: resubmit the arrays to fill partial/missing tasks (boot_mix needs main first)")
    return lines


def status(a):
    print("\n".join(summary_lines(scan(a.out))))


def _long(w, head, fits, piece_filter=None):
    """Write one row per (piece, key, statistic) for the vector-valued results."""
    for p, f in fits.items():
        if not _ok(f) or (piece_filter and p not in piece_filter):
            continue
        if p == "subgroup":
            for g, rec in f.items():
                if isinstance(rec, dict) and "beta" in rec:
                    for s, v in rec["beta"].items():
                        w.writerow(head + [p, g, s, v])
        elif p == "mixture":
            for K, rec in f.items():
                if not K.isdigit():                  # actors, actor_n, actor_flags, seconds
                    continue
                for c, bc in enumerate(rec["beta"]):
                    for s, v in bc.items():
                        w.writerow(head + [p, f"K{K}_class{c}", s, v])
                    w.writerow(head + [p, f"K{K}_class{c}", "pi", rec["pi"][c]])
                for s, v in (rec.get("common") or {}).items():
                    w.writerow(head + [p, f"K{K}_common", s, v])
                for s, v in rec["class_weighted_mean"].items():
                    w.writerow(head + [p, f"K{K}_weighted_mean", s, v])
        elif p != "diag":
            for key in ("beta", "beta_precision_weighted", "sd", "gamma", "se_naive", "fixed", "E2"):
                for s, v in (f.get(key) or {}).items():
                    w.writerow(head + [p, key, s, v])


def collect(a):
    rows = scan(a.out)
    if a.present_only:
        rows = [x for x in rows if x["status"] != "missing"]
    os.makedirs(a.dest, exist_ok=True)
    op = lambda n: open(os.path.join(a.dest, n), "w", newline="", encoding="utf-8")
    with op("status.csv") as f:
        w = csv.writer(f); w.writerow(["mode", "unit", "task", "status", "runs", "seconds_last_run", "n_actors", "n_events", "flags"])
        for x in rows:
            r = x["res"] or {}
            w.writerow([x["mode"], x["unit"], x["x"], x["status"], r.get("runs"), r.get("seconds_last_run"),
                        r.get("n_actors"), r.get("n_events"), ";".join(_flags(r)) if r else ""])
    with op("est.csv") as fe, op("boot.csv") as fb, op("errors.csv") as fx, op("pieces.csv") as fp:
        we, wb, wx, wp = csv.writer(fe), csv.writer(fb), csv.writer(fx), csv.writer(fp)
        we.writerow(["unit", "version", "piece", "key", "stat", "value"])
        wb.writerow(["unit", "chunk", "b", "piece", "key", "stat", "value"])
        wx.writerow(["mode", "unit", "task", "piece", "error"])
        wp.writerow(["mode", "unit", "task", "piece", "seconds", "converged"])
        for x in rows:
            res = x["res"]
            if not res:
                continue
            if x["mode"] == "main":
                _long(we, [res["unit"], res["version"]], res.get("fits", {}))
                for p, f in res.get("fits", {}).items():
                    if "error" in f:
                        wx.writerow([x["mode"], x["unit"], x["x"], p, f["error"]])
                    wp.writerow([x["mode"], x["unit"], x["x"], p, f.get("seconds"), f.get("converged")])
            else:
                for b, bt in enumerate(res.get("boot", [])):
                    for p, f in (bt or {}).items():
                        if "error" in f:
                            wx.writerow([x["mode"], x["unit"], x["x"], f"{b}:{p}", f["error"]])
                        wp.writerow([x["mode"], x["unit"], x["x"], f"{b}:{p}", f.get("seconds"), f.get("converged")])
                    _long(wb, [res["unit"], x["x"], b], bt or {})
    # the primary main tasks carry partitions, stability and the diagnostic: keep them whole
    keep = {}
    for x in rows:
        if x["mode"] == "main" and x["res"]:
            fits = x["res"].get("fits", {})
            keep[f"{x['unit']}|{x['x']}"] = {p: fits[p] for p in ("mixture", "diag", "subgroup", "capped", "two_stage",
                                                                  "pooled_E1", "pooled_E5") if _ok(fits.get(p))}
    json.dump(keep, op("main_detail.json"))
    json.dump(MANUAL, op("manual_bots_used.json"))
    lines = summary_lines(scan(a.out))
    op("problems.txt").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def preflight(a):
    """Before submitting: refuse (exit 6) if <out> holds task files this code would refuse (exit 5)."""
    rows = scan(a.out)
    st = [x for x in rows if x["status"] == "stale"]
    print(f"manual bot list: {MANUAL['accounts']} (sha256 {MANUAL['sha256'][:12]}); out {a.out}")
    print(f"task files present: {sum(x['status'] not in ('missing',) for x in rows)}; stale: {len(st)}")
    for x in st[:10]:
        print(f"  stale {x['mode']} {x['unit']} {x['x']}: {x['why']}")
    if st:
        print("PREFLIGHT FAIL: move the folder aside (e.g. mv", a.out, a.out.rstrip("/") + "_old) and submit again")
        sys.exit(6)
    print("PREFLIGHT OK")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--task", type=int, default=None); p.add_argument("--tasks-file", default=None)
    p.add_argument("--out", required=True); p.set_defaults(fn=run)
    p = sub.add_parser("status"); p.add_argument("out"); p.set_defaults(fn=status)
    p = sub.add_parser("collect"); p.add_argument("out"); p.add_argument("dest")
    p.add_argument("--present-only", action="store_true"); p.set_defaults(fn=collect)
    p = sub.add_parser("preflight"); p.add_argument("out"); p.set_defaults(fn=preflight)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
