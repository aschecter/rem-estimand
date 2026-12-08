"""
sim_semisynth.py: work plan 2.1, the semi-synthetic choice-side generator.

Design (work plan Phase 2). The real GitHub choice sets, covariates and each
actor's real event count are kept. Actors get designed true slopes theta_i,
and each event's chosen alternative is redrawn from that actor's conditional
logit over the event's (real, sampled) choice set. No feedback: covariates do
not respond to the simulated choices.

Truths are exact, for each world (Phase 1, frame §3):
  E1  pooled pseudo-true value on these choice sets          (solve A.1)
  E2  unweighted mean of theta_i over actors with events
      (E2_n100: the same over actors with >= 100 events, the two-stage target)
  E3  pooled pseudo-true value within each label group
  E4  class slopes (S3 only; true class membership)
  E5  pseudo-true value of the pooled model with statistic x w_i
      interactions (w_i = standardized log burn-in activity)

Cells (frame §5; values are G2 defaults, see SIM_GRID):
  S1  homogeneous slopes
  S2  continuous slopes on the focal statistics; a share r2 of each focal
      slope's variance is explained by w_i
  S3  two classes with opposing focal slopes; class B is more active;
      a metadata label agrees with class at phi = rho
  S5  = S2 worlds, fit with the mixture (no new generator)
  S4  initiation side: separate (sim_rate_heterogeneity.py, work plan 2.6)

The generator form is the estimator's form for every cell (lessons log,
standing check 2, test A): a per-actor conditional logit on the fixed set.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from phase1_numcheck import solve_pooled, probs

HERE = os.path.dirname(os.path.abspath(__file__))
CHOICE_ROOT = os.path.join(HERE, "..", "outputs", "choice_api")
STATS = ["prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response"]
FOCAL = ["prior_edge", "popularity"]

# designed values (G2 defaults; not taken from earlier fits)
THETA_BAR = {"prior_edge": 1.0, "popularity": 0.5, "popularity_sq": 0.0,
             "four_cycle": 0.2, "target_age": -1.0, "response": 0.2}
SIM_GRID = {
    "S1": [dict()],
    "S2": [dict(sd=sd, r2=r2) for sd in (0.5, 1.0) for r2 in (0.0, 0.5, 0.9)],
    "S3": [dict(rho=rho) for rho in (0.0, 0.5, 0.9)],
}
S3_CLASS = {"A": {"prior_edge": 1.0, "popularity": 0.5},     # majority, lighter
            "B": {"prior_edge": -1.0, "popularity": -0.5}}   # minority, heavier
S3_SHARE_B = 0.20          # share of actors in class B (exact)
S3_EVENT_SHARE_B = 0.50    # B's share of events, held within +/- S3_EVENT_TOL (G2, 2026-11-10)
S3_EVENT_TOL = 0.02


@dataclass
class Base:
    X: np.ndarray          # (M, J, P) standardized log-scaled statistics
    actor: np.ndarray      # (M,) actor index 0..D-1, events grouped by actor
    n: np.ndarray          # (D,) model-period events per actor
    w: np.ndarray          # (D,) standardized log burn-in activity (E5 moderator)
    actors: list
    project: np.ndarray    # (D,) project per actor
    names: list = field(default_factory=lambda: list(STATS))


DEFAULT_REPOS = ("pytorch__pytorch", "home-assistant__core")     # G2, 2026-11-10


def load_base(repos=DEFAULT_REPOS) -> Base:
    """Real choice sets from one or more projects (account within project)."""
    Xs, acts, metas = [], [], []
    for r in repos:
        d = os.path.join(CHOICE_ROOT, r)
        df = pd.read_parquet(os.path.join(d, "choice_rows.parquet")).sort_values(["event_id", "chosen"],
                                                                                  ascending=[True, False])
        sizes = df.groupby("event_id").size()
        df = df[df.event_id.isin(sizes[sizes == 8].index)]
        df["akey"] = r + "|" + df.actor.astype(str)
        Xs.append(df); m = pd.read_csv(os.path.join(d, "actor_meta.csv"))
        m["akey"] = r + "|" + m.actor.astype(str); m["project"] = r; metas.append(m)
    df = pd.concat(Xs, ignore_index=True); meta = pd.concat(metas, ignore_index=True).set_index("akey")
    x = pd.DataFrame({"prior_edge": np.log1p(df.prior_edge), "popularity": np.log1p(df.popularity),
                      "four_cycle": np.log1p(df.four_cycle), "target_age": np.log1p(df.target_age_days),
                      "response": np.log1p(df.response)})
    # standardize within project (frame §5 inference: project-specific statistic means)
    x = x.groupby(df.project.values).transform(lambda c: (c - c.mean()) / c.std())
    x["popularity_sq"] = x.popularity ** 2
    x["popularity_sq"] = (x.popularity_sq - x.popularity_sq.mean()) / x.popularity_sq.std()
    ev = df[["project", "event_id", "akey"]].drop_duplicates(["project", "event_id"])
    M = len(ev)
    X = x[STATS].values.reshape(M, 8, len(STATS))
    codes, uniq = pd.factorize(ev.akey.values)
    order = np.argsort(codes, kind="stable")
    X, codes = X[order], codes[order]
    n = np.bincount(codes)
    nb = meta.loc[list(uniq), "n_burnin"].values.astype(float)
    w = np.log(nb); w = (w - w.mean()) / w.std()
    return Base(X=X, actor=codes, n=n, w=w, actors=list(uniq),
                project=meta.loc[list(uniq), "project"].values)


def _z(v):
    return (v - v.mean()) / v.std()


def _draw_B(z, k, tilt, rng):
    """k actors without replacement, P proportional to exp(tilt * z) (Gumbel top-k)."""
    g = tilt * z - np.log(-np.log(rng.random(len(z))))
    return np.argsort(-g)[:k]


def s3_classes(base: Base, rng) -> np.ndarray:
    """Class B: exactly S3_SHARE_B of actors, tilted toward heavy actors, with B's
    event share within S3_EVENT_TOL of S3_EVENT_SHARE_B (rejection)."""
    D = len(base.n); k = int(round(S3_SHARE_B * D)); z = _z(np.log(base.n))
    if getattr(base, "_s3_tilt", None) is None:      # calibrate the tilt once per base
        lo, hi, crng = 0.0, 6.0, np.random.default_rng(0)
        for _ in range(30):
            mid = (lo + hi) / 2
            sh = np.mean([base.n[_draw_B(z, k, mid, crng)].sum() / base.n.sum() for _ in range(200)])
            lo, hi = (mid, hi) if sh < S3_EVENT_SHARE_B else (lo, mid)
        base._s3_tilt = (lo + hi) / 2
    for _ in range(20000):
        idx = _draw_B(z, k, base._s3_tilt, rng)
        if abs(base.n[idx].sum() / base.n.sum() - S3_EVENT_SHARE_B) <= S3_EVENT_TOL:
            cls = np.zeros(D, int); cls[idx] = 1
            return cls
    raise RuntimeError("S3 class draw: no assignment within the event-share tolerance")


def make_world(base: Base, cell: str, pars: dict, seed: int, moderator=None) -> dict:
    """moderator (opt-in, 2026-11-30, ORM confirmation round C): a length-D per-actor array used
    in S2 in place of base.w (e.g. the 'z-world' of diagnose_logn.py, moderator = standardized
    log model-period count). Used as given; every random draw is the same as with base.w, so the
    world differs only through the moderator. Ignored outside S2. None (default) = base.w."""
    if moderator is not None:
        moderator = np.asarray(moderator, dtype=float)
        if moderator.shape != (len(base.n),):
            raise ValueError(f"moderator must have length D = {len(base.n)}")
    m_w = base.w if moderator is None else moderator
    rng = np.random.default_rng(seed)
    D, P = len(base.n), len(base.names)
    k = {nm: j for j, nm in enumerate(base.names)}
    theta = np.tile([THETA_BAR[nm] for nm in base.names], (D, 1)).astype(float)
    label = rng.integers(0, 2, D)          # metadata label; uninformative unless S3 sets it
    cls = np.zeros(D, int)
    if cell == "S2":
        sd, r2 = pars["sd"], pars["r2"]
        for nm in FOCAL:
            e = rng.normal(size=D)
            theta[:, k[nm]] += sd * (np.sqrt(r2) * m_w + np.sqrt(1 - r2) * _z(e))
    elif cell == "S3":
        cls = s3_classes(base, rng)
        for c, tag in ((0, "A"), (1, "B")):
            for nm, v in S3_CLASS[tag].items():
                theta[cls == c, k[nm]] = v
        # label agrees with class at phi = rho: copy class w.p. rho, else independent draw
        indep = (rng.random(D) < cls.mean()).astype(int)
        label = np.where(rng.random(D) < pars["rho"], cls, indep)
    elif cell != "S1":
        raise ValueError(cell)
    Tev = theta[base.actor]
    P_ = probs(base.X, Tev)
    y = (P_.cumsum(1) > rng.random((len(Tev), 1))).argmax(1)
    return dict(cell=cell, pars=pars, seed=seed, theta=theta, label=label, cls=cls, y=y)


def truths(base: Base, world: dict) -> dict:
    th, act = world["theta"], base.actor
    out = {"E1": solve_pooled(base.X, th[act]), "E2": th.mean(0),
           "E2_n100": th[base.n >= 100].mean(0)}     # what two_stage (min_events=100) targets
    for g in (0, 1):
        sel = world["label"][act] == g
        out[f"E3_label{g}"] = solve_pooled(base.X[sel], th[act][sel])
    if world["cell"] == "S3":
        for c in (0, 1):
            out[f"E4_class{c}"] = th[world["cls"] == c][0]
    Xa = np.concatenate([base.X, base.X * base.w[act][:, None, None]], 2)
    Ta = np.concatenate([th[act], np.zeros_like(th[act])], 1)
    e5 = solve_pooled(Xa, Ta)
    out["E5_intercept"], out["E5_slope_w"] = e5[: th.shape[1]], e5[th.shape[1]:]
    return out


def describe(base: Base, world: dict) -> dict:
    n, cls = base.n, world["cls"]
    return dict(actors=len(n), events=int(n.sum()), share_B=float(cls.mean()),
                event_share_B=float(n[cls == 1].sum() / n.sum()),
                label_class_phi=float(np.corrcoef(world["label"], cls)[0, 1]) if cls.std() > 0 else np.nan,
                y_chosen_first=float((world["y"] == 0).mean()))
