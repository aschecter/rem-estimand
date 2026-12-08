"""
build_choice_data_api.py

ORM estimand paper, work plan 3.1: build choice rows for one project from the
GitHub API pull (code/github_api/pull_repo.py).

Rules are read from code/github_api/design_api.json; the defaults there are
frozen at gate G3 (2026-11-09).
  - Choice actions: conversation comments and reviews (per-PR reviews endpoint).
    Review comments are not used (G3, 2026-11-09).
  - Bots (platform type Bot on any action/opening, or the login heuristic) stay
    as choosers. History statistics are saved twice: with every action, and with
    bot actions removed from the target-side counts (*_h columns).
  - Sessions: an account's consecutive actions on one target within
    session_gap_minutes are one action, timed at the first.
  - History: every action plus the opening of each target (author, created_at).
    Closes and merges change a target's state only.
  - Risk sets, sampled uniformly (7 alternatives):
      comment: targets open at t, plus targets closed in the past 30 days that
               had activity in [t-30d, t)
      review:  PRs open at t
  - Actor unit: account within project. Choosers: >= chooser_min actions in the
    burn-in.
  - Every statistic uses history strictly before t; events sharing a second
    see only earlier seconds.

Raw counts are saved; scaling (log primary, Butts robustness) happens later.

Usage:
  python build_choice_data_api.py OWNER/REPO [--start --burnin-end --end --chooser-min]
"""
from __future__ import annotations
import argparse, json, os, re, time
from collections import defaultdict
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PULL_DIR = os.path.join(HERE, "..", "outputs", "github_api")
OUT_ROOT = os.path.join(HERE, "..", "outputs", "choice_api")
DESIGN = os.path.join(HERE, "github_api", "design_api.json")
SEED = 20261106
N_ALT = 7
RECENT_DAYS = 30
BOT_LOGIN = re.compile(r"(\[bot\]$|bot$|-bot\b|robot|-ci$|^bors$|automation)", re.I)
SEVERE_LABEL = re.compile(r"(priority|severity|critical|blocker|regression|\bp0\b|\bp1\b|high.?pri|urgent)", re.I)
CORE = {"OWNER", "MEMBER", "COLLABORATOR"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def secs(s):
    return pd.to_datetime(s, utc=True, errors="coerce").astype("int64") // 10**9


def load(repo_dir):
    def rd(n):
        f = os.path.join(repo_dir, f"{n}.csv")
        if n == "review_comments" and not os.path.exists(f):   # skipped in the pull
            return pd.DataFrame(columns=["id", "number", "review_id", "author", "author_type",
                                         "author_association", "created_at"])
        return pd.read_csv(f)
    tg = rd("targets").drop_duplicates("number", keep="last")
    cm = rd("comments").drop_duplicates("id")
    rc = rd("review_comments").drop_duplicates("id")
    rv = rd("reviews").drop_duplicates("id")
    return tg, cm, rc, rv


def actions_table(cm, rc, rv, gap_min):
    a1 = pd.DataFrame({"t": secs(cm.created_at), "actor": cm.author, "atype": cm.author_type,
                       "assoc": cm.author_association, "number": cm.number, "kind": "comment"})
    a2 = pd.DataFrame({"t": secs(rv.submitted_at), "actor": rv.author, "atype": rv.author_type,
                       "assoc": rv.author_association, "number": rv.number, "kind": "review"})
    a = pd.concat([a1, a2], ignore_index=True).dropna(subset=["actor", "number", "t"])
    a["number"] = a["number"].astype(int)
    a = a.sort_values(["actor", "number", "t"]).reset_index(drop=True)
    same = (a.actor == a.actor.shift()) & (a.number == a.number.shift())
    new_session = ~same | ((a.t - a.t.shift()) > gap_min * 60)
    n_before = len(a)
    a = a[new_session.values].sort_values("t", kind="stable").reset_index(drop=True)
    return a, n_before


def build(repo, cfg, args):
    repo_dir = os.path.join(args.pull_dir or PULL_DIR, repo.replace("/", "__"))
    tg, cm, rc, rv = load(repo_dir)
    t_start, t_burn, t_end = (int(pd.Timestamp(x, tz="UTC").timestamp())
                              for x in (args.start, args.burnin_end, args.end))
    t_end += 86399
    acts, n_raw = actions_table(cm, rc, rv, cfg["session_gap_minutes"])
    acts = acts[(acts.t >= t_start) & (acts.t <= t_end)]
    known = set(tg.number)
    n_unmatched = int((~acts.number.isin(known)).sum())
    acts = acts[acts.number.isin(known)].reset_index(drop=True)
    log(f"{repo}: {n_raw:,} raw actions -> {len(acts):,} after sessions/window ({n_unmatched} on unknown targets dropped)")

    # targets
    tg = tg.copy()
    tg["c"] = secs(tg.created_at)
    tg["x"] = secs(tg.closed_at).where(tg.closed_at.notna(), np.iinfo(np.int64).max)
    T = {r.number: r for r in tg.itertuples(index=False)}
    order = tg.sort_values("c")
    pools = {"comment": (order.number.values, order.c.values),
             "review": (order.number.values[order.is_pr.values == 1], order.c.values[order.is_pr.values == 1])}

    # history events: openings (author, created_at) inside the pulled window, plus actions
    op = tg[(tg.c >= t_start) & tg.author.notna()]
    hist = pd.concat([pd.DataFrame({"t": op.c, "actor": op.author, "number": op.number, "is_action": 0}),
                      pd.DataFrame({"t": acts.t, "actor": acts.actor, "number": acts.number, "is_action": 1,
                                    "kind": acts.kind})], ignore_index=True)
    hist = hist.sort_values(["t", "is_action"], kind="stable").reset_index(drop=True)
    plat = set(acts.loc[acts.atype == "Bot", "actor"]) | set(tg.loc[tg.author_type == "Bot", "author"].dropna())
    everyone = set(hist.actor.dropna())
    bots = {x for x in everyone if x in plat or BOT_LOGIN.search(str(x))}

    # choosers: >= chooser_min actions in the burn-in
    burn = acts[acts.t < t_burn]
    nb = burn.groupby("actor").size()
    choosers = set(nb[nb >= args.chooser_min].index)
    log(f"choosers (>= {args.chooser_min} burn-in actions): {len(choosers)}")

    rng = np.random.default_rng(SEED)
    tgt_count = defaultdict(int); tgt_actor = defaultdict(lambda: defaultdict(int))
    act_total = defaultdict(int); n_total = 0; pair_mark = {}; last_act = {}
    shared = defaultdict(lambda: defaultdict(int))
    tc_h = defaultdict(int); n_total_h = 0; pair_mark_h = {}
    out = []; n_model = 0; n_small = 0
    H = hist.to_dict("list"); n = len(hist); i = 0
    recent = RECENT_DAYS * 86400

    def available(num, t, kind):
        r = T[num]
        if r.c >= t:
            return False
        if r.x > t:
            return True
        return kind == "comment" and r.x >= t - recent and last_act.get(num, -1) >= t - recent

    def sample(t, chosen, kind):
        nums, cs = pools[kind]
        hi = int(np.searchsorted(cs, t, side="left"))
        if hi <= 1:
            return []
        picked, tried = [], 0
        while len(picked) < N_ALT and tried < 400:
            tried += 1
            num = nums[int(rng.integers(hi))]
            if num == chosen or num in picked or not available(num, t, kind):
                continue
            picked.append(num)
        return picked

    while i < n:
        j = i
        while j < n and H["t"][j] == H["t"][i]:
            j += 1
        t = H["t"][i]
        if t >= t_burn:
            for e in range(i, j):
                if not H["is_action"][e] or H["actor"][e] not in choosers:
                    continue
                a, chosen, kind = H["actor"][e], int(H["number"][e]), H["kind"][e]
                a_bot = a in bots
                alts = sample(t, chosen, kind)
                if len(alts) < 2:
                    n_small += 1; continue
                n_model += 1
                sh = shared.get(a, {})
                for num in [chosen] + alts:
                    parts = tgt_actor.get(num, {})
                    own = parts.get(a, 0)
                    mark = pair_mark.get((a, num)); mark_h = pair_mark_h.get((a, num))
                    fc = fc_h = 0
                    if parts:
                        a_on = 1 if own > 0 else 0
                        others = [l for l in parts if l != a and sh.get(l, 0) - a_on > 0]
                        fc = len(others); fc_h = sum(1 for l in others if l not in bots)
                    r = T[num]
                    out.append((e, t, a, kind, num, int(num == chosen), int(r.is_pr), own,
                                act_total.get(a, 0), tgt_count.get(num, 0) - own, n_total, fc,
                                (t - r.c) / 86400.0,
                                tgt_count.get(num, 0) - mark if mark is not None else 0,
                                int(r.author == a),
                                tc_h.get(num, 0) - (0 if a_bot else own), n_total_h, fc_h,
                                tc_h.get(num, 0) - mark_h if mark_h is not None else 0))
        for e in range(i, j):
            a, num = H["actor"][e], int(H["number"][e])
            parts = tgt_actor[num]
            if parts.get(a, 0) == 0:
                for b in parts:
                    if b != a:
                        shared[a][b] += 1; shared[b][a] += 1
            parts[a] += 1; tgt_count[num] += 1; act_total[a] += 1; n_total += 1
            if a not in bots:
                tc_h[num] += 1; n_total_h += 1
            pair_mark[(a, num)] = tgt_count[num]; pair_mark_h[(a, num)] = tc_h[num]
            last_act[num] = H["t"][e]
        i = j

    cols = ["event_id", "t", "actor", "kind", "target", "chosen", "is_pr", "prior_edge",
            "actor_activity", "popularity", "n_total", "four_cycle", "target_age_days",
            "response", "own_target", "popularity_h", "n_total_h", "four_cycle_h", "response_h"]
    res = pd.DataFrame(out, columns=cols)
    res.insert(0, "project", repo)

    # actor metadata (account within project)
    aa = acts[acts.actor.isin(choosers)]
    g = aa.groupby("actor")
    meta = pd.DataFrame({
        "platform_bot": g.atype.agg(lambda s: int((s == "Bot").any())),
        "login_bot": [int(bool(BOT_LOGIN.search(str(x)))) for x in g.size().index],
        "assoc_modal": g.assoc.agg(lambda s: s.mode().iat[0] if s.notna().any() else None),
        "n_burnin": nb.reindex(g.size().index).values,
        "n_model": aa[aa.t >= t_burn].groupby("actor").size().reindex(g.size().index).fillna(0).astype(int).values,
        "review_share": g.kind.agg(lambda s: (s == "review").mean()),
    })
    meta["core"] = meta.assoc_modal.isin(CORE).astype(int)
    meta["any_bot"] = ((meta.platform_bot == 1) | (meta.login_bot == 1)).astype(int)
    meta["activity_tier"] = pd.qcut(meta.n_burnin.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    meta["effort_high"] = (meta.review_share > meta.review_share.median()).astype(int)
    meta.insert(0, "project", repo)

    rep = [f"project {repo}",
           f"actions after sessions/window: {len(acts):,}; burn-in {len(burn):,}",
           f"choosers: {len(choosers)} (platform bots {int(meta.platform_bot.sum())}, login-heuristic bots {int(meta.login_bot.sum())}, core {int(meta.core.sum())})",
           f"modeled events: {n_model:,} (comments {int((res[res.chosen==1].kind=='comment').sum()):,}, reviews {int((res[res.chosen==1].kind=='review').sum()):,}); skipped for < 2 alternatives: {n_small:,}",
           f"rows: {len(res):,}; mean set size {res.groupby('event_id').size().mean() if len(res) else 0:.2f}"]
    return res, meta.reset_index(), rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    cfg = json.load(open(DESIGN, encoding="utf-8"))
    ap.add_argument("--start", default=cfg["window_start"])
    ap.add_argument("--burnin-end", default=cfg["burnin_end"])
    ap.add_argument("--end", default=cfg["window_end"])
    ap.add_argument("--chooser-min", type=int, default=15)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pull-dir", default=None)
    args = ap.parse_args()
    res, meta, rep = build(args.repo, cfg, args)
    out = os.path.join(OUT_ROOT, args.repo.replace("/", "__") + args.tag)
    os.makedirs(out, exist_ok=True)
    res.to_parquet(os.path.join(out, "choice_rows.parquet"), index=False)
    meta.to_csv(os.path.join(out, "actor_meta.csv"), index=False)
    open(os.path.join(out, "build_report.txt"), "w").write("\n".join(rep) + "\n")
    for line in rep:
        log(line)


if __name__ == "__main__":
    main()
