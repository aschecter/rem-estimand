"""Work plan 3.1: descriptive table for the GitHub choice data (laptop).

Reads the frozen G3 build outputs (outputs/choice_api/<repo>/) and writes
outputs/descriptives/table_3_1.csv and table_3_1.md. No fitting.

Run from code/:  python descriptive_table.py
"""
import json, os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DESIGN = json.load(open(os.path.join(HERE, "github_api", "design_api.json"), encoding="utf-8"))
OUT = os.path.join(ROOT, "outputs", "descriptives")


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def top_share(x, frac):
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(np.ceil(frac * len(x))))
    return float(x[:k].sum() / x.sum())


def n_for_half(x):
    x = np.sort(np.asarray(x, float))[::-1]
    return int(np.searchsorted(np.cumsum(x), 0.5 * x.sum()) + 1)


def describe(meta, ev, actions=None):
    """meta: one row per chooser; ev: one row per modeled event (the chosen row)."""
    n = ev.groupby(["project", "actor"]).size()
    m = meta.set_index(["project", "actor"])
    assert n.index.isin(m.index).all(), "event actor missing from actor_meta"
    assert (m["n_model"].reindex(n.index) == n).all(), "n_model disagrees with choice rows"
    act = m.loc[n.index]                       # choosers with >= 1 modeled event
    tot = n.sum()
    sh = lambda flag: float(n[act[flag].values == 1].sum() / tot)
    return {
        "actions_in_window": actions,
        "choosers_burnin15": len(m),
        "active_choosers": len(n),
        "modeled_events": int(tot),
        "comments": int((ev["kind"] == "comment").sum()),
        "reviews": int((ev["kind"] == "review").sum()),
        "pr_share_of_events": float(ev["is_pr"].mean()),
        "distinct_targets_chosen": int(ev.groupby("project")["target"].nunique().sum()),
        "events_per_actor_mean": float(n.mean()),
        "events_per_actor_median": float(n.median()),
        "events_per_actor_p85": float(n.quantile(0.85)),
        "events_per_actor_max": int(n.max()),
        "gini": gini(n.values),
        "top1pct_share": top_share(n.values, 0.01),
        "top5pct_share": top_share(n.values, 0.05),
        "top10pct_share": top_share(n.values, 0.10),
        "top5_actors_share": float(np.sort(n.values)[::-1][:5].sum() / tot),
        "actors_for_half_events": n_for_half(n.values),
        "active_lt10_events": int((n < 10).sum()),
        "active_ge100_events": int((n >= 100).sum()),
        "bots_platform_n": int(act["platform_bot"].sum()),
        "bots_login_n": int(act["login_bot"].sum()),
        "bots_any_n": int(act["any_bot"].sum()),
        "bot_event_share_platform": sh("platform_bot"),
        "bot_event_share_login": sh("login_bot"),
        "bot_event_share_any": sh("any_bot"),
        "core_actor_share": float(act["core"].mean()),
        "core_event_share": sh("core"),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, metas, evs = {}, [], []
    for repo in DESIGN["repos"]:
        d = os.path.join(ROOT, "outputs", "choice_api", repo.replace("/", "__"))
        meta = pd.read_csv(os.path.join(d, "actor_meta.csv"), dtype={"actor": str})
        cr = pd.read_parquet(os.path.join(d, "choice_rows.parquet"),
                             columns=["project", "event_id", "actor", "kind", "target", "chosen", "is_pr"])
        ev = cr[cr["chosen"] == 1]
        assert ev["event_id"].is_unique, "more than one chosen row per event"
        rep = open(os.path.join(d, "build_report.txt"), encoding="utf-8").read()
        actions = int(re.search(r"actions after sessions/window: ([\d,]+)", rep).group(1).replace(",", ""))
        r = describe(meta, ev, actions)
        r["mean_set_size"] = float(len(cr) / len(ev))
        rows[repo] = r
        metas.append(meta); evs.append(ev)
    pooled = describe(pd.concat(metas), pd.concat(evs), sum(r["actions_in_window"] for r in rows.values()))
    pooled["mean_set_size"] = float(np.average([r["mean_set_size"] for r in rows.values()],
                                               weights=[r["modeled_events"] for r in rows.values()]))
    rows["all four (actors within project)"] = pooled

    tab = pd.DataFrame(rows)
    tab.index.name = "quantity"
    tab.to_csv(os.path.join(OUT, "table_3_1.csv"), encoding="utf-8")

    def fmt(k, v):
        if "share" in k or k == "gini":
            return f"{v:.2f}"
        if k in ("events_per_actor_mean", "events_per_actor_median", "events_per_actor_p85", "mean_set_size"):
            return f"{v:,.1f}"
        return f"{int(v):,}"

    cols = list(tab.columns)
    lines = ["# Table 3.1: GitHub choice data, descriptives (work plan 3.1)", "",
             f"Built by `code/descriptive_table.py` from the frozen G3 build (`design_api.json`, {DESIGN['g3_decided']}). "
             f"Window {DESIGN['window_start']} to {DESIGN['window_end']}; modeled period starts {DESIGN['burnin_end']}. "
             "Skew, bot and core quantities are over choosers with at least one modeled event. "
             "Top-x% shares are shares of modeled events. `p85` is the capped-weight cutoff c (frame §6.1).", "",
             "| quantity | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k in tab.index:
        lines.append(f"| {k} | " + " | ".join(fmt(k, tab.loc[k, c]) for c in cols) + " |")
    open(os.path.join(OUT, "table_3_1.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
