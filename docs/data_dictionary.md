# Data dictionary: `outputs/choice_api/<project>/`

Built by `code/build_choice_data_api.py` from a GitHub REST API pull, under the rules in
`code/github_api/design_api.json`. Projects: pytorch/pytorch, home-assistant/core,
scikit-learn/scikit-learn, rust-lang/rust. Window: 2023-09-01 to 2024-06-30; events before
2024-03-01 are burn-in (they build history and are not modeled). No missing values.

An **action** is a conversation comment or a review on an issue or pull request (a **target**).
An account's consecutive actions on one target within 5 minutes count as one action. An **actor**
is an account within a project. **History** means every action and every target opening strictly
before the event time.

## `choice_rows.parquet`

One row per alternative per modeled event: the chosen target and 7 alternatives sampled uniformly
from the targets available at that time (8 rows per event).

| Column | Type | Description |
|---|---|---|
| `project` | string | `owner/repo` |
| `event_id` | int | Event identifier within project; the 8 rows of one choice set share it |
| `t` | int | Event time, Unix seconds (UTC) |
| `actor` | string | Account that acted. People: `u` + 10 hex digits (salted hash). Bots: GitHub login |
| `kind` | string | `comment` or `review` |
| `target` | int | Issue or pull-request number |
| `chosen` | 0/1 | 1 for the target acted on; exactly one per event |
| `is_pr` | 0/1 | Target is a pull request |
| `prior_edge` | int | The actor's earlier actions on this target (its opening counts if the actor opened it) |
| `actor_activity` | int | The actor's earlier actions in the project (constant within event) |
| `popularity` | int | Earlier actions on this target by other accounts |
| `n_total` | int | All earlier actions in the project (constant within event) |
| `four_cycle` | int | Other accounts already on this target that share at least one other target with the actor |
| `target_age_days` | float | Days since the target was opened |
| `response` | int | Actions on this target since the actor's last action on it; 0 if the actor has not acted on it |
| `own_target` | 0/1 | The actor opened the target |
| `popularity_h`, `n_total_h`, `four_cycle_h`, `response_h` | int | The same four counts with bot actions left out of the history |

Counts are raw. Scaling (log(1 + count), standardized within project) is applied when the data are
loaded (`gh_fits.py`, `sim_semisynth.py`, `profile_choice_stats.py`).

## `actor_meta.csv`

One row per chooser: an account with at least 15 actions in the burn-in.

| Column | Type | Description |
|---|---|---|
| `actor` | string | As in `choice_rows.parquet` |
| `project` | string | `owner/repo` |
| `platform_bot` | 0/1 | GitHub account type is `Bot` on any action or opening in the project |
| `login_bot` | 0/1 | Login matches the bot pattern in `build_choice_data_api.py` (`BOT_LOGIN`), computed on the real login |
| `assoc_modal` | string | Most frequent GitHub `author_association` of the account (OWNER, MEMBER, COLLABORATOR, CONTRIBUTOR, NONE) |
| `n_burnin` | int | Actions in the burn-in |
| `n_model` | int | Actions from 2024-03-01 on |
| `review_share` | float, 0 to 1 | Share of the account's actions that are reviews |
| `core` | 0/1 | `assoc_modal` is OWNER, MEMBER or COLLABORATOR |
| `any_bot` | 0/1 | `platform_bot` or `login_bot` |
| `activity_tier` | 1, 2, 3 | Tercile of `n_burnin` within project (3 = most active) |
| `effort_high` | 0/1 | `review_share` above the project median |

Two rust-lang/rust automation accounts carry `any_bot` = 0 and are flagged by hand in
`code/github_api/manual_bots.json`; the fitting code adds the flags `manual_bot` and `any_bot_ext`.

## `build_report.txt`

Counts printed by the build: actions, choosers, modeled events, rows.
