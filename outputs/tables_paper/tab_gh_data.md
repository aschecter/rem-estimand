# Table: trace data by unit

| unit | actors | modeled events (table 3.1) | events used in fits | median events per actor | share of events held by top 5% of actors | bot accounts (flagged) | share of events from bot accounts | accounts removed in without-bot fits |
|---|---|---|---|---|---|---|---|---|
| pytorch | 241 | 52838 | 52838 | 50 | 0.57 | 6 | 0.43 | 6 |
| home-assistant | 312 | 33219 | 33137 | 11 | 0.70 | 4 | 0.28 | 4 |
| rust | 212 | 45641 | 45641 | 29.5 | 0.62 | 4 | 0.29 | 6 |
| scikit-learn | 32 | 4644 | 4644 | 35.5 | 0.29 | 2 | 0.12 | 2 |
| all four projects | 797 | 136342 | 136260 | 24 | 0.61 | 16 | 0.34 | 18 |

Note. Source for all columns except 'events used in fits' and the last column: outputs/descriptives/table_3_1.md (rows active_choosers, modeled_events, events_per_actor_median, top5pct_share, bots_any_n, bot_event_share_any). 'Events used in fits' and 'accounts removed in without-bot fits' come from outputs/round_b/full/tables/integrity_counts.csv (version primary: n_events; primary minus nobots: n_actors). Actors are accounts within a project; 'all four projects' counts actors within project.

Fit counts differ from table 3.1 in home-assistant (33,137 against 33,219) and in the pooled unit (136,260 against 136,342): 82 short home-assistant choice sets are dropped by design before fitting (integrity_counts.csv, column dropped_sets).

The without-bot fits remove 6 accounts in rust and 18 in the pooled unit, two more than the flagged count: rust-timer and rust-log-analyzer, two automation accounts on the declared manual list that the platform label and login heuristic miss (integrity_counts.csv, column removed).
