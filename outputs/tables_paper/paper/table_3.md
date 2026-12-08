# Table 3. Trace data and weight concentration by unit

| quantity | pytorch | home-assistant | rust | scikit-learn | all four projects |
|---|---|---|---|---|---|
| actors | 241 | 312 | 212 | 32 | 797 |
| modeled events | 52838 | 33219 | 45641 | 4644 | 136342 |
| events used in fits | 52838 | 33137 | 45641 | 4644 | 136260 |
| median events per actor | 50 | 11 | 29.5 | 35.5 | 24 |
| share of events held by top 5% of actors | 0.57 | 0.70 | 0.62 | 0.29 | 0.61 |
| share of prior edge weight held by top 5% of actors | 0.71 | 0.68 | 0.76 | 0.43 | 0.70 |
| actors carrying half of the prior edge weight | 4 | 7 | 3 | 3 | 12 |
| bot accounts (flagged) | 6 | 4 | 4 | 2 | 16 |
| share of events from bot accounts | 0.43 | 0.28 | 0.29 | 0.12 | 0.34 |
| share of prior edge weight on bot accounts | 0.51 | 0.12 | 0.39 | -0.01 | 0.34 |
| accounts removed in without-bot fits | 6 | 4 | 6 | 2 | 18 |
| share of events, bot accounts plus the two automation accounts added after the pilot | 0.43 | 0.28 | 0.44 | 0.12 | 0.39 |
| share of prior edge weight, same accounts | 0.51 | 0.12 | 0.56 | -0.01 | 0.39 |

Note. Actors are accounts within a project; the pooled unit (all four projects) counts actors within project. Events used in fits differ from modeled events in home-assistant and in the pooled unit because 82 short home-assistant choice sets are dropped by design before fitting. Weight is the actor's first-order weight in the pooled estimate of the prior edge slope (the first-order form in Section 3, which tends to overstate concentration); weights sum to one and, with several statistics, a few are slightly negative, which is why the bot weight share in scikit-learn is -0.01. 'Actors carrying half' is the smallest number of actors whose weights sum to one half.

Bot accounts are flagged by the platform label or the login pattern (16 accounts in the pooled unit). The without-bot fits also remove two automation accounts added after the pilot, both in rust, which those two flags miss; the last two rows give the shares with those two accounts included. This addition was decided after seeing results.

Sources: outputs/tables_paper/tab_gh_data.csv (from outputs/descriptives/table_3_1.md and integrity_counts.csv); outputs/round_b/full/tables/diag_effective_sample.csv, rows stat = prior_edge (columns top5pct, actors_for_50pct, w_any_bot, w_any_bot_ext) and stat = (event share) (column w_any_bot_ext).
