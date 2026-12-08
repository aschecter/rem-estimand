# Table 3.1: GitHub choice data, descriptives (work plan 3.1)

Built by `code/descriptive_table.py` from the frozen G3 build (`design_api.json`, 2026-11-09). Window 2023-09-01 to 2024-06-30; modeled period starts 2024-03-01. Skew, bot and core quantities are over choosers with at least one modeled event. Top-x% shares are shares of modeled events. `p85` is the capped-weight cutoff c (frame §6.1).

| quantity | pytorch/pytorch | home-assistant/core | scikit-learn/scikit-learn | rust-lang/rust | all four (actors within project) |
|---|---|---|---|---|---|
| actions_in_window | 141,395 | 129,633 | 13,627 | 113,122 | 397,777 |
| choosers_burnin15 | 274 | 379 | 40 | 235 | 928 |
| active_choosers | 241 | 312 | 32 | 212 | 797 |
| modeled_events | 52,838 | 33,219 | 4,644 | 45,641 | 136,342 |
| comments | 40,393 | 20,117 | 2,823 | 39,030 | 102,363 |
| reviews | 12,445 | 13,102 | 1,821 | 6,611 | 33,979 |
| pr_share_of_events | 0.85 | 0.64 | 0.78 | 0.87 | 0.81 |
| distinct_targets_chosen | 9,925 | 11,238 | 1,175 | 6,229 | 28,567 |
| events_per_actor_mean | 219.2 | 106.5 | 145.1 | 215.3 | 171.1 |
| events_per_actor_median | 50.0 | 11.0 | 35.5 | 29.5 | 24.0 |
| events_per_actor_p85 | 305.0 | 90.0 | 423.9 | 261.5 | 199.6 |
| events_per_actor_max | 9,728 | 6,685 | 716 | 9,718 | 9,728 |
| gini | 0.79 | 0.87 | 0.68 | 0.83 | 0.83 |
| top1pct_share | 0.40 | 0.44 | 0.15 | 0.36 | 0.35 |
| top5pct_share | 0.57 | 0.70 | 0.29 | 0.62 | 0.61 |
| top10pct_share | 0.68 | 0.82 | 0.52 | 0.75 | 0.74 |
| top5_actors_share | 0.46 | 0.49 | 0.61 | 0.46 | 0.28 |
| actors_for_half_events | 8 | 6 | 4 | 7 | 20 |
| active_lt10_events | 51 | 146 | 9 | 49 | 255 |
| active_ge100_events | 88 | 42 | 12 | 57 | 199 |
| bots_platform_n | 3 | 3 | 1 | 0 | 7 |
| bots_login_n | 6 | 4 | 2 | 4 | 16 |
| bots_any_n | 6 | 4 | 2 | 4 | 16 |
| bot_event_share_platform | 0.17 | 0.28 | 0.11 | 0.00 | 0.14 |
| bot_event_share_login | 0.43 | 0.28 | 0.12 | 0.29 | 0.34 |
| bot_event_share_any | 0.43 | 0.28 | 0.12 | 0.29 | 0.34 |
| core_actor_share | 0.38 | 0.13 | 0.50 | 0.36 | 0.28 |
| core_event_share | 0.45 | 0.46 | 0.80 | 0.79 | 0.58 |
| mean_set_size | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 |
