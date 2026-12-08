# Table 5. Do labels close the gap? Prior edge by labeled group

**all four projects**

| row | actors | events | share of events | pooled fit [95% interval] | random-slope fit | gap (random slope minus pooled) |
|---|---|---|---|---|---|---|
| all actors | 797 | 136260 | 1.00 | 0.79 [0.63, 1.04] | 2.30 [2.12, 2.58] | 1.51 |
| without bot accounts | 779 | 83776 | 0.61 | 1.16 [1.08, 1.27] | 2.09 | 0.93 |
| activity tier 1 (least active) | 223 | 2597 | 0.02 | 2.79 [2.21, 3.64] | 3.00‡ | 0.21 |
| activity tier 2 | 267 | 9211 | 0.07 | 2.05 [1.81, 2.37] | 2.38 | 0.33 |
| activity tier 3 (most active) | 307 | 124452 | 0.91 | 0.76 [0.60, 1.00] | 1.83 | 1.08 |

Share of the whole-unit gap (1.51) that remains within tiers: event-weighted 67% (mean within-tier gap 1.01), actor-weighted 39% (0.58).

**pytorch**

| row | actors | events | share of events | pooled fit [95% interval] | random-slope fit | gap (random slope minus pooled) |
|---|---|---|---|---|---|---|
| all actors | 241 | 52838 | 1.00 | 0.74 [0.50, 1.26] | 1.87 [1.68, 2.09] | 1.13 |
| without bot accounts | 235 | 30163 | 0.57 | 1.24 [1.11, 1.39] | 1.74 | 0.50 |
| activity tier 1 (least active) | 69 | 1059 | 0.02 | 3.06 [1.77, 11.40] | 3.38‡ | 0.32 |
| activity tier 2 | 81 | 4864 | 0.09 | 1.92 [1.66, 2.19] | 2.02 | 0.10 |
| activity tier 3 (most active) | 91 | 46915 | 0.89 | 0.71 [0.46, 1.21] | 1.63 | 0.92 |

Share of the whole-unit gap (1.13) that remains within tiers: event-weighted 73% (mean within-tier gap 0.83), actor-weighted 42% (0.47).

**home-assistant**

| row | actors | events | share of events | pooled fit [95% interval] | random-slope fit | gap (random slope minus pooled) |
|---|---|---|---|---|---|---|
| all actors | 312 | 33137 | 1.00 | 0.91 [0.70, 1.15] | 2.81 [2.44, 3.68] | 1.90 |
| without bot accounts | 308 | 23884 | 0.72 | 1.11 [1.02, 1.34] | 2.56 | 1.46 |
| activity tier 1 (least active) | 81 | 519 | 0.02 | 2.78 [2.32, 10.42] | 4.07 | 1.28 |
| activity tier 2 | 108 | 1746 | 0.05 | 2.06 [1.79, 3.90] | 3.65‡ | 1.58 |
| activity tier 3 (most active) | 123 | 30872 | 0.93 | 0.88 [0.66, 1.13] | 2.46 | 1.58 |

Share of the whole-unit gap (1.90) that remains within tiers: event-weighted 83% (mean within-tier gap 1.58), actor-weighted 79% (1.50).

**rust**

| row | actors | events | share of events | pooled fit [95% interval] | random-slope fit | gap (random slope minus pooled) |
|---|---|---|---|---|---|---|
| all actors | 212 | 45641 | 1.00 | 0.70 [0.45, 1.15] | 1.92 [1.70, 2.36] | 1.22 |
| without bot accounts | 206 | 25625 | 0.56 | 1.12 [1.05, 1.24] | 1.80 | 0.68 |
| activity tier 1 (least active) | 66 | 936 | 0.02 | 2.28 [1.53, 10.36] | 2.15‡ | -0.13 |
| activity tier 2 | 67 | 2367 | 0.05 | 2.05 [1.53, 2.73] | 1.78 | -0.28 |
| activity tier 3 (most active) | 79 | 42338 | 0.93 | 0.67 [0.43, 1.13] | 1.46 | 0.79 |

Share of the whole-unit gap (1.22) that remains within tiers: event-weighted 58% (mean within-tier gap 0.71), actor-weighted 13% (0.16).

**scikit-learn**

| row | actors | events | share of events | pooled fit [95% interval] | random-slope fit | gap (random slope minus pooled) |
|---|---|---|---|---|---|---|
| all actors | 32 | 4644 | 1.00 | 0.71 [0.59, 0.88] | 0.88 [0.74, 2.14] | 0.17 |
| without bot accounts | 30 | 4104 | 0.88 | 0.68 [0.58, 0.85] | 0.86 | 0.17 |

Activity tiers: not fitted (32 actors).


Note. Prior edge slope. Pooled-fit intervals are 95% percentile intervals from an actor bootstrap within project (B = 200), not presented as calibrated. The random-slope entry is the mean of the actor slopes; it has an interval for the whole unit only, because the fits without bot accounts and within tiers were not bootstrapped. ‡ The random-slope fit did not meet the stopping rule. The fits without bot accounts, the within-tier random-slope fits and the bootstrap for the pooled fits without bot accounts were all added after seeing results.

Without bot accounts: accounts flagged by the platform label or login pattern are removed, together with the two automation accounts added after the pilot (both in rust). For rust the row is the group of accounts outside that extended flag in the main bootstrap resamples; refitting on resamples of those accounts alone gives [1.05, 1.23].

Activity tiers are terciles of activity in the history period. Gaps are computed from unrounded estimates, so a gap can differ by 0.01 from the difference of the printed entries. Share of the whole-unit gap remaining within tiers = [sum over tiers t of s_t (m_t - b_t)] / (m - b), where b_t and m_t are the pooled and random-slope estimates within tier t, b and m the whole-unit estimates, and s_t the tier's share of events (event-weighted) or of actors (actor-weighted). In scikit-learn (32 actors) only tier 3 has a pooled fit and no within-tier random-slope fit was run, so no tier rows are shown.

The upper bounds for tier 1 in the three large projects (about 10 to 11) are wide because the least active actors contribute few events each and some resamples come close to separation on prior edge, where the slope is not bounded above.

Sources: outputs/round_b/full/tables/divergence_long.csv (whole unit; tier pooled fits, estimator E3 activity_tier=k); outputs/round_b/full/g4/g4_summary.csv (run nobots_boot, fit pooled_E1; run rust_any_bot_ext, fit any_bot_ext=0) and rust_any_bot_ext.json; sens_random_slopes.csv (column nobots); integrity_counts.csv (version nobots); outputs/round_b/full/within_tier/within_tier.csv (rs_mean:prior_edge, pooled_beta:prior_edge, converged).
