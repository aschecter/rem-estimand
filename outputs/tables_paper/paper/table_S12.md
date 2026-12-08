# Table S12. Prior-edge slopes within labeled groups, by project: pooled fits against random-slope means.

**pytorch**

| Group | Actors | Events | Event share | Pooled fit [95% interval] | Random-slope mean | Gap (RS − pooled) |
|---|---|---|---|---|---|---|
| all actors | 241 | 52838 | 1.00 | 0.74 [0.50, 1.26] | 1.87 [1.68, 2.09] | 1.13 |
| without bot accounts | 235 | 30163 | 0.57 | 1.24 [1.11, 1.39] | 1.74 | 0.50 |
| activity tier 1 (least active) | 69 | 1059 | 0.02 | 3.06 [1.77, 11.40] | 3.38‡ | 0.32 |
| activity tier 2 | 81 | 4864 | 0.09 | 1.92 [1.66, 2.19] | 2.02 | 0.10 |
| activity tier 3 (most active) | 91 | 46915 | 0.89 | 0.71 [0.46, 1.21] | 1.63 | 0.92 |

Share of whole-unit gap (1.13) remaining within tiers: event-weighted 73% (mean gap 0.83); actor-weighted 42% (0.47).

**home-assistant**

| Group | Actors | Events | Event share | Pooled fit [95% interval] | Random-slope mean | Gap (RS − pooled) |
|---|---|---|---|---|---|---|
| all actors | 312 | 33137 | 1.00 | 0.91 [0.70, 1.15] | 2.81 [2.44, 3.68] | 1.90 |
| without bot accounts | 308 | 23884 | 0.72 | 1.11 [1.02, 1.34] | 2.56 | 1.46 |
| activity tier 1 (least active) | 81 | 519 | 0.02 | 2.78 [2.32, 10.42] | 4.07 | 1.28 |
| activity tier 2 | 108 | 1746 | 0.05 | 2.06 [1.79, 3.90] | 3.65‡ | 1.58 |
| activity tier 3 (most active) | 123 | 30872 | 0.93 | 0.88 [0.66, 1.13] | 2.46 | 1.58 |

Share of whole-unit gap (1.90) remaining within tiers: event-weighted 83% (mean gap 1.58); actor-weighted 79% (1.50).

**rust**

| Group | Actors | Events | Event share | Pooled fit [95% interval] | Random-slope mean | Gap (RS − pooled) |
|---|---|---|---|---|---|---|
| all actors | 212 | 45641 | 1.00 | 0.70 [0.45, 1.15] | 1.92 [1.70, 2.36] | 1.22 |
| without bot accounts | 206 | 25625 | 0.56 | 1.12 [1.05, 1.23] | 1.80 | 0.68 |
| activity tier 1 (least active) | 66 | 936 | 0.02 | 2.28 [1.53, 10.36] | 2.15‡ | -0.13 |
| activity tier 2 | 67 | 2367 | 0.05 | 2.05 [1.53, 2.73] | 1.78 | -0.28 |
| activity tier 3 (most active) | 79 | 42338 | 0.93 | 0.67 [0.43, 1.13] | 1.46 | 0.79 |

Share of whole-unit gap (1.22) remaining within tiers: event-weighted 58% (mean gap 0.71); actor-weighted 13% (0.16).

**scikit-learn**

| Group | Actors | Events | Event share | Pooled fit [95% interval] | Random-slope mean | Gap (RS − pooled) |
|---|---|---|---|---|---|---|
| all actors | 32 | 4644 | 1.00 | 0.71 [0.59, 0.88] | 0.88 [0.74, 2.14] | 0.17 |
| without bot accounts | 30 | 4104 | 0.88 | 0.68 [0.58, 0.85] | 0.86 | 0.17 |

Note. The pooled unit is in main-text Table 5, and Figure 5 plots the values shown here. Activity tiers are terciles of activity in the history period and were not fitted in scikit-learn (32 actors). Without-bot fits exclude the flagged bot accounts and, in rust, two further automation accounts. Pooled intervals are 95% percentile intervals from 200 within-project actor resamples (185 for home-assistant tier 1, where 15 resamples could not be fitted); random-slope fits without bots and within tiers are point estimates. ‡ Fit did not meet the stopping rule. Gaps are computed from unrounded estimates. The rust without-bots interval is from the without-bots bootstrap; the same group fitted as a subgroup on the main resamples gives [1.05, 1.24]. Upper bounds near 10 to 11 in tier 1 reflect near-separation in some low-event resamples.
