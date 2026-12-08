# Table: labeled groups against the whole-unit estimates (prior edge)

**pytorch**

| block | row | actors | events | pooled | random slope mean | random slope converged | note |
|---|---|---|---|---|---|---|---|
| whole unit | all actors | 241 | 52838 | 0.74 [0.50, 1.26] | 1.87 [1.68, 2.09] | yes |  |
| labels: bot flag | without bot accounts |  |  | 1.24 | 1.74 | yes | point estimates only; no intervals exist |
| labels: activity tier | activity tier 1 (least active) | 69 | 1059 | 3.06 [1.77, 11.40] | 3.38 | no | random slope fit did not meet the stopping rule |
| labels: activity tier | activity tier 2 | 81 | 4864 | 1.92 [1.66, 2.19] | 2.02 | yes |  |
| labels: activity tier | activity tier 3 (most active) | 91 | 46915 | 0.71 [0.46, 1.21] | 1.63 | yes |  |
| labels: best cross-tab cell | platform_bot x core: platform bot = 0, core role = 0 (K = 2) | 146 | 19960 | 1.15 [1.01, 1.54] |  |  |  |
| labels: best cross-tab cell | platform_bot x core: platform bot = 0, core role = 1 (K = 2) | 92 | 23849 | 0.55 [0.28, 1.33] |  |  |  |
| labels: best cross-tab cell | login_bot: login-flagged bot = 0 (K = 2,3) | 235 | 30163 | 1.24 [1.13, 1.40] |  |  |  |
| labels: best cross-tab cell | activity_tier x effort_high: activity tier = 3, review-heavy = 1 (K = 3) | 63 | 20821 | 1.19 [1.09, 1.35] |  |  |  |
| labels: best cross-tab cell | activity_tier x effort_high: activity tier = 2, review-heavy = 0 (K = 3) | 45 | 2840 | 2.23 [1.82, 2.91] |  |  |  |
| labels: best cross-tab cell | activity_tier x effort_high: activity tier = 1, review-heavy = 0 (K = 3) | 43 | 657 |  |  |  | not estimable (separated cell; fitted slope 10.51, naive SE 183) |
| labels: best cross-tab cell | activity_tier x effort_high: activity tier = 2, review-heavy = 1 (K = 3) | 36 | 2024 | 1.70 [1.49, 2.01] |  |  |  |
| labels: best cross-tab cell | activity_tier x effort_high: activity tier = 3, review-heavy = 0 (K = 3) | 28 | 26094 | 0.39 [0.15, 1.34] |  |  |  |
| labels: best cross-tab cell | activity_tier x effort_high: activity tier = 1, review-heavy = 1 (K = 3) | 26 | 402 | 1.99 [0.90, 4.69] |  |  |  |

**home-assistant**

| block | row | actors | events | pooled | random slope mean | random slope converged | note |
|---|---|---|---|---|---|---|---|
| whole unit | all actors | 312 | 33137 | 0.91 [0.70, 1.15] | 2.81 [2.44, 3.68] | yes |  |
| labels: bot flag | without bot accounts |  |  | 1.11 | 2.56 | yes | point estimates only; no intervals exist |
| labels: activity tier | activity tier 1 (least active) | 81 | 519 | 2.78 [2.32, 10.42] | 4.07 | yes |  |
| labels: activity tier | activity tier 2 | 108 | 1746 | 2.06 [1.79, 3.90] | 3.65 | no | random slope fit did not meet the stopping rule |
| labels: activity tier | activity tier 3 (most active) | 123 | 30872 | 0.88 [0.66, 1.13] | 2.46 | yes |  |
| labels: best cross-tab cell | effort_high: review-heavy = 1 (K = 3) | 176 | 21750 | 1.09 [0.99, 1.31] |  |  |  |
| labels: best cross-tab cell | effort_high: review-heavy = 0 (K = 3) | 136 | 11387 | 0.19 [-0.26, 2.75] |  |  |  |
| labels: best cross-tab cell | platform_bot: platform bot = 0 (K = 3) | 309 | 23887 | 1.11 [1.01, 1.33] |  |  |  |
| labels: best cross-tab cell | platform_bot x core: platform bot = 0, core role = 0 (K = 4) | 267 | 8635 | 1.38 [1.15, 1.92] |  |  |  |
| labels: best cross-tab cell | platform_bot x core: platform bot = 0, core role = 1 (K = 4) | 42 | 15252 | 1.01 [0.93, 1.30] |  |  |  |

**rust**

| block | row | actors | events | pooled | random slope mean | random slope converged | note |
|---|---|---|---|---|---|---|---|
| whole unit | all actors | 212 | 45641 | 0.70 [0.45, 1.15] | 1.92 [1.70, 2.36] | yes |  |
| labels: bot flag | without bot accounts |  |  | 1.12 | 1.80 | yes | point estimates only; no intervals exist |
| labels: activity tier | activity tier 1 (least active) | 66 | 936 | 2.28 [1.53, 10.36] | 2.15 | no | random slope fit did not meet the stopping rule |
| labels: activity tier | activity tier 2 | 67 | 2367 | 2.05 [1.53, 2.73] | 1.78 | yes |  |
| labels: activity tier | activity tier 3 (most active) | 79 | 42338 | 0.67 [0.43, 1.13] | 1.46 | yes |  |
| labels: best cross-tab cell | core: core role = 0 (K = 2,3,4) | 135 | 9407 | 1.22 [1.07, 1.71] |  |  |  |
| labels: best cross-tab cell | core: core role = 1 (K = 2,3,4) | 77 | 36234 | 0.61 [0.35, 1.11] |  |  |  |
| labels: best cross-tab cell | login_bot: login-flagged bot = 0 (K = 2) | 208 | 32239 | 0.96 [0.85, 1.18] |  |  |  |
| labels: best cross-tab cell | login_bot x core: login-flagged bot = 0, core role = 0 (K = 3,4) | 134 | 9016 | 1.16 [1.05, 1.48] |  |  |  |
| labels: best cross-tab cell | login_bot x core: login-flagged bot = 0, core role = 1 (K = 3,4) | 74 | 23223 | 0.90 [0.77, 1.18] |  |  |  |

**scikit-learn**

| block | row | actors | events | pooled | random slope mean | random slope converged | note |
|---|---|---|---|---|---|---|---|
| whole unit | all actors | 32 | 4644 | 0.71 [0.59, 0.88] | 0.88 [0.74, 2.14] | yes |  |
| labels: bot flag | without bot accounts |  |  | 0.68 | 0.86 | yes | point estimates only; no intervals exist |
| labels: activity tier | activity tier 1 (least active) |  |  |  |  |  | not reported (scikit-learn: only tier 3 has an E3 row) |
| labels: activity tier | activity tier 2 |  |  |  |  |  | not reported (scikit-learn: only tier 3 has an E3 row) |
| labels: activity tier | activity tier 3 (most active) | 14 | 4327 | 0.70 [0.57, 0.87] |  |  | no within-tier random slope fit (not run for this project) |

**all four projects**

| block | row | actors | events | pooled | random slope mean | random slope converged | note |
|---|---|---|---|---|---|---|---|
| whole unit | all actors | 797 | 136260 | 0.79 [0.63, 1.04] | 2.30 [2.12, 2.58] | yes |  |
| labels: bot flag | without bot accounts |  |  | 1.16 | 2.09 | yes | point estimates only; no intervals exist |
| labels: activity tier | activity tier 1 (least active) | 223 | 2597 | 2.79 [2.21, 3.64] | 3.00 | no | random slope fit did not meet the stopping rule |
| labels: activity tier | activity tier 2 | 267 | 9211 | 2.05 [1.81, 2.37] | 2.38 | yes |  |
| labels: activity tier | activity tier 3 (most active) | 307 | 124452 | 0.76 [0.60, 1.00] | 1.83 | yes |  |
| labels: best cross-tab cell | login_bot: login-flagged bot = 0 (K = 2) | 781 | 90390 | 1.11 [1.03, 1.22] |  |  |  |
| labels: best cross-tab cell | login_bot: login-flagged bot = 1 (K = 2) | 16 | 45870 | 0.28 |  |  | 10-19 actors: no interval, per frame 6.4 |
| labels: best cross-tab cell | login_bot x core: login-flagged bot = 0, core role = 0 (K = 4) | 559 | 34406 | 1.36 [1.21, 1.59] |  |  |  |
| labels: best cross-tab cell | login_bot x core: login-flagged bot = 0, core role = 1 (K = 4) | 222 | 55984 | 1.01 [0.92, 1.12] |  |  |  |
| labels: best cross-tab cell | login_bot x core: login-flagged bot = 1, core role = 0 (K = 4) | 11 | 22784 | 0.38 |  |  | 10-19 actors: no interval, per frame 6.4 |


Note. Prior edge slope; intervals are 95% actor-bootstrap percentile intervals where they exist. Sources: whole unit and tier pooled values and intervals, divergence_long.csv (estimator E1 pooled, E3 activity_tier=k, random slope; columns estimate, ci_lo, ci_hi), checked against within_tier.csv (stat pooled_beta:prior_edge); within-tier random slope means, within_tier.csv (stat rs_mean:prior_edge; converged flag from stat converged; plain random slope, no intervals); without bot accounts, sens_pooled.csv (column nobots, estimator pooled_E1) and sens_random_slopes.csv (column nobots, estimator random_slope, quantity mean; converged from nobots_converged); cross-tab cells, crosstab_fits.csv (stat prior_edge; columns estimate, boot_lo, boot_hi), where each cross-tab is the best one (cells of 10 or more actors, plus the login-flagged bot cross-tab fitted by the merge rule) for each stable class count K per meta_crosstab_best.csv.

Random slope means for cross-tab cells were not fitted and are left blank. Random slopes were not fitted within tiers for scikit-learn. The volume-adjusted random slope was not fitted within tiers or cross-tab cells.
