# Table S8. Sensitivity fits

**prior edge**

| fit | all four projects | pytorch | home-assistant | rust | scikit-learn |
|---|---|---|---|---|---|
| pooled fit: main | 0.79 | 0.74 | 0.91 | 0.70 | 0.71 |
| pooled fit: history without bot actions | 0.78 | 0.70 | 0.92 | 0.69 | 0.70 |
| pooled fit: Butts scaling (different scale) | 8.22 | 11.29 | 13.26 | 5.07 | 5.50 |
| Butts scaling: same sign as main | yes | yes | yes | yes | yes |
| random-slope fit: main | 2.30 | 1.87 | 2.81 | 1.92 | 0.88 |
| random-slope fit: actors with 10+ events | 2.14 | 1.85 | 2.63 | 1.89 | 0.84 |
| volume-adjusted fit: main | 2.77 | 2.29 | 3.33 | 2.18 | 1.14 |
| volume-adjusted fit: actors with 10+ events | 2.29 | 2.05 | 2.68 | 1.97 | 0.95 |
| actors with 10+ events | 542 | 190 | 166 | 163 | 23 |
| two-stage fit: main (mean) | 1.93 | 2.54 | 1.81 | 1.41 | 0.40 |
| two-stage fit: without actors with any |slope| > 5 | 1.42 | 1.57 | 1.45 | 1.34 | 0.75 |
| two-stage fit: median | 1.47 | 1.72 | 1.55 | 1.25 | 0.75 |
| two-stage actors: all / after trimming | 199 / 147 | 88 / 58 | 42 / 35 | 57 / 44 | 12 / 10 |

**response**

| fit | all four projects | pytorch | home-assistant | rust | scikit-learn |
|---|---|---|---|---|---|
| pooled fit: main | 0.04 | 0.14 | -0.03 | 0.06 | 0.02 |
| pooled fit: history without bot actions | 0.04 | 0.12 | -0.09 | 0.06 | 0.01 |
| pooled fit: Butts scaling (different scale) | 0.17 | 0.18 | 0.16 | 0.17 | 0.14 |
| Butts scaling: same sign as main | yes | yes | no | yes | yes |
| random-slope fit: main | 0.47 | 0.38 | 1.04 | 0.27 | 0.53 |
| random-slope fit: actors with 10+ events | 0.45 | 0.37 | 0.97 | 0.24 | 0.48 |
| volume-adjusted fit: main | 0.68 | 0.57 | 1.37 | 0.46 | 0.76 |
| volume-adjusted fit: actors with 10+ events | 0.57 | 0.45 | 1.14 | 0.34 | 0.61 |
| actors with 10+ events | 542 | 190 | 166 | 163 | 23 |
| two-stage fit: main (mean) | 0.70 | 0.74 | 1.25 | 0.32 | 0.22 |
| two-stage fit: without actors with any |slope| > 5 | 0.49 | 0.44 | 0.95 | 0.24 | 0.21 |
| two-stage fit: median | 0.29 | 0.31 | 0.85 | 0.16 | 0.15 |
| two-stage actors: all / after trimming | 199 / 147 | 88 / 58 | 42 / 35 | 57 / 44 | 12 / 10 |


Note. Point estimates; none of these fits was bootstrapped. 'History without bot actions': the history statistics are recomputed leaving out actions by bot accounts, with all actors kept as choosers. 'Butts scaling': statistics scaled as shares of past events rather than logged counts; the coefficients are on a different scale and only their sign is comparable with the main fit. These two versions exist for the pooled fits only; the random-slope, two-stage and mixture fits were not rerun under them. 'Actors with 10+ events' refits both random-slope fits on actors with at least 10 modeled events (all ten fits met the stopping rule). Two-stage fit: the main entry is the unweighted mean of per-actor slopes over actors with 100 or more events; the trimmed entry drops actors with any slope above 5 in absolute value; the median is over all two-stage actors. The fits without bot accounts are in Table 5.

Sources: outputs/round_b/full/tables/sens_pooled.csv (estimator pooled_E1; columns primary, humanhist, butts, butts_sign_agrees), sens_random_slopes.csv (quantity mean; columns primary, chooser10), two_stage_means.csv (sets 'all', 'drop actors with any |slope| > 5', 'median (all)'), integrity_counts.csv (version chooser10).
