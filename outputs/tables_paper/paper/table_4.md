# Table 4. The pooled estimate against actor-level estimates

**Block A. The pooled unit (all four projects, 797 actors), all statistics, estimate [95% interval]**

| estimator | prior edge | popularity | popularity squared | four cycle | target age | response | pull request | own target | out-in assortativity |
|---|---|---|---|---|---|---|---|---|---|
| pooled fit | 0.79 [0.63, 1.04] | -0.05 [-0.32, 0.22] | 0.14 [0.01, 0.26] | 0.01 [-0.10, 0.21] | -2.19 [-2.50, -1.87] | 0.04 [-0.06, 0.20] | -0.11 [-0.54, 0.33] | 1.28 [0.72, 1.99] |  |
| pooled fit with out-in assortativity | 0.80 [0.64, 1.04] | 0.83 [0.26, 1.40] | 0.14 [0.01, 0.26] | 0.05 [-0.06, 0.25] | -2.20 [-2.49, -1.87] | 0.08 [0.02, 0.21] | -0.09 [-0.55, 0.35] | 1.17 [0.50, 1.95] | -0.98 [-1.85, -0.14] |
| activity-interacted pooled fit (post hoc), at average activity | 1.91 (0.02) | -0.34 (0.03) | -0.06 (0.01) | 0.30 (0.02) | -1.58 (0.01) | 0.32 (0.01) | 0.00 (0.02) | 0.38 (0.03) |  |
| capped-weight fit | 1.33 [1.22, 1.46] | -0.35 [-0.45, -0.19] | 0.11 [0.05, 0.16] | 0.44 [0.32, 0.57] | -2.00 [-2.15, -1.83] | 0.13 [0.05, 0.22] | -0.84 [-1.10, -0.49] | 1.12 [0.85, 1.37] |  |
| two-stage fit (actors with 100+ events) | 1.93 [1.62, 2.23] | -0.63 [-0.92, -0.29] | -0.16 [-0.43, 0.07] | 1.11 [0.83, 1.39] | -3.09 [-3.54, -2.78] | 0.70 [0.51, 0.93] | -1.19 [-1.91, -0.50] | 1.39 [0.94, 1.79] |  |
| random-slope fit | 2.30 [2.12, 2.58] | -0.37 [-0.49, -0.26] | 0.08 [0.03, 0.12] | 0.59 [0.45, 0.74] | -2.17 [-2.27, -2.09] | 0.47 [0.39, 0.58] | -0.17 [-0.77, 0.41]† | 0.13 [-0.19, 0.40]† |  |
| volume-adjusted random-slope fit | 2.77 [2.57, 3.04] | -0.35 [-0.49, -0.21] | 0.02 [-0.04, 0.09] | 0.71 [0.54, 0.90] | -2.01 [-2.11, -1.90] | 0.68 [0.56, 0.91] | -0.17 [-0.77, 0.40]† | 0.11 [-0.20, 0.38]† |  |

**Block B. Prior edge by project**

| estimator | pytorch | home-assistant | rust | scikit-learn |
|---|---|---|---|---|
| pooled fit | 0.74 [0.50, 1.26] | 0.91 [0.70, 1.15] | 0.70 [0.45, 1.15] | 0.71 [0.59, 0.88] |
| pooled fit with out-in assortativity | 0.75 [0.49, 1.26] | 0.88 [0.63, 1.17] | 0.71 [0.43, 1.16] | 0.73 [0.61, 0.89] |
| activity-interacted pooled fit (post hoc), at average activity | 1.85 (0.04) | 2.34 (0.05) | 1.83 (0.04) | 0.89 (0.06) |
| capped-weight fit | 1.26 [1.14, 1.44] | 1.45 [1.28, 1.63] | 1.21 [1.01, 1.42] | 0.72 [0.61, 0.90] |
| two-stage fit (actors with 100+ events) | 2.54 [2.01, 3.14] | 1.81 [1.26, 2.34] | 1.41 [1.17, 1.70] | 0.40 [-0.49, 1.10] |
| random-slope fit | 1.87 [1.68, 2.09] | 2.81 [2.44, 3.68] | 1.92 [1.70, 2.36] | 0.88 [0.74, 2.14] |
| volume-adjusted random-slope fit | 2.29 [1.98, 2.67] | 3.33 [2.83, 4.10] | 2.18 [1.99, 2.58] | 1.14 [0.87, 2.44] |
| actors | 241 | 312 | 212 | 32 |
| actors with 100+ events (two-stage fit) | 88 | 42 | 57 | 12 |

**Block C. Spread of the prior edge slope across actors, and the volume term, estimate [95% interval]**

| unit | random-slope fit: SD of the prior edge slope | volume-adjusted fit: SD of the prior edge slope | volume-adjusted fit: volume term γ on prior edge | resamples meeting the stopping rule (of 200): random slope | same: volume-adjusted |
|---|---|---|---|---|---|
| all four projects | 0.98 [0.82, 1.25] | 0.50 [0.37, 0.64] | -0.94 [-1.13, -0.79] | 200 | 200 |
| pytorch | 0.66 [0.40, 0.86] | 0.34 [0.16, 0.49] | -0.71 [-1.00, -0.48] | 200 | 161 |
| home-assistant | 1.18 [0.86, 1.71] | 0.53 [0.26, 0.70] | -1.02 [-1.41, -0.68] | 196 | 132 |
| rust | 0.69 [0.51, 1.02] | 0.21 [0.11, 0.42] | -0.65 [-0.89, -0.53] | 200 | 141 |
| scikit-learn | 0.32 [0.05, 2.58] | 0.17 [0.02, 1.86] | -0.38 [-2.04, -0.12] | 195 | 159 |

Note. Intervals are 95% percentile intervals from an actor bootstrap within project (B = 200); they are not presented as calibrated. † Common slope shared by all actors, not the mean of a random slope: pull request and own target were fitted as common slopes in both random-slope fits, a choice made after seeing results. Out-in assortativity enters only the second fit. The two-stage fit uses actors with 100 or more events only (199 of 797 in the pooled unit), so it describes a different set of actors from the other rows.

The activity-interacted pooled fit was added after seeing results. It interacts each of the six network statistics with standardized log activity in the history period (pull request and own target enter as main effects only); the entry is the slope at average activity with its naive standard error in parentheses. The naive standard errors ignore clustering by actor and are too small; no bootstrap interval exists for this fit. In the pooled unit activity is standardized over all 797 actors; standardizing within project gives 1.87 on prior edge.

Block C: the volume term γ is the change in an actor's expected prior edge slope per standard deviation of log event count in the volume-adjusted random-slope fit (pooled unit -0.94 [-1.13, -0.79]). Intervals use all 200 resamples, including those in which the fit did not meet the stopping rule; the last two columns give how many did.

Sources: outputs/round_b/full/tables/divergence_long.csv (estimate, ci_lo, ci_hi); rs_boot.csv (quantity sd and gamma, columns full, lo_all, hi_all), checked against rs_main.csv (version primary); rs_convergence.csv; outputs/round_b/full/g4/e5w_posthoc.json (beta, se_naive), checked against g4_summary.csv. The CSV stacks the three blocks (column block).
