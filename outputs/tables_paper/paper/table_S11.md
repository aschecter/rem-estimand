# Table S11. Prior-edge estimates by project, and the spread of the prior-edge slope, the volume term and bootstrap convergence by unit.

**Panel A. Prior edge by project**

| Estimator | pytorch | home-assistant | rust | scikit-learn |
|---|---|---|---|---|
| pooled fit | 0.74 [0.50, 1.26] | 0.91 [0.70, 1.15] | 0.70 [0.45, 1.15] | 0.71 [0.59, 0.88] |
| pooled fit with out-in assortativity | 0.75 [0.49, 1.26] | 0.88 [0.63, 1.17] | 0.71 [0.43, 1.16] | 0.73 [0.61, 0.89] |
| activity-interacted pooled fit (at mean activity) | 1.85 (0.04) | 2.34 (0.05) | 1.83 (0.04) | 0.89 (0.06) |
| capped-weight fit | 1.26 [1.14, 1.44] | 1.45 [1.28, 1.63] | 1.21 [1.01, 1.42] | 0.72 [0.61, 0.90] |
| two-stage fit (actors with 100+ events) | 2.54 [2.01, 3.14] | 1.81 [1.26, 2.34] | 1.41 [1.17, 1.70] | 0.40 [-0.49, 1.10] |
| random-slope fit | 1.87 [1.68, 2.09] | 2.81 [2.44, 3.68] | 1.92 [1.70, 2.36] | 0.88 [0.74, 2.14] |
| volume-adjusted random-slope fit | 2.29 [1.98, 2.67] | 3.33 [2.83, 4.10] | 2.18 [1.99, 2.58] | 1.14 [0.87, 2.44] |

**Panel B. Slope spread, volume term and convergence**

| Unit | Random-slope fit: SD of prior-edge slope | Volume-adjusted fit: SD of prior-edge slope | Volume term γ on prior edge | Converged resamples (of 200): random slope | Converged resamples (of 200): volume-adjusted |
|---|---|---|---|---|---|
| all four projects | 0.98 [0.82, 1.25] | 0.50 [0.37, 0.64] | -0.94 [-1.13, -0.79] | 200 | 200 |
| pytorch | 0.66 [0.40, 0.86] | 0.34 [0.16, 0.49] | -0.71 [-1.00, -0.48] | 200 | 161 |
| home-assistant | 1.18 [0.86, 1.71] | 0.53 [0.26, 0.70] | -1.02 [-1.41, -0.68] | 196 | 132 |
| rust | 0.69 [0.51, 1.02] | 0.21 [0.11, 0.42] | -0.65 [-0.89, -0.53] | 200 | 141 |
| scikit-learn | 0.32 [0.05, 2.58] | 0.17 [0.02, 1.86] | -0.38 [-2.04, -0.12] | 195 | 159 |

Note. Panel A reports prior-edge estimates with 95% percentile intervals from an actor bootstrap within project (B = 200); Figure 4b plots the same values. The activity-interacted pooled fit is exploratory and reports naive standard errors in parentheses. The two-stage fit uses actors with 100 or more events only. Panel B reports, for each unit, the standard deviation of the prior-edge slope across actors in the two random-slope fits, the volume term γ (the change in an actor’s expected prior-edge slope per standard deviation of log event count), and the number of bootstrap resamples that met the stopping rule. Intervals in Panel B use all 200 resamples, converged or not.
