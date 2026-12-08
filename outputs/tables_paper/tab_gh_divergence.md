# Table: pooled estimate against actor-level estimates

**Block A. All four projects (797 actors), all statistics, estimate [95% actor-bootstrap interval]**

| estimator | prior edge | popularity | popularity squared | four cycle | target age | response | pull request | own target | out-in |
|---|---|---|---|---|---|---|---|---|---|
| pooled (E1) | 0.79 [0.63, 1.04] | -0.05 [-0.32, 0.22] | 0.14 [0.01, 0.26] | 0.01 [-0.10, 0.21] | -2.19 [-2.50, -1.87] | 0.04 [-0.06, 0.20] | -0.11 [-0.54, 0.33] | 1.28 [0.72, 1.99] |  |
| pooled with out-in (E5) | 0.80 [0.64, 1.04] | 0.83 [0.26, 1.40] | 0.14 [0.01, 0.26] | 0.05 [-0.06, 0.25] | -2.20 [-2.49, -1.87] | 0.08 [0.02, 0.21] | -0.09 [-0.55, 0.35] | 1.17 [0.50, 1.95] | -0.98 [-1.85, -0.14] |
| capped weights | 1.33 [1.22, 1.46] | -0.35 [-0.45, -0.19] | 0.11 [0.05, 0.16] | 0.44 [0.32, 0.57] | -2.00 [-2.15, -1.83] | 0.13 [0.05, 0.22] | -0.84 [-1.10, -0.49] | 1.12 [0.85, 1.37] |  |
| two-stage | 1.93 [1.62, 2.23] | -0.63 [-0.92, -0.29] | -0.16 [-0.43, 0.07] | 1.11 [0.83, 1.39] | -3.09 [-3.54, -2.78] | 0.70 [0.51, 0.93] | -1.19 [-1.91, -0.50] | 1.39 [0.94, 1.79] |  |
| random slope | 2.30 [2.12, 2.58] | -0.37 [-0.49, -0.26] | 0.08 [0.03, 0.12] | 0.59 [0.45, 0.74] | -2.17 [-2.27, -2.09] | 0.47 [0.39, 0.58] | -0.17 [-0.77, 0.41] | 0.13 [-0.19, 0.40] |  |
| volume-adjusted random slope | 2.77 [2.57, 3.04] | -0.35 [-0.49, -0.21] | 0.02 [-0.04, 0.09] | 0.71 [0.54, 0.90] | -2.01 [-2.11, -1.90] | 0.68 [0.56, 0.91] | -0.17 [-0.77, 0.40] | 0.11 [-0.20, 0.38] |  |

**Block B. Prior edge by project**

| unit | actors | pooled (E1) | pooled with out-in (E5) | capped weights | two-stage | random slope | volume-adjusted random slope |
|---|---|---|---|---|---|---|---|
| pytorch | 241 | 0.74 [0.50, 1.26] | 0.75 [0.49, 1.26] | 1.26 [1.14, 1.44] | 2.54 [2.01, 3.14] | 1.87 [1.68, 2.09] | 2.29 [1.98, 2.67] |
| home-assistant | 312 | 0.91 [0.70, 1.15] | 0.88 [0.63, 1.17] | 1.45 [1.28, 1.63] | 1.81 [1.26, 2.34] | 2.81 [2.44, 3.68] | 3.33 [2.83, 4.10] |
| rust | 212 | 0.70 [0.45, 1.15] | 0.71 [0.43, 1.16] | 1.21 [1.01, 1.42] | 1.41 [1.17, 1.70] | 1.92 [1.70, 2.36] | 2.18 [1.99, 2.58] |
| scikit-learn | 32 | 0.71 [0.59, 0.88] | 0.73 [0.61, 0.89] | 0.72 [0.61, 0.90] | 0.40 [-0.49, 1.10] | 0.88 [0.74, 2.14] | 1.14 [0.87, 2.44] |

Note. Source: outputs/round_b/full/tables/divergence_long.csv, columns estimate, ci_lo, ci_hi (95% percentile intervals, actor-cluster bootstrap, B = 200 within project), rows with estimator E1 pooled, E5 pooled + out-in, capped, two-stage E2_n100, random slope, random slope logn. Out-in exists only in the E5 fit. Two-stage uses actors with 100 or more events only (199 of 797 in the pooled unit; 88, 42, 12, 57 in the projects, table 3.1 row active_ge100_events). In scikit-learn (32 actors) the volume-adjusted interval comes from a bootstrap in which 41 of 200 resamples did not converge (rs_convergence). The CSV stacks both blocks (column block); block B rows carry prior edge only.
