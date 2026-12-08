# Table S6. Latent classes at class counts that pass the stability rule

| unit | K | class | accounts | median events per account | event share | bot accounts in class | share of class events from bot accounts | same, with the two automation accounts added after the pilot | prior edge, class slope [95%, all resamples] | target age, class slope [95%, all resamples] | common slope: pull request | common slope: own target | resamples reproducing the partition (of 200) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch | 2 | class 0 | 233 | 49.0 | 0.58 | 2 | 0.04 | 0.04 | 1.19 [0.14, 1.47] | -2.33 [-2.86, 0.12] | -0.11 | 1.03 | 0.425 |
| pytorch | 2 | class 1 | 8 | 502.5 | 0.42 | 4 | 0.96 | 0.96 | 0.51 [0.03, 1.24] | -3.83 [-4.81, -2.62] | -0.11 | 1.03 | 0.425 |
| pytorch | 3 | class 0 | 2 | 4890.5 | 0.19 | 1 | 0.99 | 0.99 | 0.06 [-0.27, 1.35] | -3.84 [-4.05, 1.17] | -0.26 | 0.59 | 0.355 |
| pytorch | 3 | class 1 | 234 | 48.5 | 0.58 | 2 | 0.04 | 0.04 | 1.23 [-0.25, 1.90] | -2.35 [-2.70, 1.13] | -0.26 | 0.59 | 0.355 |
| pytorch | 3 | class 2 | 5 | 612.0 | 0.24 | 3 | 0.95 | 0.95 | 0.74 [0.38, 1.49] | -4.38 [-5.05, -2.49] | -0.26 | 0.59 | 0.355 |
| home-assistant | 3 | class 0 | 297 | 11.0 | 0.69 | 1 | 0.0 | 0.0 | 1.09 [0.90, 2.21] | -2.08 [-2.42, -1.12] | -1.09 | 0.44 | 0.075 |
| home-assistant | 3 | class 1 | 1 | 6681.0 | 0.2 | 1 | 1.0 | 1.0 | -1.59 [-1.66, 1.28] | -2.83 [-2.95, -2.21] | -1.09 | 0.44 | 0.075 |
| home-assistant | 3 | class 2 | 14 | 7.0 | 0.11 | 2 | 0.72 | 0.72 | 0.30 [-0.77, 2.13] | 0.41 [-1.59, 1.59] | -1.09 | 0.44 | 0.075 |
| home-assistant | 4 | class 0 | 3 | 341.0 | 0.08 | 2 | 1.0 | 1.0 | -0.58 [-0.77, 1.23] | 1.47 [-1.87, 1.81] | -0.98 | -0.37 | 0.57 |
| home-assistant | 4 | class 1 | 287 | 9.0 | 0.27 | 1 | 0.0 | 0.0 | 1.50 [0.82, 4.52] | -1.38 [-1.93, 0.05] | -0.98 | -0.37 | 0.57 |
| home-assistant | 4 | class 2 | 1 | 6681.0 | 0.2 | 1 | 1.0 | 1.0 | -1.58 [-1.65, 1.14] | -2.81 [-2.93, -2.03] | -0.98 | -0.37 | 0.57 |
| home-assistant | 4 | class 3 | 21 | 456.0 | 0.45 | 0 | 0.0 | 0.0 | 0.96 [0.79, 2.02] | -2.31 [-2.77, -0.61] | -0.98 | -0.37 | 0.57 |
| rust | 2 | class 0 | 13 | 964.0 | 0.56 | 2 | 0.5 | 0.76 | 0.49 [0.15, 1.00] | -3.26 [-3.49, -2.65] | 0.62 | 0.9 | 0.405 |
| rust | 2 | class 1 | 199 | 29.0 | 0.44 | 2 | 0.03 | 0.03 | 1.17 [1.08, 1.88] | -1.83 [-2.17, -1.32] | 0.62 | 0.9 | 0.405 |
| rust | 3 | class 0 | 6 | 2922.0 | 0.43 | 2 | 0.66 | 1.0 | 0.35 [0.10, 0.93] | -3.27 [-3.93, -2.97] | 0.78 | 0.31 | 0.25 |
| rust | 3 | class 1 | 120 | 20.0 | 0.12 | 1 | 0.07 | 0.07 | 2.02 [1.20, 2.65] | -1.06 [-1.80, -0.40] | 0.78 | 0.31 | 0.25 |
| rust | 3 | class 2 | 86 | 77.0 | 0.46 | 1 | 0.01 | 0.01 | 1.09 [0.86, 1.35] | -2.41 [-3.24, -1.99] | 0.78 | 0.31 | 0.25 |
| rust | 4 | class 0 | 95 | 20.0 | 0.09 | 1 | 0.1 | 0.1 | 2.02 [1.65, 2.95] | -0.90 [-1.34, -0.14] | 0.71 | 0.55 | 0.13 |
| rust | 4 | class 1 | 105 | 45.0 | 0.36 | 1 | 0.02 | 0.02 | 1.11 [1.00, 1.72] | -2.17 [-2.51, -1.59] | 0.71 | 0.55 | 0.13 |
| rust | 4 | class 2 | 9 | 964.0 | 0.28 | 1 | 0.24 | 0.54 | 0.89 [0.68, 1.14] | -3.30 [-3.84, -2.50] | 0.71 | 0.55 | 0.13 |
| rust | 4 | class 3 | 3 | 2821.0 | 0.28 | 1 | 0.77 | 1.0 | 0.19 [0.08, 1.04] | -3.22 [-3.97, -2.15] | 0.71 | 0.55 | 0.13 |
| all four projects | 2 | class 0 | 39 | 462.0 | 0.43 | 9 | 0.71 | 0.83 | 0.52 [0.28, 0.98] | -3.58 [-3.85, -2.58] | -0.31 | 0.77 | 0.325 |
| all four projects | 2 | class 1 | 758 | 20.0 | 0.57 | 7 | 0.05 | 0.05 | 1.04 [0.52, 1.44] | -1.71 [-2.02, -0.13] | -0.31 | 0.77 | 0.325 |
| all four projects | 4 | class 0 | 7 | 341.0 | 0.03 | 2 | 0.57 | 0.57 | 0.40 [-0.75, 1.85] | 0.03 [-2.16, 1.69] | -0.18 | 0.61 | 0.325 |
| all four projects | 4 | class 1 | 18 | 1294.5 | 0.38 | 8 | 0.8 | 0.93 | 0.47 [-1.15, 0.97] | -3.57 [-4.21, -2.88] | -0.18 | 0.61 | 0.325 |
| all four projects | 4 | class 2 | 163 | 230.0 | 0.41 | 2 | 0.01 | 0.01 | 1.03 [0.05, 1.16] | -2.38 [-3.88, -2.26] | -0.18 | 0.61 | 0.325 |
| all four projects | 4 | class 3 | 609 | 14.0 | 0.17 | 4 | 0.05 | 0.05 | 1.95 [1.04, 2.22] | -1.53 [-2.48, -1.16] | -0.18 | 0.61 | 0.325 |

Note. Class counts K = 2 to 4 that pass the stability rule across 50 starts; scikit-learn has none. Class slopes carry 95% percentile intervals over all 200 bootstrap resamples, including resamples in which the partition does not reappear, so some are wide or span zero. The last column is the share of resamples whose partition has an adjusted Rand index (agreement between two partitions, 1 = identical, 0 = chance) of 0.80 or more with the full-data partition. Class numbers are the fit's own labels and carry no order across K. Classes are summaries of the fitted mixture, not a claim that discrete groups exist. Pull request and own target are common slopes shared by all classes (a choice made after seeing results). Accounts are counts only. The bot share uses the platform label or login flag; the next column adds the two automation accounts added after the pilot (rust only).

Source: outputs/tables_paper/tab_gh_mixture.csv (from mixture_classes.csv, mixture_boot_class_slopes.csv, mixture_boot_reproduction.csv in outputs/round_b/full/tables/).
