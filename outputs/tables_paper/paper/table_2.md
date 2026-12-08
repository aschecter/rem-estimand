# Table 2. What each estimator recovers in simulation: bias by estimator, target and cell family

| estimator | bias scored against | statistic | homogeneous (1 cell) | continuous slopes unrelated to activity (2 cells) | continuous slopes tracking activity (4 cells) | two classes (3 cells) |
|---|---|---|---|---|---|---|
| pooled fit | pooled target (E1) | prior edge | 0.00 | 0.00 | 0.00 | 0.00 |
| pooled fit | pooled target (E1) | popularity | 0.00 | 0.00 | 0.00 | 0.00 |
| pooled fit | actor average (E2) | prior edge | 0.00 | -0.43 to -0.20 | +0.41 to +0.69 | -0.39 to -0.38 |
| pooled fit | actor average (E2) | popularity | 0.00 | -0.14 to -0.06 | +0.60 to +0.97 | -0.41 to -0.39 |
| activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) | prior edge | 0.00 | 0.00 | 0.00 | 0.00 |
| activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) | popularity | 0.00 | 0.00 | 0.00 | 0.00 |
| activity-interacted pooled fit, slope at average activity | actor average (E2) | prior edge | 0.00 | -0.52 to -0.27 | -0.29 to -0.03 | -0.10 |
| activity-interacted pooled fit, slope at average activity | actor average (E2) | popularity | 0.00 | -0.17 to -0.06 | -0.10 to -0.01 | -0.22 to -0.21 |
| capped-weight fit | actor average (E2) | prior edge | 0.00 | -0.50 to -0.26 | -0.23 to +0.13 | -0.20 |
| capped-weight fit | actor average (E2) | popularity | 0.00 | -0.17 to -0.07 | +0.19 to +0.29 | -0.30 to -0.29 |
| two-stage fit | actor average over actors with 100+ events | prior edge | +0.04 | +0.07 to +0.14 | +0.09 to +0.21 | -0.01 to 0.00 |
| two-stage fit | actor average over actors with 100+ events | popularity | +0.03 | +0.02 | +0.04 to +0.07 | +0.01 to +0.02 |
| two-stage fit | actor average (E2) | prior edge | +0.04 | +0.08 to +0.13 | +0.57 to +1.42 | -0.34 to -0.33 |
| two-stage fit | actor average (E2) | popularity | +0.03 | +0.02 to +0.03 | +0.51 to +1.32 | -0.16 to -0.15 |
| random-slope fit | actor average (E2) | prior edge | +0.01 | 0.00 | +0.15 to +0.20 | +0.08 |
| random-slope fit | actor average (E2) | popularity | +0.01 | 0.00 | +0.09 to +0.14 | -0.08 |
| volume-adjusted random-slope fit | actor average (E2) | prior edge | +0.02 | -0.01 | -0.11 to -0.03 | +0.19 |
| volume-adjusted random-slope fit | actor average (E2) | popularity | +0.02 | -0.01 to 0.00 | -0.10 to 0.00 | -0.04 |
| subgroup fits (two labeled groups) | labeled-group estimate (E3) | prior edge | 0.00 | 0.00 | 0.00 | 0.00 |
| subgroup fits (two labeled groups) | labeled-group estimate (E3) | popularity | 0.00 | 0.00 | 0.00 | 0.00 |
| subgroup fits (two labeled groups) | slope of the class the label is aligned with (E4) | prior edge | n/a | n/a | n/a | -0.79 to +1.26 |
| subgroup fits (two labeled groups) | slope of the class the label is aligned with (E4) | popularity | n/a | n/a | n/a | -0.61 to +0.44 |
| mixture, class-weighted mean at the K chosen by BIC | actor average (E2) | prior edge | 0.00 | -0.15 to -0.04 | +0.10 to +0.13 | -0.03 |
| mixture, class-weighted mean at the K chosen by BIC | actor average (E2) | popularity | 0.00 | -0.06 to -0.02 | +0.15 to +0.27 | -0.02 to -0.01 |
| mixture, class slopes at K = 2 | true class slopes (E4) | prior edge | n/a | n/a | n/a | 0.00 |
| mixture, class slopes at K = 2 | true class slopes (E4) | popularity | n/a | n/a | n/a | 0.00 |

Note. Each entry is the range, over the cells of that family, of the bias (mean estimate minus the exact target, 100 replications per cell) on the prior edge and popularity slopes; a single value means the range rounds to one number. The column 'bias scored against' names the target of each row. Rows scored against a target that is not the estimator's own show how far the estimator sits from the actor average (or, for subgroup fits, from the slope of the class its label is aligned with). The moderated slope is evaluated at average activity. Two-stage fits use actors with 100 or more events and its own target is the actor average over those actors. The mixture row uses the class count chosen by BIC (1 in the homogeneous cell, 4 in every continuous-slope cell, 2 in every two-class cell); its class-weighted mean is scored against the actor average, and its class slopes at K = 2 against the true class slopes. n/a: the target is not defined in that family. True values: prior edge 1.0 and popularity 0.5 in the homogeneous cell; in the two-class cells the class slopes are 1.0 and -1.0 on prior edge and 0.5 and -0.5 on popularity (actor average 0.60 and 0.30).

Sources: outputs/sim_full/tables/recovery_target.csv (own target), recovery_cross.csv (other targets), mixture_class_recovery_S3_K2.csv (class slopes), mixture_bic_choice.csv (K). Cells: S1; S2 with r2 = 0 (slope SD 0.5, 1.0); S2 with r2 = 0.5 or 0.9 (slope SD 0.5, 1.0); S3 with rho = 0, 0.5, 0.9.
