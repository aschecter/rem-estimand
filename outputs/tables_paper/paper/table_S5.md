# Table S5. Initiation worlds: one-class slopes, opposing classes and the K chosen by BIC

| world | estimator | cumulative slope, one class: truth | cumulative slope, one class: bias | cumulative slope, one class: MC SD | recent slope, one class: truth | recent slope, one class: bias | recent slope, one class: MC SD | opposing classes, K=2, margin 0.1 | opposing classes, K=3, margin 0.1 | opposing classes, K=4, margin 0.1 | opposing classes, K=2, margin 0.05 | opposing classes, K=3, margin 0.05 | opposing classes, K=4, margin 0.05 | K chosen by BIC (replications of 100) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| equal rates | naive mixture | 0.000 | -0.227 | 0.032 | 0.000 | -0.003 | 0.013 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 4 (100) |
| equal rates | intensity mixture without frailty | 0.000 | 0.000 | 0.004 | 0.000 | -0.001 | 0.010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1 (100) |
| equal rates | intensity mixture with frailty | 0.000 | 0.000 | 0.004 | 0.000 | -0.002 | 0.010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1 (100) |
| three rate classes | naive mixture | 0.000 | 0.966 | 0.012 | 0.000 | 0.018 | 0.013 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 4 (100) |
| three rate classes | intensity mixture without frailty | 0.000 | 0.102 | 0.008 | 0.000 | 0.886 | 0.015 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 3 (100) |
| three rate classes | intensity mixture with frailty | 0.000 | 0.000 | 0.005 | 0.000 | 0.021 | 0.011 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 3 (100) |
| real activity skew | naive mixture | 0.000 | 0.991 | 0.022 | 0.000 | 0.012 | 0.022 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 4 (100) |
| real activity skew | intensity mixture without frailty | 0.000 | -0.028 | 0.001 | 0.000 | 1.039 | 0.001 | 0.00 | 0.00 | 0.00 | 1.00 | 0.74 | 0.73 | 4 (100) |
| real activity skew | intensity mixture with frailty | 0.000 | -0.001 | 0.004 | 0.000 | 0.013 | 0.012 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 4 (70), 3 (30) |
| real skew plus a common response to recent activity | naive mixture | 0.000 | 0.473 | 0.015 | 0.500 | 0.054 | 0.015 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 4 (100) |
| real skew plus a common response to recent activity | intensity mixture without frailty | 0.000 | -0.031 | 0.002 | 0.500 | 0.548 | 0.002 | 0.00 | 0.00 | 0.00 | 0.76 | 0.53 | 0.13 | 4 (100) |
| real skew plus a common response to recent activity | intensity mixture with frailty | 0.000 | 0.000 | 0.004 | 0.500 | 0.013 | 0.010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 3 (95), 2 (5) |

Note. Slopes on log(1 + prior total events) (cumulative activity) and log(1 + events in the past 7 days) (recent activity). The true cumulative slope is 0 in every world; the true recent slope is 0 in the first three worlds and 0.5 in the last. Bias and MC SD are over 100 replications of the one-class fit. Opposing classes: share of the 100 replications in which the fitted class slopes on cumulative activity lie on both sides of the truth by more than the margin (0.1 is the main margin; 0.05 is shown because the two disagree for the intensity mixture without frailty). Classes are summaries of the fitted mixture; in truth no class differs in these slopes.

Source: outputs/tables_paper/tab_s4_k1.csv (from outputs/round_b/s4_full/tables/k1_bias.csv, class_range_opposing.csv, bic_choice.csv). World codes in the source: W0 to W3 in the order listed.
