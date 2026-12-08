| world | family | cumulative slope, one class: truth | cumulative slope, one class: bias | cumulative slope, one class: MC SD | recent slope, one class: truth | recent slope, one class: bias | recent slope, one class: MC SD | opposing classes, K=2, margin 0.1 | opposing classes, K=3, margin 0.1 | opposing classes, K=4, margin 0.1 | opposing classes, K=2, margin 0.05 | opposing classes, K=3, margin 0.05 | opposing classes, K=4, margin 0.05 | K chosen by BIC (replications of 100) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W0: equal rates | naive mixture | 0.000 | -0.227 | 0.032 | 0.000 | -0.003 | 0.013 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 4 (100) |
| W0: equal rates | intensity, no frailty | 0.000 | 0.000 | 0.004 | 0.000 | -0.001 | 0.010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1 (100) |
| W0: equal rates | intensity with frailty | 0.000 | 0.000 | 0.004 | 0.000 | -0.002 | 0.010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1 (100) |
| W1: three rate classes | naive mixture | 0.000 | 0.966 | 0.012 | 0.000 | 0.018 | 0.013 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 4 (100) |
| W1: three rate classes | intensity, no frailty | 0.000 | 0.102 | 0.008 | 0.000 | 0.886 | 0.015 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 3 (100) |
| W1: three rate classes | intensity with frailty | 0.000 | 0.000 | 0.005 | 0.000 | 0.021 | 0.011 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 3 (100) |
| W2: real activity skew | naive mixture | 0.000 | 0.991 | 0.022 | 0.000 | 0.012 | 0.022 | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 4 (100) |
| W2: real activity skew | intensity, no frailty | 0.000 | -0.028 | 0.001 | 0.000 | 1.039 | 0.001 | 0.00 | 0.00 | 0.00 | 1.00 | 0.74 | 0.73 | 4 (100) |
| W2: real activity skew | intensity with frailty | 0.000 | -0.001 | 0.004 | 0.000 | 0.013 | 0.012 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 4 (70), 3 (30) |
| W3: real skew plus common recent-activity response | naive mixture | 0.000 | 0.473 | 0.015 | 0.500 | 0.054 | 0.015 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 4 (100) |
| W3: real skew plus common recent-activity response | intensity, no frailty | 0.000 | -0.031 | 0.002 | 0.500 | 0.548 | 0.002 | 0.00 | 0.00 | 0.00 | 0.76 | 0.53 | 0.13 | 4 (100) |
| W3: real skew plus common recent-activity response | intensity with frailty | 0.000 | -0.000 | 0.004 | 0.500 | 0.013 | 0.010 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 3 (95), 2 (5) |

Slopes on log(1 + prior total events) (cumulative) and log(1 + events in the past 7 days) (recent). Truth for cumulative is 0 in all worlds; for recent it is 0 in W0-W2 and 0.5 in W3. Bias and MC SD over 100 replications of the one-class fit. Opposing classes: share of the 100 replications in which the fitted class slopes lie on both sides of the cumulative truth by more than the margin (0.1 is the main margin; 0.05 shown because the two disagree for intensity, no frailty in W2 and W3). Classes are fitted summaries; the truth is that no class differs.
