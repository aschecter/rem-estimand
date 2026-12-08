# Table: refit with a random intercept per target

| unit | specification | coefficient | plain | with random intercept per target | shift | bootstrap half-width | shift / half-width | flags | random intercept SD | variance not at maximum |
|---|---|---|---|---|---|---|---|---|---|---|
| pytorch | pooled (E1) | prior edge | 0.744 | 0.696 | -0.048 | 0.380 | 0.12 |  | 0.82 |  |
| pytorch | pooled (E1) | popularity | -1.027 | -1.278 | -0.250 | 0.551 | 0.45 |  | 0.82 |  |
| pytorch | pooled (E1) | popularity squared | 0.376 | 0.372 | -0.004 | 0.172 | 0.02 |  | 0.82 |  |
| pytorch | pooled (E1) | four cycle | 0.564 | 0.605 | 0.042 | 0.379 | 0.11 |  | 0.82 |  |
| pytorch | pooled (E1) | target age | -2.815 | -2.913 | -0.099 | 0.383 | 0.26 |  | 0.82 |  |
| pytorch | pooled (E1) | response | 0.141 | 0.150 | 0.009 | 0.217 | 0.04 |  | 0.82 |  |
| pytorch | pooled (E1) | pull request | 0.178 | 0.266 | 0.088 | 1.074 | 0.08 |  | 0.82 |  |
| pytorch | pooled (E1) | own target | 1.536 | 1.568 | 0.033 | 0.876 | 0.04 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | prior edge | 0.746 | 0.699 | -0.047 | 0.388 | 0.12 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | popularity | -0.416 | -0.730 | -0.314 | 1.363 | 0.23 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | popularity squared | 0.369 | 0.371 | 0.003 | 0.173 | 0.01 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | four cycle | 0.579 | 0.628 | 0.049 | 0.386 | 0.13 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | target age | -2.809 | -2.909 | -0.099 | 0.384 | 0.26 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | response | 0.170 | 0.175 | 0.005 | 0.173 | 0.03 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | pull request | 0.195 | 0.273 | 0.079 | 1.069 | 0.07 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | own target | 1.450 | 1.489 | 0.039 | 1.034 | 0.04 |  | 0.82 |  |
| pytorch | pooled with out-in (E5) | out-in | -0.635 | -0.580 | 0.056 | 1.904 | 0.03 |  | 0.82 |  |
| home-assistant | pooled (E1) | prior edge | 0.907 | 0.867 | -0.040 | 0.224 | 0.18 |  | 0.56 |  |
| home-assistant | pooled (E1) | popularity | -0.268 | -0.366 | -0.098 | 0.190 | 0.51 |  | 0.56 |  |
| home-assistant | pooled (E1) | popularity squared | 0.263 | 0.302 | 0.038 | 0.120 | 0.32 |  | 0.56 |  |
| home-assistant | pooled (E1) | four cycle | 0.081 | 0.050 | -0.031 | 0.218 | 0.14 |  | 0.56 |  |
| home-assistant | pooled (E1) | target age | -1.726 | -1.720 | 0.006 | 0.642 | 0.01 |  | 0.56 |  |
| home-assistant | pooled (E1) | response | -0.025 | -0.004 | 0.021 | 0.389 | 0.05 |  | 0.56 |  |
| home-assistant | pooled (E1) | pull request | -0.894 | -0.928 | -0.035 | 0.857 | 0.04 |  | 0.56 |  |
| home-assistant | pooled (E1) | own target | 0.817 | 0.801 | -0.016 | 1.204 | 0.01 |  | 0.56 |  |
| home-assistant | pooled with out-in (E5) | prior edge | 0.882 | 0.842 | -0.040 | 0.270 | 0.15 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | popularity | 1.120 | 0.989 | -0.131 | 0.927 | 0.14 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | popularity squared | 0.243 | 0.277 | 0.034 | 0.100 | 0.34 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | four cycle | 0.133 | 0.111 | -0.022 | 0.208 | 0.10 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | target age | -1.712 | -1.706 | 0.006 | 0.628 | 0.01 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | response | 0.145 | 0.154 | 0.009 | 0.307 | 0.03 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | pull request | -0.922 | -0.960 | -0.038 | 0.861 | 0.04 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | own target | 0.654 | 0.665 | 0.011 | 1.218 | 0.01 |  | 0.53 |  |
| home-assistant | pooled with out-in (E5) | out-in | -1.660 | -1.608 | 0.052 | 1.075 | 0.05 |  | 0.53 |  |
| rust | pooled (E1) | prior edge | 0.696 | 0.649 | -0.047 | 0.350 | 0.13 |  | 1.41 |  |
| rust | pooled (E1) | popularity | -0.293 | -0.634 | -0.341 | 0.404 | 0.84 |  | 1.41 |  |
| rust | pooled (E1) | popularity squared | 0.240 | 0.278 | 0.038 | 0.150 | 0.26 |  | 1.41 |  |
| rust | pooled (E1) | four cycle | -0.000 | -0.250 | -0.250 | 0.231 | 1.08 | shift exceeds half-width | 1.41 |  |
| rust | pooled (E1) | target age | -2.394 | -2.847 | -0.452 | 0.220 | 2.06 | shift exceeds half-width | 1.41 |  |
| rust | pooled (E1) | response | 0.059 | 0.077 | 0.018 | 0.116 | 0.15 |  | 1.41 |  |
| rust | pooled (E1) | pull request | 0.533 | 0.809 | 0.277 | 0.610 | 0.45 |  | 1.41 |  |
| rust | pooled (E1) | own target | 1.610 | 1.632 | 0.022 | 1.065 | 0.02 |  | 1.41 |  |
| rust | pooled with out-in (E5) | prior edge | 0.707 | 0.652 | -0.054 | 0.366 | 0.15 |  | 1.29 | yes |
| rust | pooled with out-in (E5) | popularity | -0.003 | -0.447 | -0.444 | 0.769 | 0.58 |  | 1.29 | yes |
| rust | pooled with out-in (E5) | popularity squared | 0.243 | 0.275 | 0.032 | 0.143 | 0.22 |  | 1.29 | yes |
| rust | pooled with out-in (E5) | four cycle | 0.007 | -0.226 | -0.233 | 0.248 | 0.94 | sign change | 1.29 | yes |
| rust | pooled with out-in (E5) | target age | -2.394 | -2.793 | -0.399 | 0.224 | 1.78 | shift exceeds half-width | 1.29 | yes |
| rust | pooled with out-in (E5) | response | 0.063 | 0.077 | 0.014 | 0.100 | 0.14 |  | 1.29 | yes |
| rust | pooled with out-in (E5) | pull request | 0.528 | 0.778 | 0.250 | 0.618 | 0.40 |  | 1.29 | yes |
| rust | pooled with out-in (E5) | own target | 1.576 | 1.604 | 0.029 | 1.116 | 0.03 |  | 1.29 | yes |
| rust | pooled with out-in (E5) | out-in | -0.316 | -0.169 | 0.147 | 1.137 | 0.13 |  | 1.29 | yes |
| scikit-learn | pooled (E1) | prior edge | 0.710 | 0.614 | -0.097 | 0.147 | 0.66 |  | 1.49 |  |
| scikit-learn | pooled (E1) | popularity | -0.104 | 0.045 | 0.149 | 0.381 | 0.39 | sign change | 1.49 |  |
| scikit-learn | pooled (E1) | popularity squared | 0.125 | 0.021 | -0.104 | 0.151 | 0.69 |  | 1.49 |  |
| scikit-learn | pooled (E1) | four cycle | -0.263 | -0.678 | -0.414 | 0.264 | 1.57 | shift exceeds half-width | 1.49 |  |
| scikit-learn | pooled (E1) | target age | -1.742 | -2.015 | -0.274 | 0.453 | 0.60 |  | 1.49 |  |
| scikit-learn | pooled (E1) | response | 0.016 | 0.051 | 0.035 | 0.140 | 0.25 |  | 1.49 |  |
| scikit-learn | pooled (E1) | pull request | 0.122 | 0.446 | 0.323 | 0.632 | 0.51 |  | 1.49 |  |
| scikit-learn | pooled (E1) | own target | 0.692 | 0.772 | 0.079 | 0.417 | 0.19 |  | 1.49 |  |
| scikit-learn | pooled with out-in (E5) | prior edge | 0.730 | 0.633 | -0.097 | 0.140 | 0.69 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | popularity | 1.560 | 1.669 | 0.110 | 1.332 | 0.08 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | popularity squared | 0.114 | 0.010 | -0.104 | 0.150 | 0.70 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | four cycle | -0.242 | -0.632 | -0.390 | 0.265 | 1.47 | shift exceeds half-width | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | target age | -1.738 | -2.007 | -0.269 | 0.428 | 0.63 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | response | 0.034 | 0.070 | 0.036 | 0.143 | 0.25 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | pull request | 0.120 | 0.443 | 0.322 | 0.628 | 0.51 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | own target | 0.602 | 0.672 | 0.070 | 0.402 | 0.17 |  | 1.48 |  |
| scikit-learn | pooled with out-in (E5) | out-in | -1.683 | -1.661 | 0.022 | 1.312 | 0.02 |  | 1.48 |  |
| all four projects | pooled (E1) | prior edge | 0.788 | 0.734 | -0.054 | 0.206 | 0.26 |  | 0.93 |  |
| all four projects | pooled (E1) | popularity | -0.054 | -0.209 | -0.155 | 0.271 | 0.57 |  | 0.93 |  |
| all four projects | pooled (E1) | popularity squared | 0.136 | 0.110 | -0.026 | 0.130 | 0.20 |  | 0.93 |  |
| all four projects | pooled (E1) | four cycle | 0.010 | -0.065 | -0.075 | 0.155 | 0.49 | sign change | 0.93 |  |
| all four projects | pooled (E1) | target age | -2.189 | -2.299 | -0.110 | 0.316 | 0.35 |  | 0.93 |  |
| all four projects | pooled (E1) | response | 0.037 | 0.051 | 0.013 | 0.131 | 0.10 |  | 0.93 |  |
| all four projects | pooled (E1) | pull request | -0.106 | -0.054 | 0.052 | 0.434 | 0.12 |  | 0.93 |  |
| all four projects | pooled (E1) | own target | 1.278 | 1.344 | 0.066 | 0.632 | 0.10 |  | 0.93 |  |
| all four projects | pooled with out-in (E5) | prior edge | 0.797 | 0.743 | -0.054 | 0.200 | 0.27 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | popularity | 0.828 | 0.608 | -0.220 | 0.571 | 0.39 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | popularity squared | 0.139 | 0.114 | -0.024 | 0.123 | 0.20 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | four cycle | 0.048 | -0.022 | -0.069 | 0.152 | 0.45 | sign change | 0.92 |  |
| all four projects | pooled with out-in (E5) | target age | -2.196 | -2.302 | -0.106 | 0.312 | 0.34 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | response | 0.079 | 0.085 | 0.006 | 0.098 | 0.07 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | pull request | -0.089 | -0.048 | 0.041 | 0.452 | 0.09 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | own target | 1.165 | 1.248 | 0.083 | 0.725 | 0.11 |  | 0.92 |  |
| all four projects | pooled with out-in (E5) | out-in | -0.981 | -0.898 | 0.082 | 0.856 | 0.10 |  | 0.92 |  |

Note. Source: outputs/refit_full/refit_criterion.csv (columns plain, random_intercept, shift, boot_half_width, shift_over_half_width, exceeds_half_width, sign_change, ri_sd, profile_not_max). Rule (frame 6.1): a coefficient is flagged if it changes sign or shifts by more than its actor-bootstrap interval half-width. The shift-over-half-width column is reported as an absolute ratio in the source. The coefficient estimates are those of the stratified model with a normal random intercept per target.

The rust E5 fit is flagged variance not at maximum (profile_not_max): its integrated likelihood is higher at twice the fitted variance, so its random-intercept SD is below the maximum and its shifts are a lower bound in size. All five E1 fits and the other four E5 fits are not flagged. The model uses a diagonal approximation (coxme); in scikit-learn it understates the variance by about 12%.
