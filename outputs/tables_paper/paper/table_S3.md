# Table S3. Simulation recovery, every cell and estimator

| cell | estimator | target | K | prior edge: truth | prior edge: estimate | prior edge: bias | prior edge: MC SE | prior edge: flag | popularity: truth | popularity: estimate | popularity: bias | popularity: MC SE | popularity: flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homogeneous | pooled fit | pooled target (E1) |  | 1.000 | 1.000 | 0.000 | 0.001 |  | 0.500 | 0.501 | 0.001 | 0.001 |  |
| homogeneous | random-slope fit | actor average (E2) |  | 1.000 | 1.007 | 0.007 | 0.001 |  | 0.500 | 0.509 | 0.009 | 0.002 |  |
| homogeneous | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 1.019 | 0.019 | 0.002 |  | 0.500 | 0.517 | 0.017 | 0.002 |  |
| homogeneous | capped-weight fit | actor average (E2) |  | 1.000 | 1.000 | 0.000 | 0.001 |  | 0.500 | 0.503 | 0.003 | 0.002 |  |
| homogeneous | two-stage fit | actor average over actors with 100+ events |  | 1.000 | 1.042 | 0.042 | 0.003 |  | 0.500 | 0.528 | 0.028 | 0.003 |  |
| homogeneous | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 1.000 | 0.997 | -0.003 | 0.001 |  | 0.500 | 0.503 | 0.003 | 0.001 |  |
| homogeneous | mixture, class-weighted mean | actor average (E2) | 1 | 1.000 | 1.000 | 0.000 | 0.001 |  | 0.500 | 0.501 | 0.001 | 0.001 |  |
| homogeneous | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 1.000 | 1.001 | 0.001 | 0.001 |  | 0.500 | 0.498 | -0.002 | 0.001 |  |
| homogeneous | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 1.000 | 0.999 | -0.001 | 0.001 |  | 0.500 | 0.504 | 0.004 | 0.001 |  |
| homogeneous | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 1.000 | 1.000 | 0.000 | 0.001 |  | 0.500 | 0.504 | 0.004 | 0.002 |  |
| homogeneous | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | -0.002 | -0.002 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | pooled fit | pooled target (E1) |  | 0.796 | 0.795 | -0.001 | 0.000 |  | 0.443 | 0.443 | 0.000 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | random-slope fit | actor average (E2) |  | 1.000 | 0.999 | -0.001 | 0.002 |  | 0.500 | 0.501 | 0.001 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 0.987 | -0.013 | 0.003 |  | 0.500 | 0.499 | -0.001 | 0.003 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | capped-weight fit | actor average (E2) |  | 1.000 | 0.742 | -0.258 | 0.003 | * | 0.500 | 0.430 | -0.070 | 0.004 | * |
| continuous slopes, SD 0.5, share tied to activity 0.0 | two-stage fit | actor average over actors with 100+ events |  | 1.003 | 1.075 | 0.072 | 0.004 | * | 0.500 | 0.524 | 0.024 | 0.003 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 1.003 | 0.752 | -0.251 | 0.011 | * | 0.500 | 0.482 | -0.018 | 0.008 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | mixture, class-weighted mean | actor average (E2) | 4 | 1.000 | 0.956 | -0.044 | 0.004 |  | 0.500 | 0.483 | -0.017 | 0.004 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 0.783 | 0.782 | -0.001 | 0.001 |  | 0.444 | 0.444 | 0.000 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 0.819 | 0.818 | -0.001 | 0.001 |  | 0.453 | 0.452 | 0.000 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.730 | 0.729 | -0.001 | 0.001 |  | 0.439 | 0.439 | -0.001 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.0 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.027 | 0.027 | 0.000 | 0.000 |  | 0.004 | 0.004 | 0.000 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | pooled fit | pooled target (E1) |  | 1.466 | 1.465 | -0.001 | 0.001 |  | 1.104 | 1.104 | -0.001 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | random-slope fit | actor average (E2) |  | 1.000 | 1.147 | 0.147 | 0.002 | * | 0.500 | 0.624 | 0.124 | 0.002 | * |
| continuous slopes, SD 0.5, share tied to activity 0.5 | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 0.967 | -0.033 | 0.002 |  | 0.500 | 0.501 | 0.001 | 0.003 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | capped-weight fit | actor average (E2) |  | 1.000 | 1.005 | 0.005 | 0.003 |  | 0.500 | 0.709 | 0.209 | 0.003 | * |
| continuous slopes, SD 0.5, share tied to activity 0.5 | two-stage fit | actor average over actors with 100+ events |  | 1.471 | 1.565 | 0.094 | 0.005 | * | 0.970 | 1.011 | 0.042 | 0.003 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 1.471 | 1.583 | 0.112 | 0.004 | * | 0.970 | 1.252 | 0.283 | 0.005 | * |
| continuous slopes, SD 0.5, share tied to activity 0.5 | mixture, class-weighted mean | actor average (E2) | 4 | 1.000 | 1.101 | 0.101 | 0.003 | * | 0.500 | 0.673 | 0.173 | 0.004 | * |
| continuous slopes, SD 0.5, share tied to activity 0.5 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 1.456 | 1.455 | -0.001 | 0.001 |  | 1.096 | 1.094 | -0.002 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 1.448 | 1.448 | 0.000 | 0.001 |  | 1.077 | 1.077 | 0.001 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.854 | 0.852 | -0.002 | 0.001 |  | 0.457 | 0.459 | 0.002 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.5 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.366 | 0.367 | 0.001 | 0.001 |  | 0.349 | 0.348 | -0.001 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | pooled fit | pooled target (E1) |  | 1.688 | 1.688 | 0.000 | 0.001 |  | 1.290 | 1.290 | 0.000 | 0.001 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | random-slope fit | actor average (E2) |  | 1.000 | 1.197 | 0.197 | 0.002 | * | 0.500 | 0.643 | 0.143 | 0.003 | * |
| continuous slopes, SD 0.5, share tied to activity 0.9 | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 0.963 | -0.037 | 0.002 |  | 0.500 | 0.484 | -0.016 | 0.003 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | capped-weight fit | actor average (E2) |  | 1.000 | 1.131 | 0.131 | 0.002 | * | 0.500 | 0.789 | 0.289 | 0.002 | * |
| continuous slopes, SD 0.5, share tied to activity 0.9 | two-stage fit | actor average over actors with 100+ events |  | 1.627 | 1.719 | 0.092 | 0.004 | * | 1.126 | 1.164 | 0.038 | 0.004 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 1.627 | 1.873 | 0.247 | 0.004 | * | 1.126 | 1.488 | 0.363 | 0.003 | * |
| continuous slopes, SD 0.5, share tied to activity 0.9 | mixture, class-weighted mean | actor average (E2) | 4 | 1.000 | 1.120 | 0.120 | 0.002 | * | 0.500 | 0.648 | 0.148 | 0.003 | * |
| continuous slopes, SD 0.5, share tied to activity 0.9 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 1.666 | 1.666 | 0.000 | 0.002 |  | 1.272 | 1.274 | 0.002 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 1.673 | 1.673 | 0.001 | 0.001 |  | 1.261 | 1.261 | 0.000 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.968 | 0.969 | 0.001 | 0.001 |  | 0.487 | 0.486 | -0.001 | 0.002 |  |
| continuous slopes, SD 0.5, share tied to activity 0.9 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.477 | 0.477 | 0.000 | 0.001 |  | 0.472 | 0.473 | 0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | pooled fit | pooled target (E1) |  | 0.565 | 0.565 | 0.000 | 0.000 |  | 0.356 | 0.356 | -0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | random-slope fit | actor average (E2) |  | 1.000 | 0.997 | -0.003 | 0.003 |  | 0.500 | 0.502 | 0.002 | 0.003 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 0.990 | -0.010 | 0.004 |  | 0.500 | 0.489 | -0.011 | 0.004 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | capped-weight fit | actor average (E2) |  | 1.000 | 0.502 | -0.498 | 0.004 | * | 0.500 | 0.334 | -0.166 | 0.005 | * |
| continuous slopes, SD 1.0, share tied to activity 0.0 | two-stage fit | actor average over actors with 100+ events |  | 0.996 | 1.131 | 0.135 | 0.009 | * | 0.504 | 0.528 | 0.025 | 0.003 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 0.996 | 0.562 | -0.435 | 0.016 | * | 0.504 | 0.420 | -0.083 | 0.015 | * |
| continuous slopes, SD 1.0, share tied to activity 0.0 | mixture, class-weighted mean | actor average (E2) | 4 | 1.000 | 0.854 | -0.146 | 0.009 | * | 0.500 | 0.444 | -0.056 | 0.008 | * |
| continuous slopes, SD 1.0, share tied to activity 0.0 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 0.543 | 0.544 | 0.001 | 0.001 |  | 0.377 | 0.375 | -0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 0.598 | 0.597 | 0.000 | 0.001 |  | 0.347 | 0.346 | -0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.484 | 0.484 | 0.001 | 0.001 |  | 0.332 | 0.332 | 0.000 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.0 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.036 | 0.036 | 0.000 | 0.000 |  | 0.016 | 0.015 | 0.000 | 0.000 |  |
| continuous slopes, SD 1.0, share tied to activity 0.5 | pooled fit | pooled target (E1) |  | 1.409 | 1.409 | 0.000 | 0.001 |  | 1.269 | 1.268 | -0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.5 | random-slope fit | actor average (E2) |  | 1.000 | 1.169 | 0.169 | 0.002 | * | 0.500 | 0.594 | 0.094 | 0.003 | * |
| continuous slopes, SD 1.0, share tied to activity 0.5 | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 0.935 | -0.065 | 0.003 | * | 0.500 | 0.455 | -0.045 | 0.003 |  |
| continuous slopes, SD 1.0, share tied to activity 0.5 | capped-weight fit | actor average (E2) |  | 1.000 | 0.765 | -0.235 | 0.004 | * | 0.500 | 0.693 | 0.193 | 0.004 | * |
| continuous slopes, SD 1.0, share tied to activity 0.5 | two-stage fit | actor average over actors with 100+ events |  | 1.937 | 2.142 | 0.205 | 0.008 | * | 1.436 | 1.492 | 0.056 | 0.004 | * |
| continuous slopes, SD 1.0, share tied to activity 0.5 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 1.937 | 1.615 | -0.322 | 0.010 | * | 1.436 | 1.668 | 0.232 | 0.007 | * |
| continuous slopes, SD 1.0, share tied to activity 0.5 | mixture, class-weighted mean | actor average (E2) | 4 | 1.000 | 1.128 | 0.128 | 0.006 | * | 0.500 | 0.765 | 0.265 | 0.005 | * |
| continuous slopes, SD 1.0, share tied to activity 0.5 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 1.429 | 1.430 | 0.001 | 0.001 |  | 1.260 | 1.259 | -0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.5 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 1.369 | 1.369 | 0.000 | 0.001 |  | 1.249 | 1.248 | -0.001 | 0.002 |  |
| continuous slopes, SD 1.0, share tied to activity 0.5 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.710 | 0.710 | 0.001 | 0.001 |  | 0.405 | 0.401 | -0.003 | 0.002 |  |
| continuous slopes, SD 1.0, share tied to activity 0.5 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.619 | 0.619 | 0.000 | 0.000 |  | 0.617 | 0.619 | 0.002 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.9 | pooled fit | pooled target (E1) |  | 1.679 | 1.678 | -0.001 | 0.001 |  | 1.474 | 1.474 | 0.001 | 0.001 |  |
| continuous slopes, SD 1.0, share tied to activity 0.9 | random-slope fit | actor average (E2) |  | 1.000 | 1.198 | 0.198 | 0.002 | * | 0.500 | 0.586 | 0.086 | 0.003 | * |
| continuous slopes, SD 1.0, share tied to activity 0.9 | volume-adjusted random-slope fit | actor average (E2) |  | 1.000 | 0.891 | -0.109 | 0.003 | * | 0.500 | 0.403 | -0.097 | 0.003 | * |
| continuous slopes, SD 1.0, share tied to activity 0.9 | capped-weight fit | actor average (E2) |  | 1.000 | 0.872 | -0.128 | 0.003 | * | 0.500 | 0.765 | 0.265 | 0.003 | * |
| continuous slopes, SD 1.0, share tied to activity 0.9 | two-stage fit | actor average over actors with 100+ events |  | 2.250 | 2.420 | 0.170 | 0.007 | * | 1.754 | 1.823 | 0.068 | 0.005 | * |
| continuous slopes, SD 1.0, share tied to activity 0.9 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 2.250 | 2.014 | -0.236 | 0.009 | * | 1.754 | 2.032 | 0.278 | 0.004 | * |
| continuous slopes, SD 1.0, share tied to activity 0.9 | mixture, class-weighted mean | actor average (E2) | 4 | 1.000 | 1.121 | 0.121 | 0.003 | * | 0.500 | 0.676 | 0.176 | 0.004 | * |
| continuous slopes, SD 1.0, share tied to activity 0.9 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 1.684 | 1.682 | -0.002 | 0.002 |  | 1.462 | 1.464 | 0.002 | 0.002 |  |
| continuous slopes, SD 1.0, share tied to activity 0.9 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 1.634 | 1.634 | 0.000 | 0.002 |  | 1.446 | 1.446 | 0.000 | 0.002 |  |
| continuous slopes, SD 1.0, share tied to activity 0.9 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.931 | 0.932 | 0.000 | 0.001 |  | 0.483 | 0.484 | 0.001 | 0.002 |  |
| continuous slopes, SD 1.0, share tied to activity 0.9 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | 0.915 | 0.915 | 0.000 | 0.001 |  | 0.909 | 0.910 | 0.000 | 0.001 |  |
| two classes, label alignment 0.0 | pooled fit | pooled target (E1) |  | 0.204 | 0.204 | 0.000 | 0.000 |  | -0.110 | -0.110 | 0.001 | 0.001 |  |
| two classes, label alignment 0.0 | random-slope fit | actor average (E2) |  | 0.599 | 0.683 | 0.085 | 0.002 | * | 0.299 | 0.222 | -0.078 | 0.002 | * |
| two classes, label alignment 0.0 | volume-adjusted random-slope fit | actor average (E2) |  | 0.599 | 0.791 | 0.192 | 0.003 | * | 0.299 | 0.259 | -0.040 | 0.003 |  |
| two classes, label alignment 0.0 | capped-weight fit | actor average (E2) |  | 0.599 | 0.400 | -0.198 | 0.003 | * | 0.299 | 0.000 | -0.299 | 0.003 | * |
| two classes, label alignment 0.0 | two-stage fit | actor average over actors with 100+ events |  | 0.270 | 0.270 | 0.001 | 0.003 |  | 0.135 | 0.152 | 0.017 | 0.003 |  |
| two classes, label alignment 0.0 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 0.270 | 0.401 | 0.131 | 0.010 | * | 0.135 | -0.092 | -0.226 | 0.006 | * |
| two classes, label alignment 0.0 | mixture, class-weighted mean | actor average (E2) | 2 | 0.599 | 0.568 | -0.031 | 0.001 |  | 0.299 | 0.285 | -0.014 | 0.001 |  |
| two classes, label alignment 0.0 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 0.208 | 0.208 | 0.000 | 0.000 |  | -0.114 | -0.113 | 0.001 | 0.001 |  |
| two classes, label alignment 0.0 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | 0.262 | 0.262 | 0.000 | 0.001 |  | -0.060 | -0.061 | -0.001 | 0.002 |  |
| two classes, label alignment 0.0 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.502 | 0.502 | 0.000 | 0.000 |  | 0.084 | 0.087 | 0.002 | 0.001 |  |
| two classes, label alignment 0.0 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | -0.147 | -0.147 | 0.000 | 0.000 |  | -0.062 | -0.063 | -0.001 | 0.001 |  |
| two classes, label alignment 0.5 | pooled fit | pooled target (E1) |  | 0.206 | 0.206 | 0.000 | 0.000 |  | -0.094 | -0.094 | 0.000 | 0.001 |  |
| two classes, label alignment 0.5 | random-slope fit | actor average (E2) |  | 0.599 | 0.683 | 0.084 | 0.002 | * | 0.299 | 0.221 | -0.079 | 0.002 | * |
| two classes, label alignment 0.5 | volume-adjusted random-slope fit | actor average (E2) |  | 0.599 | 0.792 | 0.193 | 0.003 | * | 0.299 | 0.260 | -0.039 | 0.003 |  |
| two classes, label alignment 0.5 | capped-weight fit | actor average (E2) |  | 0.599 | 0.396 | -0.202 | 0.003 | * | 0.299 | 0.005 | -0.294 | 0.003 | * |
| two classes, label alignment 0.5 | two-stage fit | actor average over actors with 100+ events |  | 0.264 | 0.262 | -0.002 | 0.003 |  | 0.132 | 0.144 | 0.012 | 0.003 |  |
| two classes, label alignment 0.5 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 0.264 | 0.396 | 0.132 | 0.008 | * | 0.132 | -0.087 | -0.219 | 0.006 | * |
| two classes, label alignment 0.5 | mixture, class-weighted mean | actor average (E2) | 2 | 0.599 | 0.568 | -0.030 | 0.001 |  | 0.299 | 0.284 | -0.015 | 0.001 |  |
| two classes, label alignment 0.5 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 0.420 | 0.420 | 0.000 | 0.000 |  | 0.073 | 0.073 | 0.000 | 0.001 |  |
| two classes, label alignment 0.5 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | -0.307 | -0.308 | 0.000 | 0.001 |  | -0.342 | -0.343 | -0.001 | 0.001 |  |
| two classes, label alignment 0.5 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.497 | 0.497 | 0.000 | 0.000 |  | 0.088 | 0.090 | 0.002 | 0.001 |  |
| two classes, label alignment 0.5 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | -0.145 | -0.145 | 0.000 | 0.000 |  | -0.055 | -0.056 | -0.001 | 0.001 |  |
| two classes, label alignment 0.9 | pooled fit | pooled target (E1) |  | 0.214 | 0.214 | 0.000 | 0.000 |  | -0.101 | -0.101 | 0.000 | 0.001 |  |
| two classes, label alignment 0.9 | random-slope fit | actor average (E2) |  | 0.599 | 0.680 | 0.081 | 0.002 | * | 0.299 | 0.220 | -0.079 | 0.002 | * |
| two classes, label alignment 0.9 | volume-adjusted random-slope fit | actor average (E2) |  | 0.599 | 0.789 | 0.190 | 0.004 | * | 0.299 | 0.258 | -0.041 | 0.003 |  |
| two classes, label alignment 0.9 | capped-weight fit | actor average (E2) |  | 0.599 | 0.401 | -0.197 | 0.003 | * | 0.299 | -0.001 | -0.300 | 0.003 | * |
| two classes, label alignment 0.9 | two-stage fit | actor average over actors with 100+ events |  | 0.268 | 0.262 | -0.005 | 0.003 |  | 0.134 | 0.146 | 0.012 | 0.003 |  |
| two classes, label alignment 0.9 | two-stage fit, precision-weighted | actor average over actors with 100+ events |  | 0.268 | 0.398 | 0.130 | 0.010 | * | 0.134 | -0.094 | -0.228 | 0.006 | * |
| two classes, label alignment 0.9 | mixture, class-weighted mean | actor average (E2) | 2 | 0.599 | 0.568 | -0.031 | 0.001 |  | 0.299 | 0.284 | -0.015 | 0.001 |  |
| two classes, label alignment 0.9 | subgroup fits, labeled group 1 | labeled-group estimate (E3) |  | 0.805 | 0.805 | 0.000 | 0.001 |  | 0.352 | 0.352 | 0.000 | 0.001 |  |
| two classes, label alignment 0.9 | subgroup fits, labeled group 2 | labeled-group estimate (E3) |  | -0.803 | -0.802 | 0.001 | 0.001 |  | -0.466 | -0.466 | 0.000 | 0.001 |  |
| two classes, label alignment 0.9 | activity-interacted pooled fit, slope at average activity | moderated slope at average activity (E5) |  | 0.498 | 0.498 | 0.000 | 0.000 |  | 0.078 | 0.079 | 0.000 | 0.001 |  |
| two classes, label alignment 0.9 | activity-interacted pooled fit, change in slope per SD of activity | moderated slope, activity term (E5) |  | -0.141 | -0.141 | 0.000 | 0.000 |  | -0.055 | -0.055 | 0.000 | 0.000 |  |

Note. Bias = mean estimate minus the exact target of each replication, over 100 replications. MC SE = SD of the error / 10. * = |bias| > 0.05 and |bias| > 2 MC SE. Mixture: class count chosen by BIC (column K), class-weighted mean against the actor average. Labeled group 1 is the group aligned with the first class; each labeled group is scored against its own exact labeled-group target (E3).

Sources: outputs/tables_paper/tab_sim_recovery.csv (first seven rows of each cell; checked against recovery_target.csv) and outputs/sim_full/tables/recovery_target.csv, estimator subgroup (keys E3_label0, E3_label1) and interacted (keys E5_intercept, E5_slope_w).
