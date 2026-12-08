# Within-tier check (activity_tier)

Gap = random-slope mean minus pooled E1 slope. Random slope = plain (logn=False), is_pr and own_target fixed.


## all

| tier | actors | events | pooled prior_edge | RS mean | RS SD | gap | converged |
|---|---|---|---|---|---|---|---|
| whole | 797 | 136260 | 0.788 | 2.301 | 0.982 | 1.513 | True |
| 1 | 223 | 2597 | 2.793 | 2.999 | 0.772 | 0.206 | False |
| 2 | 267 | 9211 | 2.047 | 2.380 | 0.785 | 0.334 | True |
| 3 | 307 | 124452 | 0.757 | 1.832 | 0.886 | 1.075 | True |

Whole-unit gap 1.513; within-tier gap event-weighted 1.008 (67%), actor-weighted 0.584 (39%).


Other statistics (pooled / RS mean / RS SD / gap), flagged where |gap| > 0.2 or sign differs:

- popularity, tier whole: pooled -0.055, RS mean -0.369, RS SD 0.670, gap -0.314
- popularity, tier 3: pooled -0.003, RS mean -0.413, RS SD 0.657, gap -0.410
- four_cycle, tier whole: pooled 0.010, RS mean 0.589, RS SD 0.623, gap 0.579
- four_cycle, tier 2: pooled 1.032, RS mean 1.312, RS SD 0.846, gap 0.280
- four_cycle, tier 3: pooled -0.066, RS mean 0.408, RS SD 0.540, gap 0.474
- target_age, tier 1: pooled -1.741, RS mean -1.996, RS SD 0.966, gap -0.255
- target_age, tier 2: pooled -1.993, RS mean -2.408, RS SD 1.089, gap -0.415
- response, tier whole: pooled 0.037, RS mean 0.466, RS SD 0.391, gap 0.429
- response, tier 1: pooled 0.023, RS mean 0.841, RS SD 0.893, gap 0.818
- response, tier 2: pooled 0.449, RS mean 1.020, RS SD 0.709, gap 0.571
- response, tier 3: pooled 0.032, RS mean 0.388, RS SD 0.345, gap 0.357

Fixed (is_pr, own_target): pooled / RS fixed
- tier whole: is_pr -0.107/-0.170, own_target 1.278/0.126
- tier 1: is_pr -2.475/-2.806, own_target 2.042/2.783
- tier 2: is_pr -1.545/-1.880, own_target 1.740/2.522
- tier 3: is_pr 0.021/-0.042, own_target 1.112/0.057

## home-assistant/core

| tier | actors | events | pooled prior_edge | RS mean | RS SD | gap | converged |
|---|---|---|---|---|---|---|---|
| whole | 312 | 33137 | 0.907 | 2.809 | 1.176 | 1.902 | True |
| 1 | 81 | 519 | 2.782 | 4.066 | 1.624 | 1.284 | True |
| 2 | 108 | 1746 | 2.064 | 3.646 | 1.130 | 1.582 | False |
| 3 | 123 | 30872 | 0.876 | 2.456 | 1.246 | 1.580 | True |

Whole-unit gap 1.902; within-tier gap event-weighted 1.575 (83%), actor-weighted 1.504 (79%).


Other statistics (pooled / RS mean / RS SD / gap), flagged where |gap| > 0.2 or sign differs:

- popularity, tier 1: pooled -0.022, RS mean 0.381, RS SD 0.528, gap 0.403
- four_cycle, tier whole: pooled 0.081, RS mean 0.465, RS SD 0.365, gap 0.384
- four_cycle, tier 2: pooled 0.482, RS mean 0.863, RS SD 0.752, gap 0.381
- four_cycle, tier 3: pooled 0.061, RS mean 0.407, RS SD 0.338, gap 0.346
- target_age, tier 1: pooled -1.561, RS mean -1.870, RS SD 1.161, gap -0.309
- target_age, tier 2: pooled -1.569, RS mean -1.916, RS SD 0.702, gap -0.347
- target_age, tier 3: pooled -1.730, RS mean -1.971, RS SD 0.892, gap -0.242
- response, tier whole: pooled -0.026, RS mean 1.040, RS SD 0.580, gap 1.065
- response, tier 1: pooled 0.049, RS mean 1.008, RS SD 1.231, gap 0.959
- response, tier 2: pooled 1.240, RS mean 1.747, RS SD 1.187, gap 0.506
- response, tier 3: pooled -0.029, RS mean 0.904, RS SD 0.486, gap 0.933

Fixed (is_pr, own_target): pooled / RS fixed
- tier whole: is_pr -0.894/-0.979, own_target 0.817/-0.549
- tier 1: is_pr -2.438/-2.768, own_target 3.000/5.429
- tier 2: is_pr -1.714/-2.018, own_target 0.600/0.371
- tier 3: is_pr -0.840/-0.922, own_target 0.611/-0.588

## pytorch/pytorch

| tier | actors | events | pooled prior_edge | RS mean | RS SD | gap | converged |
|---|---|---|---|---|---|---|---|
| whole | 241 | 52838 | 0.744 | 1.874 | 0.656 | 1.130 | True |
| 1 | 69 | 1059 | 3.063 | 3.384 | 0.344 | 0.321 | False |
| 2 | 81 | 4864 | 1.918 | 2.016 | 0.273 | 0.098 | True |
| 3 | 91 | 46915 | 0.712 | 1.628 | 0.625 | 0.916 | True |

Whole-unit gap 1.130; within-tier gap event-weighted 0.829 (73%), actor-weighted 0.471 (42%).


Other statistics (pooled / RS mean / RS SD / gap), flagged where |gap| > 0.2 or sign differs:

- popularity, tier 2: pooled -1.512, RS mean -1.173, RS SD 0.650, gap 0.338
- popularity_sq, tier whole: pooled 0.376, RS mean 0.090, RS SD 0.361, gap -0.286
- popularity_sq, tier 3: pooled 0.367, RS mean 0.096, RS SD 0.373, gap -0.271
- four_cycle, tier whole: pooled 0.564, RS mean 1.087, RS SD 0.801, gap 0.523
- four_cycle, tier 1: pooled 2.047, RS mean 2.443, RS SD 0.941, gap 0.396
- four_cycle, tier 2: pooled 1.944, RS mean 2.207, RS SD 0.568, gap 0.263
- four_cycle, tier 3: pooled 0.386, RS mean 0.795, RS SD 0.743, gap 0.409
- target_age, tier 1: pooled -2.220, RS mean -2.638, RS SD 1.024, gap -0.418
- target_age, tier 2: pooled -2.483, RS mean -2.930, RS SD 0.923, gap -0.448
- response, tier whole: pooled 0.141, RS mean 0.385, RS SD 0.280, gap 0.244
- response, tier 1: pooled -0.363, RS mean 0.780, RS SD 1.368, gap 1.143
- response, tier 2: pooled 0.283, RS mean 0.544, RS SD 0.528, gap 0.262

Fixed (is_pr, own_target): pooled / RS fixed
- tier whole: is_pr 0.178/-0.140, own_target 1.536/0.529
- tier 1: is_pr -3.103/-3.831, own_target 2.045/3.476
- tier 2: is_pr -2.467/-2.789, own_target 1.493/2.194
- tier 3: is_pr 0.429/0.109, own_target 1.496/0.471

## rust-lang/rust

| tier | actors | events | pooled prior_edge | RS mean | RS SD | gap | converged |
|---|---|---|---|---|---|---|---|
| whole | 212 | 45641 | 0.696 | 1.917 | 0.694 | 1.221 | True |
| 1 | 66 | 936 | 2.278 | 2.147 | 0.622 | -0.131 | False |
| 2 | 67 | 2367 | 2.053 | 1.775 | 0.478 | -0.277 | True |
| 3 | 79 | 42338 | 0.672 | 1.458 | 0.515 | 0.786 | True |

Whole-unit gap 1.221; within-tier gap event-weighted 0.712 (58%), actor-weighted 0.164 (13%).


Other statistics (pooled / RS mean / RS SD / gap), flagged where |gap| > 0.2 or sign differs:

- popularity, tier whole: pooled -0.293, RS mean -0.072, RS SD 0.570, gap 0.221
- popularity, tier 2: pooled -0.285, RS mean -0.083, RS SD 0.247, gap 0.202
- popularity_sq, tier 1: pooled 0.039, RS mean -0.130, RS SD 0.420, gap -0.169
- four_cycle, tier whole: pooled -0.000, RS mean 0.016, RS SD 0.535, gap 0.016
- target_age, tier whole: pooled -2.395, RS mean -2.012, RS SD 1.010, gap 0.382
- target_age, tier 2: pooled -1.827, RS mean -2.266, RS SD 1.261, gap -0.439
- target_age, tier 3: pooled -2.453, RS mean -2.221, RS SD 0.913, gap 0.233
- response, tier whole: pooled 0.059, RS mean 0.270, RS SD 0.257, gap 0.210
- response, tier 2: pooled 0.533, RS mean 0.975, RS SD 0.292, gap 0.442

Fixed (is_pr, own_target): pooled / RS fixed
- tier whole: is_pr 0.533/0.777, own_target 1.610/0.425
- tier 1: is_pr -2.450/-2.764, own_target 1.898/2.319
- tier 2: is_pr -0.737/-0.962, own_target 3.317/3.658
- tier 3: is_pr 0.729/0.944, own_target 1.423/0.301

Not run: logn (volume-adjusted) fits; scikit-learn.
