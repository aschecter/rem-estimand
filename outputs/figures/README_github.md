# GitHub figures and tables: what each one shows

Made by `code/fig_github.py` (figures, PNG 300 dpi + PDF, in `outputs/figures/`) and `code/tab_github.py` (tables, CSV + Markdown, in `outputs/tables_paper/`). Nothing was fitted; every number is read from an existing table. Paths below are relative to the project root; `T` = `outputs/round_b/full/tables/`. Unit order everywhere: pytorch, home-assistant, rust, scikit-learn, all four projects (the "all" rows of the sources).

## Figures

**fig_gh_forest** (3.5 in). Prior edge slope by unit and estimator, with 95% actor-bootstrap intervals.
- Source: `T/divergence_long.csv`, rows with `stat` = prior_edge and `estimator` = E1 pooled, capped, two-stage E2_n100, random slope, random slope logn; columns `estimate`, `ci_lo`, `ci_hi`, `n_actors`.
- Choices: the pooled row is larger with a thicker bar, and a dotted line carries its estimate down through the other four rows of its unit. Axis runs -0.7 to 4.4; nothing is clipped. Two-stage uses only actors with 100 or more events (88, 42, 57, 12, 199), so "actors" in the row labels is the unit's actor count, not the two-stage count. Annotated: all four projects pooled 0.79 and random slope 2.30.

**fig_gh_tiers** (7.0 in, four panels). Prior edge by activity tier: pooled within tier and random-slope mean within tier; dashed lines are the whole-unit pooled and random-slope values.
- Source: `outputs/round_b/full/within_tier/within_tier.csv`; `stat` = pooled_beta:prior_edge, rs_mean:prior_edge, converged (estimator random_slope); `tier` = 1, 2, 3 and all (whole unit); `n_events` for the event shares in the tick labels (tier events / whole-unit events, same file).
- Choices: open blue marker = random slope fit in that tier did not meet the stopping rule (4 fits: all tier 1, pytorch tier 1, rust tier 1, home-assistant tier 2). The pooled tier fit has no such flag. No intervals exist for the random-slope tier means, so none are drawn. scikit-learn is absent (no tier fits). Annotated: all four projects, tier 3, 0.76 and 1.83.

**fig_gh_nobots** (3.5 in). Prior edge, pooled against random-slope mean, with bot accounts (filled, 95% interval) and without (open, point only), joined by an arrow when the move exceeds 0.3 and a plain line otherwise.
- Source: with bots, `T/sens_pooled.csv` (estimator pooled_E1, stat prior_edge, column `primary`, `nobots`) and `T/sens_random_slopes.csv` (estimator random_slope, quantity mean, stat prior_edge, columns `primary`, `nobots`); intervals from `T/divergence_long.csv` (`ci_lo`, `ci_hi`); the script asserts the primary values equal the `estimate` values there.
- Choices: the volume-adjusted random slope is left out because its without-bots fit did not converge in pytorch, home-assistant and the pooled unit. Annotated: all four projects, 0.79 to 1.16 (pooled) and 2.30 to 2.09 (random slope).

**fig_gh_reproduction** (3.5 in). For each unit and K = 2, 3, 4, the share of 200 bootstrap resamples whose partition has adjusted Rand index 0.80 or more with the full-data partition.
- Source: `T/mixture_boot_reproduction.csv` (`unit`, `K`, `share_ari_ge_080`; `stable` is also in this file) and `T/mixture_reportable.csv` (version primary, `stable_K`); the script asserts the two agree. Filled = passes the stability rule; open = does not.
- Annotated: the lowest and highest passing shares (home-assistant K = 3, 0.075; K = 4, 0.57). The lollipop stems start at zero.

**fig_gh_refit** (7.0 in, five panels plus a key). For the pooled specification without the activity interaction (E1), the shift in each coefficient when a random intercept per target is added, in units of that coefficient's bootstrap half-width; dashed line at 1.0 is the frame's threshold.
- Source: `outputs/refit_full/refit_criterion.csv`, filtered to `spec` = E1; column `shift_over_half_width` (absolute ratio as stored; built from `shift` and `boot_half_width`), `sign_change` for the ring.
- Choices: prior edge (blue plus) and four cycle (orange cross) are highlighted; others are gray. Rings mark coefficients that change sign (E1: four cycle in the pooled unit, popularity in scikit-learn). Annotated: rust four cycle 1.08, scikit-learn four cycle 1.57, and rust target age 2.06 (the largest ratio, not one of the two highlighted coefficients, added because it is the only other value past the threshold). The ratio is absolute, so direction is in the table, not the figure. The E5 fits are in `tab_gh_refit` only.

## Tables

**tab_gh_data** (one row per unit). Sources: `outputs/descriptives/table_3_1.md` (rows active_choosers, modeled_events, events_per_actor_median, top5pct_share, bots_any_n, bot_event_share_any); `T/integrity_counts.csv` (version primary `n_events`; primary minus nobots `n_actors`). Fit counts differ from table 3.1 in home-assistant and the pooled unit because 82 short home-assistant choice sets are dropped by design; the without-bots fits remove 2 more accounts than flagged in rust (the manual-list automation accounts).

**tab_gh_divergence**. Block A: the pooled unit, six estimators by eight statistics (out-in for E5 only), estimate [95% interval] from `T/divergence_long.csv`. Block B: prior edge for each project. The CSV stacks both blocks with a `block` column; block B rows have prior edge only.

**tab_gh_labels**. One block per unit, prior edge: whole unit (`divergence_long.csv`); without bot accounts (`sens_pooled.csv`, `sens_random_slopes.csv`, column `nobots`); activity tiers (pooled from `divergence_long.csv` E3 rows, checked against `within_tier.csv` to 1e-4; within-tier random-slope means from `within_tier.csv` with the converged flag); best cross-tab cells (`outputs/round_b/full/crosstab/crosstab_fits.csv`, stat prior_edge, `estimate`, `boot_lo`, `boot_hi`, as fitted for the best cross-tab per stable K in `T/meta_crosstab_best.csv`). Choices: all fitted cells of those cross-tabs are listed (a cell that serves several K appears once, K shown); the pytorch tier 1 by low-review cell (slope 10.51, naive SE 183) is shown as not estimable; cells of 10 to 19 actors have no interval.

**tab_gh_mixture**. Stable K only (K = 2 to 4; scikit-learn has none). Sources: `T/mixture_classes.csv`, `T/mixture_boot_class_slopes.csv` (`lo_all`, `hi_all`), `T/mixture_boot_reproduction.csv` (`share_ari_ge_080`). Accounts are counts; no logins. The bot-share column uses `any_bot_event_share`; the next column adds the manual-list accounts (`any_bot_ext_event_share`).

**tab_gh_refit**. All rows of `outputs/refit_full/refit_criterion.csv` (E1 and E5), reformatted. The one fit flagged `profile_not_max` is rust E5 (all nine of its coefficients carry the flag, since it is a property of the fit).

## Not in the tables (so not shown)
- Intervals for the without-bots estimates, and for within-tier random-slope means.
- Within-tier and without-bots volume-adjusted random slopes (the latter only partly converge).
- Random-slope means for cross-tab cells.
- Signed shifts are in `tab_gh_refit`; the figure plots the stored absolute ratio.

## Things a reader could misread
- In fig_gh_refit, two coefficients the frame's rule flags (rust target age; scikit-learn four cycle) are visible, and the pooled-unit four cycle sits at 0.49 of a half-width but changes sign (ring).
- fig_gh_tiers: tier 1 intervals (not drawn) are very wide in the source (upper ends near 10 to 11 in three projects).
- Wording: figures and tables use "bot accounts", "latent class" only for the fitted summary; no logins of human accounts are printed.
