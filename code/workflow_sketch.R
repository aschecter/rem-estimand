# workflow_sketch.R -- R code for the four-step workflow (Section 6; Online Supplement S10).
#
# Status. Steps 2, 3a and 3b (pooled conditional logits) reproduce the article's Python values on
# scikit-learn and on the pooled unit. Step 3c (random slopes) was run on
# scikit-learn, pytorch and the pooled unit; it uses a Laplace approximation
# where the article uses Monte Carlo EM, so its estimates are close to the article's but not
# identical. On the pooled unit (797 actors, 136,260 events) each random-slope fit takes 8 to 14
# minutes on a laptop. Step 4 provides an actor bootstrap; mixtures are not implemented.
#
# Input: one row per alternative per choice event (long format), with
#   set     choice-event id (stratum)
#   chosen  1 for the chosen alternative, 0 otherwise (exactly one 1 per set)
#   actor   id of the actor who made the choice (constant within set)
#   ...     one column per statistic, already scaled
# Optional actor-level columns (constant within actor): an activity measure for Step 3a, and any
# labels (e.g., a bot flag) for group weight shares.
#
# Packages: survival, data.table; RTMB (with Matrix) for the random-slope fits only.
#
#   Rscript workflow_sketch.R <long_csv> <out_csv> [<activity_column>]
#
# Step 1 (name the estimand) is not code. Write the claim down, find its row in Table 6, and put
# the estimand's name beside each coefficient table.

suppressPackageStartupMessages({
  library(survival)
  library(data.table)
})

# ---- pooled conditional logit -------------------------------------------------------------
# A conditional logit is a stratified Cox model with one event per stratum. With one event per
# stratum the Breslow, Efron and exact partial likelihoods are the same.
fit_pooled <- function(dt, stats, weights = NULL) {
  f <- as.formula(paste("Surv(rep(1, nrow(dt)), chosen) ~", paste(stats, collapse = " + "),
                        "+ strata(set)"))
  if (is.null(weights)) coxph(f, data = dt, ties = "breslow")
  else coxph(f, data = dt, ties = "breslow", weights = weights)
}

# ---- Step 2: who carries the pooled estimate ----------------------------------------------
# First-order actor weights (equation 5). For each event m, Sigma_m is the covariance of the
# statistics within the choice set under the fitted probabilities. Actor i's weight on
# coefficient k is the k-th diagonal entry of  I^{-1} * (sum of Sigma_m over i's events),
# with I the sum of Sigma_m over all events. Weights sum to 1 over actors for each coefficient.
# One pass over the data; no refit. Read the result as who carries the estimate. It does not
# predict the value of the pooled coefficient, and it tends to overstate concentration.
actor_weights <- function(dt, stats, beta) {
  X <- as.matrix(dt[, ..stats])
  eta <- as.vector(X %*% beta)
  e <- exp(eta - ave(eta, dt$set, FUN = max))
  p <- e / ave(e, dt$set, FUN = sum)                        # fitted choice probabilities
  xbar <- rowsum(X * p, dt$set, reorder = FALSE)            # fitted mean of the statistics, by set
  Z <- (X - xbar[match(dt$set, unique(dt$set)), , drop = FALSE]) * sqrt(p)
  info <- crossprod(Z)                                      # I = sum over events of Sigma_m
  Iinv <- solve(info)
  rows <- split(seq_len(nrow(dt)), dt$actor)
  W <- t(vapply(rows, function(ix) diag(Iinv %*% crossprod(Z[ix, , drop = FALSE])),
                numeric(length(stats))))
  dimnames(W) <- list(names(rows), stats)
  W
}

# Summaries to report for one coefficient: the weight share of the 5% of actors with the
# largest weights, the smallest number of actors whose weights sum to one half, and (optionally)
# the weight share of a labeled group.
concentration <- function(w, group = NULL) {
  s <- sort(w, decreasing = TRUE)
  D <- length(s)
  out <- c(top5pct_share = sum(s[seq_len(max(1, round(0.05 * D)))]),
           actors_for_half = sum(cumsum(s) < 0.5) + 1)
  if (!is.null(group)) out <- c(out, group_share = sum(w[group]))
  out
}

# ---- Step 3a: activity-interacted pooled fit ----------------------------------------------
# Interact each focal statistic with a standardized actor-level activity measure w. The main
# effects are then the slopes at average activity; interactions away from zero say that the
# pooled coefficient follows the more (or less) active actors. Seconds to run.
fit_interacted <- function(dt, stats, focal, activity) {
  a <- dt[, .(v = log(get(activity)[1])), by = actor]
  a[, w := (v - mean(v)) / sqrt(mean((v - mean(v))^2))]     # standardized over actors
  d2 <- copy(dt)
  d2[, w := a$w[match(actor, a$actor)]]
  inter <- paste0(focal, "_x_w")
  for (j in seq_along(focal)) set(d2, j = inter[j], value = d2[[focal[j]]] * d2$w)
  list(fit = fit_pooled(d2, c(stats, inter)), terms = inter)
}

# ---- Step 3b: capped-weight pooled fit ----------------------------------------------------
# Each event gets weight min(1, c / n_i), with n_i the actor's number of events and c the 85th
# percentile of n_i over actors. A shift from the pooled estimate suggests that volume matters.
# It is a check, not an estimate of the actor average: it does not undo saturation.
fit_capped <- function(dt, stats, q = 0.85) {
  n <- dt[chosen == 1, .N, by = actor]
  cap <- as.numeric(quantile(n$N, q, type = 7))
  wt <- pmin(1, cap / n$N[match(dt$actor, n$actor)])
  list(fit = fit_pooled(dt, stats, weights = wt), cap = cap)
}

# ---- Step 3c: random slopes -----------------------------------------------------------------
# Mixed (random-coefficient) conditional logit, fitted by the Laplace approximation with RTMB:
#   plain            theta_i ~ N(mu, diag(sd^2))
#   volume-adjusted  theta_i ~ N(mu + gamma * z_i, diag(sd^2)),  z_i = standardized log n_i
# `rand` are the statistics with actor-specific slopes; `common` are statistics with one slope
# shared by all actors. Because z is centered over actors, mu is the estimate of the actor
# average in both fits. Report mu from both fits side by side, gamma, whether each fit converged,
# and a refit that keeps only actors above a higher minimum number of events (min_events). If the
# volume-adjusted mean moves much more than the plain mean, it rests on extrapolation to the
# least active actors.
# The article's own random-slope fits use Monte Carlo EM in Python, so estimates from this
# function will differ somewhat from the article's.
fit_random_slope <- function(dt, rand, common = character(0), volume = FALSE, min_events = 1) {
  if (!requireNamespace("RTMB", quietly = TRUE)) stop("fit_random_slope needs the RTMB package")
  n <- dt[chosen == 1, .N, by = actor]
  keep <- n$actor[n$N >= min_events]
  d <- dt[actor %in% keep]
  setorder(d, set)
  ai <- match(d$actor, keep)
  si <- match(d$set, unique(d$set))
  Xr <- as.matrix(d[, ..rand]); Xc <- as.matrix(d[, ..common])
  A <- Matrix::sparseMatrix(i = si, j = seq_len(nrow(d)), x = 1)      # sums rows within a set
  sel <- which(d$chosen == 1)
  lz <- log(n$N[match(keep, n$actor)]); z <- (lz - mean(lz)) / sqrt(mean((lz - mean(lz))^2))
  D <- length(keep); pr <- length(rand)
  start <- coef(fit_pooled(d, c(rand, common)))
  par <- list(mu = unname(start[rand]), logsd = rep(log(0.5), pr), bfix = unname(start[common]),
              gamma = rep(0, pr), u = matrix(0, D, pr))
  nll <- function(p) {
    sd <- exp(p$logsd)
    eta <- 0
    for (k in seq_len(pr)) {
      theta_k <- p$mu[k] + z * p$gamma[k] + p$u[, k] * sd[k]            # actor slopes on statistic k
      eta <- eta + Xr[, k] * theta_k[ai]
    }
    for (k in seq_along(common)) eta <- eta + Xc[, k] * p$bfix[k]
    den <- A %*% exp(eta)
    -(sum(eta[sel]) - sum(log(den))) - sum(RTMB::dnorm(p$u, 0, 1, log = TRUE))
  }
  map <- if (volume) list() else list(gamma = factor(rep(NA, pr)))
  if (!length(common)) map$bfix <- factor(character(0))
  obj <- RTMB::MakeADFun(nll, par, random = "u", map = map, silent = TRUE)
  opt <- nlminb(obj$par, obj$fn, obj$gr, control = list(iter.max = 500, eval.max = 1000))
  est <- obj$env$parList(opt$par)
  list(mean = setNames(est$mu, rand), sd = setNames(exp(est$logsd), rand),
       gamma = if (volume) setNames(est$gamma, rand) else NULL,
       common = setNames(est$bfix, common), converged = opt$convergence == 0,
       loglik = -opt$objective, actors = D, events = length(sel))
}

# ---- Step 4: labels and mixtures as summaries (outline) -----------------------------------
# Labels: run fit_pooled() and the random-slope fits within each labeled group and compare. A
# gap that remains means the labeled-group estimate is itself an information-weighted average.
# Mixtures: for each K, refit on actor-bootstrap resamples and report the share of resamples
# whose partition reproduces the full-data partition (adjusted Rand index >= 0.80 on the
# resampled actors). Agreement across random starts is not a substitute, and BIC should not be
# used to argue that classes exist.
actor_bootstrap <- function(dt, B, fun, seed = 1) {         # resample actors, keep their events
  set.seed(seed)
  actors <- unique(dt$actor)
  lapply(seq_len(B), function(b) {
    draw <- sample(actors, length(actors), replace = TRUE)
    parts <- lapply(seq_along(draw), function(j) {
      x <- dt[actor == draw[j]]
      x[, `:=`(actor = paste0(actor, "#", j), set = paste0(set, "#", j))]
      x
    })
    fun(rbindlist(parts))
  })
}

# ---- demo / check -------------------------------------------------------------------------
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) < 2) stop("usage: Rscript workflow_sketch.R <long_csv> <out_csv> [<activity_column>]")
  dt <- fread(args[1])
  meta <- c("set", "chosen", "actor", "project", "n_burnin", "any_bot")
  stats <- setdiff(names(dt), meta)
  stopifnot(all(dt[, sum(chosen), by = set]$V1 == 1))

  pooled <- fit_pooled(dt, stats)
  W <- actor_weights(dt, stats, coef(pooled))
  grp <- NULL
  if ("any_bot" %in% names(dt)) {
    g <- dt[, .(g = any_bot[1] == 1), by = actor]
    grp <- g$g[match(rownames(W), as.character(g$actor))]
  }
  conc <- concentration(W[, "prior_edge"], grp)
  capped <- fit_capped(dt, stats)

  res <- data.table(quantity = c(paste0("pooled:", stats), paste0("capped:", stats),
                                 paste0("weights_prior_edge:", names(conc)), "capped:cap",
                                 "weights:sum_prior_edge"),
                    value = c(coef(pooled), coef(capped$fit), conc, capped$cap, sum(W[, "prior_edge"])))
  if (length(args) >= 3) {
    focal <- setdiff(stats, c("is_pr", "own_target"))
    it <- fit_interacted(dt, stats, focal, args[3])
    res <- rbind(res, data.table(quantity = paste0("interacted:", names(coef(it$fit))),
                                 value = coef(it$fit)))
  }
  fwrite(res, args[2])
  print(res[grepl("prior_edge|weights|cap", quantity)])
}
