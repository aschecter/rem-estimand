# prior_edge_form_check.R -- does the pooled-versus-actor gap on prior edge depend on entering prior
# edge as a single log count? Adds an any-prior-contact indicator and a separate treatment of own
# targets (Online Supplement Table S12).
#
# Input: the long-format pooled-unit file that workflow_sketch.R takes: one row per alternative,
# statistics already standardized within project, plus the actor-level column n_burnin.
# Usage: Rscript prior_edge_form_check.R <workflow_sketch.R> <all.csv> <out_dir> <stage>
#   stage = "pooled"  descriptives and pooled conditional logits (minutes)
#   stage = "rs"      random-slope fits, plain and volume-adjusted (about 5-8 minutes each)
args <- commandArgs(trailingOnly = TRUE)
source(args[1])
dt <- fread(args[2]); out <- args[3]; stage <- args[4]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

# Prior edge is standardized log(1 + count) within project, so each project has one value that
# means "no prior contact". An actor belongs to one project; its smallest value is that zero.
dt[, pe0 := min(prior_edge), by = actor]
zeros <- sort(unique(round(dt$pe0, 6)))
stopifnot(length(zeros) == 4)                       # four projects
dt[, project := match(round(pe0, 6), zeros)]
dt[, any_prior := as.integer(prior_edge > pe0 + 1e-9)]
dt[, pe_sq := prior_edge^2]
dt[, pe_own := prior_edge * own_target]
# activity tiers: terciles of burn-in actions within project, as in the article
act <- unique(dt[, .(actor, project, n_burnin)])
act[, tier := cut(rank(n_burnin, ties.method = "first"), 3, labels = FALSE), by = project]
dt[act, tier := i.tier, on = "actor"]
base <- c("prior_edge", "popularity", "popularity_sq", "four_cycle", "target_age", "response",
          "is_pr", "own_target")

if (stage == "pooled") {
  # ---- how often is prior edge nonzero on sampled controls?  ----
  per_set <- dt[, .(tier = tier[1], chosen_any = any_prior[chosen == 1],
                    n_ctrl_any = sum(any_prior[chosen == 0]),
                    chosen_own = own_target[chosen == 1]), by = set]
  desc <- per_set[, .(events = .N,
                      chosen_has_prior = mean(chosen_any),
                      control_rows_with_prior = sum(n_ctrl_any) / (7 * .N),
                      sets_any_control_prior = mean(n_ctrl_any > 0),
                      sets_only_chosen_prior = mean(chosen_any == 1 & n_ctrl_any == 0),
                      chosen_is_own_target = mean(chosen_own)), by = tier][order(tier)]
  desc <- rbind(desc, per_set[, .(tier = 0L, events = .N, chosen_has_prior = mean(chosen_any),
                      control_rows_with_prior = sum(n_ctrl_any) / (7 * .N),
                      sets_any_control_prior = mean(n_ctrl_any > 0),
                      sets_only_chosen_prior = mean(chosen_any == 1 & n_ctrl_any == 0),
                      chosen_is_own_target = mean(chosen_own))])
  desc <- merge(desc, act[, .(actors = .N), by = tier], by = "tier", all.x = TRUE)
  fwrite(desc, file.path(out, "prior_edge_on_controls.csv")); print(desc)

  # ---- pooled fits ----
  specs <- list(S0_baseline = base, S1_indicator = c(base, "any_prior"),
                S2_quadratic = c(base, "pe_sq"), S3_indicator_quadratic = c(base, "any_prior", "pe_sq"),
                S4_own_interaction = c(base, "pe_own"), S5_indicator_only = c(setdiff(base, "prior_edge"), "any_prior"))
  res <- list()
  for (nm in names(specs)) for (tr in 0:3) {
    d <- if (tr == 0) dt else dt[tier == tr]
    f <- fit_pooled(d, specs[[nm]])
    res[[length(res) + 1]] <- data.table(spec = nm, tier = tr, term = names(coef(f)), coef = coef(f),
                                         loglik = f$loglik[2], events = d[chosen == 1, .N])
  }
  res <- rbindlist(res); fwrite(res, file.path(out, "pooled_fits.csv"))
  print(dcast(res[term %in% c("prior_edge", "any_prior", "pe_sq", "pe_own", "own_target")],
              spec + tier + loglik ~ term, value.var = "coef"), digits = 3)
}

if (stage == "rs") {
  six <- base[1:6]
  specs <- list(
    R1_indicator_common = list(rand = six, common = c("is_pr", "own_target", "any_prior")),
    R3_own_random = list(rand = c(six, "own_target"), common = c("is_pr", "pe_own")),
    R2_indicator_random = list(rand = c(six, "any_prior"), common = c("is_pr", "own_target")),
    R4_indicator_only = list(rand = c("any_prior", six[-1]), common = c("is_pr", "own_target")))
  for (nm in names(specs)) for (vol in c(FALSE, TRUE)) {
    t0 <- proc.time()[3]
    f <- tryCatch(fit_random_slope(dt, specs[[nm]]$rand, specs[[nm]]$common, volume = vol),
                  error = function(e) { cat(nm, vol, "ERROR", conditionMessage(e), "\n"); NULL })
    if (is.null(f)) next
    r <- rbind(data.table(term = names(f$mean), kind = "mean", value = f$mean),
               data.table(term = names(f$sd), kind = "sd", value = f$sd),
               if (vol) data.table(term = names(f$gamma), kind = "gamma", value = f$gamma),
               data.table(term = names(f$common), kind = "common", value = f$common))
    r[, `:=`(spec = nm, volume = vol, converged = f$converged, loglik = f$loglik,
             actors = f$actors, secs = round(proc.time()[3] - t0))]
    fwrite(r, file.path(out, "random_slope_fits.csv"), append = file.exists(file.path(out, "random_slope_fits.csv")))
    cat(sprintf("%s volume=%s conv=%s secs=%.0f\n", nm, vol, f$converged, proc.time()[3] - t0))
    print(r[term %in% c("prior_edge", "any_prior", "own_target", "pe_own"), .(term, kind, value = round(value, 3))])
  }
}
