# refit_fit.R -- target random-intercept refit (frame §6.1 robustness), one fit per call.
#
#   Rscript refit_fit.R <export_dir> <unit_tag> <spec> <out_dir> [<reference_csv>]
#
#   unit_tag  scikit-learn__scikit-learn | pytorch__pytorch | home-assistant__core | rust-lang__rust | all
#             (or a test unit such as "sim" whose export sits in <export_dir>)
#   spec      E1 | E5
#   env       ORMR_QUICK=1   subsample about 400 strata (rule shared with refit_export.py:
#                            k = ceiling(S / 400), keep strata with (set - 1) %% k == 0)
#             ORMR_FAIL=after_coxme   forced failure after the coxme checkpoint (wiring test)
#             ORMR_PROFILE=0          skip the two fixed-variance profile fits (default: run them)
#
# Steps
#   a. read <export_dir>/<unit_tag>.python.csv (Python numbers) and <unit_tag>.csv.gz; check the md5,
#      the counts, 8 rows and exactly one chosen row per stratum.
#   b. plain stratified Cox model = conditional logit:
#        coxph(Surv(time1, chosen) ~ <cols> + strata(set), ties = "breslow")
#      With one event per stratum, Breslow, Efron and exact give the same partial likelihood.
#      Its coefficients must match the Python pooled fit within 1e-4 (else stop, exit status 2).
#   c. coxme(Surv(time1, chosen) ~ <cols> + (1 | target) + strata(set), ties = "breslow").
#      The fit object is saved to <out>.coxme.rds before anything is read from it (checkpoint; a rerun
#      reuses it). Every quantity is then read through two routes where coxme offers two, and the
#      penalized log-likelihood is recomputed in base R from the extracted (beta, b, sigma^2): a wrong
#      accessor stops the script with a message that names it, instead of writing NA.
#      Diagnostics recomputed in base R: the gradient of the penalized log-likelihood and the Newton
#      step left at the returned point (inner convergence), the Laplace integrated log-likelihood
#      with a diagonal random-effect Hessian (to see which form coxme reports), and fixed-effect SEs
#      from the bordered Hessian. Two refits at fixed variance (0.5x and 2x the estimate) check that
#      the estimate is at a maximum of the integrated likelihood.
#   d. with <reference_csv> (tests/): refit at the reference's fixed variance and compare with the
#      Python reference estimates (printed as REFCHECK lines; recorded, never a stop).
#   e. <out_dir>/fits/<unit_tag>__<spec>[__quick].result.csv is written atomically (tmp + rename) as
#      the last act; its final row is status,status,complete. A complete result is skipped on rerun.
#      A failure writes .failed.txt (not complete). Attempts are counted in .attempts; after 3 the
#      fit is "exhausted" (exit status 4) until the .attempts file is removed.
#
# Packages: base R, survival, coxme (with its dependency bdsmatrix), nlme (recommended package,
# used only for the fixef / ranef / VarCorr generics), tools (md5sum). No jsonlite.

main_t0 <- proc.time()[["elapsed"]]
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4 || length(args) > 5) {
  cat("usage: Rscript refit_fit.R <export_dir> <unit_tag> <spec> <out_dir> [<reference_csv>]\n")
  quit(save = "no", status = 64)
}
EXPORT_DIR <- args[1]; UTAG <- args[2]; SPEC <- args[3]; OUT_DIR <- args[4]
REF_FILE <- if (length(args) == 5) args[5] else ""
if (!(SPEC %in% c("E1", "E5"))) { cat("spec must be E1 or E5\n"); quit(save = "no", status = 64) }
QUICK <- identical(Sys.getenv("ORMR_QUICK"), "1")
FAIL_TEST <- Sys.getenv("ORMR_FAIL")
DO_PROFILE <- !identical(Sys.getenv("ORMR_PROFILE"), "0")
MAX_ATTEMPTS <- 3L
TOL_COEF <- 1e-4          # coxph vs Python, max abs coefficient difference (hard stop)
TOL_LL <- 1e-3            # coxph vs Python log-likelihood (hard stop)
QUICK_STRATA <- 400

dir.create(file.path(OUT_DIR, "fits"), recursive = TRUE, showWarnings = FALSE)
BASE <- file.path(OUT_DIR, "fits", paste0(UTAG, "__", SPEC, if (QUICK) "__quick" else ""))
F_RESULT <- paste0(BASE, ".result.csv")
F_FAILED <- paste0(BASE, ".failed.txt")
F_ATTEMPTS <- paste0(BASE, ".attempts")
F_RDS <- paste0(BASE, ".coxme.rds")

say <- function(...) { cat(sprintf(...), "\n", sep = ""); flush.console() }
atomic_write_lines <- function(lines, fn) {
  tmp <- paste0(fn, ".tmp", Sys.getpid())
  writeLines(lines, tmp)
  if (!file.rename(tmp, fn)) stop("could not rename ", tmp, " to ", fn)
}

# ---------------------------------------------------------------- skip / attempts
if (file.exists(F_RESULT)) {
  r <- tryCatch(read.csv(F_RESULT, colClasses = "character"), error = function(e) NULL)
  if (!is.null(r) && nrow(r) > 0 && identical(r$section[nrow(r)], "status") && identical(r$value[nrow(r)], "complete")) {
    say("complete (skipped): %s", F_RESULT)
    quit(save = "no", status = 0)
  }
  say("WARNING: %s exists but is not a complete result; refitting", F_RESULT)
}
attempts <- if (file.exists(F_ATTEMPTS)) as.integer(readLines(F_ATTEMPTS, warn = FALSE)[1]) else 0L
if (is.na(attempts)) attempts <- 0L
if (attempts >= MAX_ATTEMPTS) {
  say("exhausted: %d attempts already made for %s (remove %s to allow more)", attempts, BASE, F_ATTEMPTS)
  quit(save = "no", status = 4)
}
atomic_write_lines(as.character(attempts + 1L), F_ATTEMPTS)
say("start %s %s quick=%s attempt %d  (%s, pid %d, host %s)", UTAG, SPEC, QUICK, attempts + 1L,
    format(Sys.time(), "%Y-%m-%d %H:%M:%S"), Sys.getpid(), Sys.info()[["nodename"]])

# ---------------------------------------------------------------- result rows
RES <- new.env()
RES$rows <- list()
add <- function(section, name, value) {
  v <- if (is.numeric(value)) sprintf("%.17g", value) else as.character(value)
  if (length(v) != 1) stop("add(): ", section, "/", name, " has length ", length(v))
  RES$rows[[length(RES$rows) + 1]] <- c(section, name, v)
}
add_vec <- function(section, x) { for (k in names(x)) add(section, k, x[[k]]) }
WARN <- character(0)
with_warnings <- function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    msg <- conditionMessage(w)
    WARN <<- c(WARN, msg)
    say("captured warning: %s", msg)
    invokeRestart("muffleWarning")
  })
}
timer <- list()

fail <- function(msg, status = 1L) {
  txt <- c(msg, paste("unit", UTAG, "spec", SPEC, "quick", QUICK, "time", format(Sys.time())))
  atomic_write_lines(txt, F_FAILED)
  say("FAILED: %s", msg)
  quit(save = "no", status = status)
}

# ---------------------------------------------------------------- packages
invisible(gc(reset = TRUE))
pk_ok <- suppressPackageStartupMessages(requireNamespace("survival", quietly = TRUE))
if (!pk_ok) fail("package survival is not available")
suppressPackageStartupMessages(library(survival))
MOCK <- Sys.getenv("ORMR_MOCK_COXME")
if (nzchar(MOCK)) {
  # laptop plumbing test only: a stand-in coxme (not in the cluster bundle); results are marked MOCK
  source(MOCK)
  COXME_VERSION <- "MOCK"; BDS_VERSION <- "MOCK"
} else {
  if (!suppressPackageStartupMessages(requireNamespace("coxme", quietly = TRUE))) fail("package coxme is not available")
  suppressPackageStartupMessages(library(coxme))
  COXME_VERSION <- as.character(packageVersion("coxme"))
  BDS_VERSION <- tryCatch(as.character(packageVersion("bdsmatrix")), error = function(e) "unknown")
}
add("meta", "unit", UTAG); add("meta", "spec", SPEC); add("meta", "quick", QUICK)
add("meta", "attempt", attempts + 1L); add("meta", "host", Sys.info()[["nodename"]])
add("meta", "started", format(Sys.time(), "%Y-%m-%d %H:%M:%S"))
add("version", "R", R.version.string); add("version", "survival", as.character(packageVersion("survival")))
add("version", "coxme", COXME_VERSION); add("version", "bdsmatrix", BDS_VERSION)
add("version", "nlme", tryCatch(as.character(packageVersion("nlme")), error = function(e) "unavailable"))
say("R %s | survival %s | coxme %s | bdsmatrix %s", R.version.string, packageVersion("survival"), COXME_VERSION, BDS_VERSION)

result <- tryCatch({

# ---------------------------------------------------------------- a. read and check
t0 <- proc.time()[["elapsed"]]
f_py <- file.path(EXPORT_DIR, paste0(UTAG, ".python.csv"))
f_gz <- file.path(EXPORT_DIR, paste0(UTAG, ".csv.gz"))
if (!file.exists(f_py) || !file.exists(f_gz)) stop("export missing: ", f_py, " / ", f_gz)
ref <- read.csv(f_py, colClasses = "character")
if (!identical(names(ref), c("section", "name", "value"))) stop("unexpected columns in ", f_py)
getref <- function(sec, nm) {
  v <- ref$value[ref$section == sec & ref$name == nm]
  if (length(v) != 1) stop("python.csv: expected one row for ", sec, "/", nm, ", found ", length(v))
  v
}
md5_ref <- getref("md5", "csv_gz")
md5_now <- unname(tools::md5sum(f_gz))
if (!identical(md5_now, md5_ref)) stop("md5 of ", f_gz, " is ", md5_now, ", python.csv says ", md5_ref)
COLS <- strsplit(getref("columns", SPEC), ";", fixed = TRUE)[[1]]
E5 <- strsplit(getref("columns", "E5"), ";", fixed = TRUE)[[1]]
HDR <- c("set", "chosen", "target", "project", E5)
hdr <- names(read.csv(gzfile(f_gz), nrows = 1))
if (!identical(hdr, HDR)) stop("columns of ", f_gz, " are ", paste(hdr, collapse = ","), "; expected ", paste(HDR, collapse = ","))
d <- read.csv(gzfile(f_gz), colClasses = c(rep("integer", 4), rep("numeric", length(E5))))
say("read %d rows x %d columns from %s (%.1f s)", nrow(d), ncol(d), f_gz, proc.time()[["elapsed"]] - t0)
n_ref <- as.integer(getref("count", "rows")); s_ref <- as.integer(getref("count", "strata")); q_ref <- as.integer(getref("count", "targets"))
if (nrow(d) != n_ref) stop("rows: file has ", nrow(d), ", python.csv says ", n_ref)
if (anyNA(d)) stop("missing values in ", f_gz)
if (!all(d$chosen %in% c(0L, 1L))) stop("chosen is not 0/1")
S_full <- length(unique(d$set)); Q_full <- length(unique(d$target))
if (S_full != s_ref) stop("strata: file has ", S_full, ", python.csv says ", s_ref)
if (Q_full != q_ref) stop("targets: file has ", Q_full, ", python.csv says ", q_ref)
if (!identical(sort(unique(d$set)), seq_len(S_full))) stop("set ids are not 1..S")

if (QUICK) {
  k <- ceiling(S_full / QUICK_STRATA)
  if (k != as.integer(getref("quick", "every_k"))) stop("QUICK k = ", k, " differs from python.csv")
  d <- d[(d$set - 1L) %% k == 0L, ]
  if (length(unique(d$set)) != as.integer(getref("quick", "strata"))) stop("QUICK strata differ from python.csv")
  say("QUICK: every %d-th stratum, %d strata, %d rows", k, length(unique(d$set)), nrow(d))
}
d <- d[order(d$set, -d$chosen), ]
rownames(d) <- NULL
N <- nrow(d); S <- N %/% 8L
rl <- rle(d$set)
if (length(rl$lengths) != S || any(rl$lengths != 8L) || N != 8L * S) stop("not every stratum has exactly 8 rows")
CH <- matrix(d$chosen, nrow = 8)
if (any(CH[1, ] != 1L) || any(colSums(CH) != 1L)) stop("not exactly one chosen row per stratum")
TV <- matrix(d$target, nrow = 8)
if (any(apply(TV, 2, function(v) anyDuplicated(v) > 0))) stop("a target appears twice in one stratum (the diagonal-Hessian algebra below assumes it does not)")
LEV <- sort(unique(d$target)); Q <- length(LEV)
TID <- match(d$target, LEV)
d$time1 <- 1
d$target_f <- factor(d$target, levels = LEV)
Xm <- as.matrix(d[, COLS]); storage.mode(Xm) <- "double"
P <- length(COLS)
add("meta", "export_md5", md5_now); add("meta", "rows", N); add("meta", "strata", S); add("meta", "targets", Q)
add("meta", "projects", paste(sort(unique(d$project)), collapse = ";")); add("meta", "columns", paste(COLS, collapse = ";"))
add("meta", "ties", "breslow")
timer$read <- proc.time()[["elapsed"]] - t0
say("checked: %d rows, %d strata, %d targets, 8 rows and one chosen row per stratum", N, S, Q)

# ---------------------------------------------------------------- b. plain stratified model vs Python
t0 <- proc.time()[["elapsed"]]
rhs <- paste(COLS, collapse = " + ")
f_plain <- as.formula(paste("Surv(time1, chosen) ~", rhs, "+ strata(set)"))
cf <- with_warnings(coxph(f_plain, data = d, ties = "breslow", control = coxph.control(eps = 1e-10, iter.max = 100)))
b_plain <- coef(cf)
if (is.null(names(b_plain)) || !setequal(names(b_plain), COLS) || anyNA(b_plain)) stop("coxph coefficients: names ", paste(names(b_plain), collapse = ","))
b_plain <- b_plain[COLS]
se_plain <- sqrt(diag(vcov(cf)))[COLS]
ll_plain <- cf$loglik[2]
sfx <- if (QUICK) "_quick" else ""
b_py <- vapply(COLS, function(cn) as.numeric(getref(paste0(SPEC, "_beta", sfx), cn)), 0)
se_py <- vapply(COLS, function(cn) as.numeric(getref(paste0(SPEC, "_se", sfx), cn)), 0)
ll_py <- as.numeric(getref(paste0(SPEC, "_loglik", sfx), "loglik"))
dmax <- max(abs(b_plain - b_py)); dll <- ll_plain - ll_py
add_vec("plain_beta", b_plain); add_vec("plain_se", se_plain); add_vec("python_beta", b_py)
add("plain", "loglik", ll_plain); add("plain", "iter", cf$iter); add("python", "loglik", ll_py)
add("check", "max_abs_diff_beta_coxph_python", dmax); add("check", "loglik_diff_coxph_python", dll)
add("check", "max_abs_diff_se_coxph_python", max(abs(se_plain - se_py)))
timer$coxph <- proc.time()[["elapsed"]] - t0
say("coxph: %d iterations, loglik %.6f (Python %.6f), max |beta - Python| = %.2e, %.1f s",
    cf$iter, ll_plain, ll_py, dmax, timer$coxph)
if (!is.finite(dmax) || dmax > TOL_COEF || abs(dll) > TOL_LL) {
  print(rbind(coxph = b_plain, python = b_py))
  fail(sprintf("COXPH CHECK FAILED: max |coxph - Python| = %.3e (limit %.0e), loglik diff %.3e (limit %.0e). The export, the strata or the model form is wrong; nothing was fitted with coxme.",
               dmax, TOL_COEF, dll, TOL_LL), status = 2L)
}
say("COXPH CHECK PASSED (max |diff| %.2e <= %.0e)", dmax, TOL_COEF)

# ---------------------------------------------------------------- c. coxme (checkpointed)
f_me <- as.formula(paste("Surv(time1, chosen) ~", rhs, "+ (1 | target_f) + strata(set)"))
fit_ckpt <- function(rds, label, ...) {
  # fit coxme (or reuse a matching checkpoint); the fit is saved before anything is read from it
  key <- paste(md5_now, SPEC, QUICK, deparse(f_me), COXME_VERSION, label, sep = " | ")
  if (file.exists(rds)) {
    obj <- tryCatch(readRDS(rds), error = function(e) NULL)
    if (!is.null(obj) && identical(obj$key, key)) {
      WARN <<- c(WARN, obj$warnings)
      say("coxme (%s): reusing checkpoint %s (fitted in %.1f s)", label, rds, obj$seconds)
      return(list(fit = obj$fit, seconds = obj$seconds))
    }
    say("coxme (%s): checkpoint %s does not match this export/spec/code; refitting", label, rds)
  }
  t0 <- proc.time()[["elapsed"]]; w0 <- length(WARN)
  fm <- with_warnings(coxme(f_me, data = d, ties = "breslow", ...))
  sec <- proc.time()[["elapsed"]] - t0
  obj <- list(key = key, fit = fm, seconds = sec, warnings = WARN[seq_along(WARN) > w0])
  tmp <- paste0(rds, ".tmp", Sys.getpid()); saveRDS(obj, tmp)
  if (!file.rename(tmp, rds)) stop("could not rename ", tmp)
  say("coxme (%s): fitted in %.1f s; checkpoint %s", label, sec, rds)
  list(fit = fm, seconds = sec)
}

# Extraction. Each quantity through the object's component and, where coxme has one, its accessor
# method; if both work they must agree, if neither works the script stops and names the quantity.
two_ways <- function(what, comp, meth, notes, tol = 1e-8, prefer_method = FALSE) {
  usable <- function(x) !inherits(x, "try-error") && !is.null(x) && length(x) > 0 &&
    is.numeric(unlist(x)) && all(is.finite(as.numeric(unlist(x))))
  descr <- function(x) if (inherits(x, "try-error")) gsub("[\r\n]+", " ", as.character(x)) else paste(class(x), collapse = "/")
  ok_a <- usable(comp); ok_b <- usable(meth)
  if (!ok_a && !ok_b) stop("ACCESSOR: could not read ", what, " from the coxme object by either route (component: ",
                           descr(comp), "; method: ", descr(meth), ")")
  if (ok_a && ok_b) {
    a <- as.numeric(unlist(comp)); b <- as.numeric(unlist(meth))
    if (length(a) != length(b) || max(abs(a - b)) > tol * max(1, max(abs(a)))) {
      msg <- paste0("the two routes to ", what, " disagree: ", paste(format(head(a)), collapse = " "), " vs ", paste(format(head(b)), collapse = " "))
      if (!prefer_method) stop("ACCESSOR: ", msg)
      say("note: %s; using the method", msg)
      notes[[what]] <- paste("DISAGREE, method used:", msg)
      return(list(value = meth, notes = notes))
    }
  }
  notes[[what]] <- paste0(if (ok_a) "component" else "", if (ok_a && ok_b) "+" else "", if (ok_b) "method" else "")
  list(value = if (ok_a) comp else meth, notes = notes)
}

pstats <- function(beta, b, s2) {
  # PL, PPL, Laplace(diag) and the Newton step left, at (beta, b, sigma^2), in base R
  eta <- drop(Xm %*% beta) + b[TID]
  E <- matrix(eta, nrow = 8)
  mx <- E[1, ]; for (r in 2:8) mx <- pmax(mx, E[r, ])
  Pm <- exp(E - rep(mx, each = 8)); cs <- colSums(Pm); Pm <- Pm / rep(cs, each = 8)
  PL <- sum(E[1, ] - (mx + log(cs)))
  p <- as.vector(Pm); y <- d$chosen
  xbar <- apply(Xm, 2, function(x) rep(colSums(matrix(p * x, nrow = 8)), each = 8))
  C <- Xm - xbar
  g_beta <- colSums((y - p) * Xm)
  g_b <- as.numeric(rowsum(y - p, TID)) - b / s2
  D <- as.numeric(rowsum(p * (1 - p), TID)) + 1 / s2
  Hbb <- crossprod(C * p, C)
  B <- rowsum(p * C, TID)                      # Q x P: cross block of the information
  Vb <- solve(Hbb - crossprod(B / D, B))       # fixed-effect variance with a diagonal random-effect block
  dbeta <- drop(Vb %*% (g_beta - crossprod(B, g_b / D)))
  db <- (g_b - drop(B %*% dbeta)) / D
  PPL <- PL - 0.5 * sum(b^2) / s2
  list(PL = PL, PPL = PPL, ilik_diag = PPL - 0.5 * sum(log(D)) - 0.5 * length(b) * log(s2),
       g_beta = g_beta, g_b = g_b, dbeta = dbeta, gain = 0.5 * (sum(dbeta * g_beta) + sum(db * g_b)),
       se = sqrt(diag(Vb)))
}

fixed_names <- function(fm) names(if (is.list(fm$coefficients)) fm$coefficients$fixed else fm$coefficients)

analyse <- function(fm, rds) {
  notes <- list()
  coef_comp <- try({ cc <- fm$coefficients; if (is.list(cc)) cc$fixed else cc }, silent = TRUE)   # very old coxme: list(fixed, random)
  r <- two_ways("fixed_coefficients", coef_comp, try(nlme::fixef(fm), silent = TRUE), notes); notes <- r$notes; beta <- r$value
  if (!is.numeric(beta) || length(beta) != P || is.null(names(beta)) || !setequal(names(beta), COLS) || any(!is.finite(beta)))
    stop("ACCESSOR: fixed coefficients are not ", P, " finite values named ", paste(COLS, collapse = ","), ": ", paste(names(beta), collapse = ","))
  beta <- beta[COLS]
  r <- two_ways("variance", try(unlist(fm$vcoef), silent = TRUE), try(unlist(nlme::VarCorr(fm)), silent = TRUE), notes); notes <- r$notes
  s2 <- r$value
  if (length(s2) != 1 || !is.finite(s2) || s2 <= 0) stop("ACCESSOR: random-intercept variance is not one positive number: ", paste(s2, collapse = " "))
  s2 <- as.numeric(s2)
  r <- two_ways("random_effects", try(fm$frail[[1]], silent = TRUE), try(nlme::ranef(fm)[[1]], silent = TRUE), notes); notes <- r$notes
  bhat <- r$value
  if (is.matrix(bhat)) bhat <- setNames(as.numeric(bhat[, 1]), rownames(bhat))
  if (length(bhat) != Q || any(!is.finite(bhat))) stop("ACCESSOR: ", length(bhat), " random effects, expected ", Q)
  if (!is.null(names(bhat)) && setequal(names(bhat), as.character(LEV))) {
    bhat <- bhat[as.character(LEV)]; notes$random_effects_order <- "by name"
  } else {
    notes$random_effects_order <- paste0("by level order (checked by the penalized log-likelihood); names ",
                                         if (is.null(names(bhat))) "absent" else paste0("not the levels, e.g. ", paste(head(names(bhat), 3), collapse = ",")))
    say("note: random effects %s", notes$random_effects_order)
  }
  bhat <- as.numeric(bhat)
  LL <- fm$loglik
  if (!is.numeric(LL) || length(LL) < 3 || any(!is.finite(LL[1:3]))) stop("ACCESSOR: fm$loglik is not 3 finite numbers: ", paste(LL, collapse = " "))
  # fixed-effect SEs: vcov() method, and the fixed block of fm$variance (a bdsmatrix; random effects first,
  # then fixed; checked on coxme 2.2.22, whose vcov.coxme reads the same block through partial matching fm$var)
  se_meth <- try({ v <- as.matrix(vcov(fm)); fn <- fixed_names(fm)
                   if (is.null(dimnames(v))) dimnames(v) <- list(fn, fn); sqrt(diag(v[COLS, COLS])) }, silent = TRUE)
  se_comp <- try({ nf <- nrow(fm$variance) - P; dv <- diag(fm$variance)[nf + seq_len(P)]
                   sqrt(dv[match(COLS, fixed_names(fm))]) }, silent = TRUE)
  r <- two_ways("fixed_se", se_comp, se_meth, notes, tol = 1e-6, prefer_method = TRUE); notes <- r$notes
  se_me <- setNames(as.numeric(r$value), COLS)
  if (any(!is.finite(se_me)) || any(se_me <= 0)) stop("ACCESSOR: fixed-effect SEs are not positive numbers")
  rc <- pstats(beta, bhat, s2)
  say("recomputed PPL %.6f vs coxme loglik[3] %.6f (diff %.2e); Laplace(diag) %.6f vs loglik[2] %.6f (diff %.2e); null %.4f vs loglik[1] %.4f",
      rc$PPL, LL[3], rc$PPL - LL[3], rc$ilik_diag, LL[2], rc$ilik_diag - LL[2], -S * log(8), LL[1])
  ppl_tol <- 1e-3 + 1e-6 * abs(rc$PPL)    # a wrong accessor or mapping moves PPL by hundreds or more
  notes$ppl_check_tolerance <- sprintf("%.3g", ppl_tol)
  if (!is.finite(rc$PPL) || abs(rc$PPL - LL[3]) > ppl_tol)
    stop(sprintf("ACCESSOR: the penalized log-likelihood recomputed from the extracted beta, random effects and variance (%.6f) differs from coxme's loglik[3] (%.6f) by %.3e (tolerance %.3g). Either an accessor (coefficients, frail order, variance) or the loglik ordering is not what this script assumes. The fit is saved in %s.",
                 rc$PPL, LL[3], rc$PPL - LL[3], ppl_tol, rds))
  if (is.numeric(fm$penalty) && length(fm$penalty) == 1) {
    # coxme 2.2.22 stores the penalty 0.5 b'b / sigma^2; print.coxme's "Fitted" loglik is loglik[3] + penalty
    pen_diff <- fm$penalty - 0.5 * sum(bhat^2) / s2
    notes$penalty_check <- sprintf("%.3g", pen_diff)
    if (abs(pen_diff) > 1e-6 * max(1, abs(fm$penalty))) stop(sprintf("ACCESSOR: fm$penalty (%.6g) is not 0.5 b'b / sigma^2 (%.6g) from the extracted random effects and variance", fm$penalty, 0.5 * sum(bhat^2) / s2))
  } else notes$penalty_check <- "fm$penalty not available"
  say("coxme: sigma^2 %.5f (sd %.4f), integrated %.4f, penalized %.4f, plain %.4f, LR %.3f; iter %s",
      s2, sqrt(s2), LL[2], LL[3], ll_plain, 2 * (LL[2] - ll_plain), paste(fm$iter, collapse = " "))
  say("inner convergence: max|grad beta| %.2e, max|grad b| %.2e, Newton step left on beta %.2e, PPL gain left %.2e",
      max(abs(rc$g_beta)), max(abs(rc$g_b)), max(abs(rc$dbeta)), rc$gain)
  list(beta = beta, s2 = s2, bhat = bhat, LL = LL, se = se_me, rc = rc, notes = notes, fm = fm,
       step = max(abs(rc$dbeta)))
}

show_fit <- function(fm) {
  cat("---- print(coxme fit)\n"); print(fm)
  cat("---- components of the coxme object\n"); str(unclass(fm), max.level = 1, give.attr = FALSE); cat("----\n")
}

F_RDS2 <- sub("\\.coxme\\.rds$", ".coxme_retry.rds", F_RDS)
f1 <- fit_ckpt(F_RDS, "default")
timer$coxme <- f1$seconds
if (identical(FAIL_TEST, "after_coxme")) stop("forced failure after the coxme checkpoint (wiring test, ORMR_FAIL=after_coxme)")
show_fit(f1$fit)
A <- analyse(f1$fit, F_RDS)
A1 <- A
retry <- "not needed"
if (A$step > 1e-3) {
  # The inner Newton iterations (coxme uses a diagonal random-effect Hessian for a large grouping
  # factor) left a step of more than 1e-3 on a fixed coefficient: refit once with more inner
  # iterations and keep the fit with the smaller remaining step.
  cf_names <- names(formals(coxme.control))
  if (all(c("iter.max", "inner.iter") %in% cf_names)) {
    say("inner Newton step %.2e > 1e-3: refitting with coxme.control(iter.max = 100, inner.iter = 50)", A$step)
    f2 <- fit_ckpt(F_RDS2, "retry", control = coxme.control(iter.max = 100, inner.iter = 50))
    timer$coxme_retry <- f2$seconds
    show_fit(f2$fit)
    A2 <- analyse(f2$fit, F_RDS2)
    retry <- if (A2$step < A$step) "used" else "not better"
    if (A2$step < A$step) A <- A2
  } else retry <- paste("not possible: coxme.control has no iter.max / inner.iter (has", paste(cf_names, collapse = ","), ")")
}
add("retry", "status", retry)
if (!identical(retry, "not needed")) {
  add("retry", "first_newton_step_beta_max", A1$step); add("retry", "first_sigma2", A1$s2)
  add_vec("first_me_beta", setNames(A1$beta, COLS))
}
fm <- A$fm; beta <- A$beta; s2 <- A$s2; bhat <- A$bhat; LL <- A$LL; se_me <- A$se; rc <- A$rc
for (k in names(A$notes)) add("accessor", k, A$notes[[k]])
add("me", "loglik_names", paste(names(LL), collapse = ";"))
null_expected <- -S * log(8)
add("recompute", "PL", rc$PL); add("recompute", "PPL", rc$PPL); add("recompute", "ilik_laplace_diag", rc$ilik_diag)
add("recompute", "null_loglik_expected", null_expected)
add("recompute", "ppl_minus_coxme_loglik3", rc$PPL - LL[3])
add("recompute", "null_minus_coxme_loglik1", null_expected - LL[1])
add("recompute", "ilik_diag_minus_coxme_loglik2", rc$ilik_diag - LL[2])
LL_null <- LL[1]; LL_int <- LL[2]; LL_pen <- LL[3]
add_vec("me_beta", setNames(beta, COLS)); add_vec("me_se", se_me); add_vec("me_se_recomputed_diag", setNames(rc$se, COLS))
add("me", "sigma2", s2); add("me", "sd", sqrt(s2))
add("me", "loglik_null", LL_null); add("me", "loglik_integrated", LL_int); add("me", "loglik_penalized", LL_pen)
add("me", "loglik_plain", ll_plain)
LR <- 2 * (LL_int - ll_plain)
add("me", "lr_variance", LR); add("me", "lr_p_boundary", 0.5 * pchisq(max(LR, 0), 1, lower.tail = FALSE))
add("me", "iter_outer_inner", paste(fm$iter, collapse = ";"))   # coxme 2.2.22: c(outer evaluations, inner Newton iterations summed over all of them)
add("me", "control_iter_max", if (is.null(fm$control$iter.max)) NA_real_ else fm$control$iter.max)
add("me", "control_inner_iter", if (is.numeric(fm$control$inner.iter)) fm$control$inner.iter else NA_real_)
add("me", "penalty", if (is.numeric(fm$penalty)) fm$penalty else NA_real_)
add("me", "df", paste(signif(fm$df, 10), collapse = ";"))
add("me", "n", paste(fm$n, collapse = ";")); add("me", "n_targets_fitted", length(bhat))
add("me", "random_effect_mean", mean(bhat)); add("me", "random_effect_sd_empirical", sd(bhat))
add("gradient", "max_abs_g_beta", max(abs(rc$g_beta))); add("gradient", "max_abs_g_b", max(abs(rc$g_b)))
add("gradient", "newton_step_beta_max", max(abs(rc$dbeta))); add("gradient", "ppl_gain_left", rc$gain)

# Profile check: fixed variance at 0.5x and 2x the estimate.
refit_fixed <- function(v) {
  w0 <- length(WARN)
  # same inner-iteration control as the fit that is reported
  f <- if (identical(retry, "used")) {
    with_warnings(coxme(f_me, data = d, ties = "breslow", vfixed = list(target_f = v), control = coxme.control(iter.max = 100, inner.iter = 50)))
  } else with_warnings(coxme(f_me, data = d, ties = "breslow", vfixed = list(target_f = v)))
  vv <- as.numeric(unlist(f$vcoef))
  if (length(vv) != 1 || abs(vv - v) > 1e-8 * max(1, v)) stop("vfixed was not honoured: asked ", v, ", fit has ", paste(vv, collapse = " "))
  b <- f$coefficients; if (is.list(b)) b <- b$fixed
  list(fit = f, ilik = f$loglik[2], ppl = f$loglik[3], beta = b[COLS])
}
prof_err <- ""; prof_notmax <- FALSE
t0 <- proc.time()[["elapsed"]]
if (DO_PROFILE) {
  for (m in c(0.5, 2)) {
    pr <- tryCatch(refit_fixed(m * s2), error = function(e) e)
    if (inherits(pr, "error")) { prof_err <- conditionMessage(pr); say("PROFILE ERROR: %s", prof_err); break }
    add("profile", sprintf("ilik_at_%gx", m), pr$ilik)
    add("profile", sprintf("ilik_at_%gx_minus_hat", m), pr$ilik - LL_int)
    if (!is.finite(pr$ilik)) { prof_err <- "non-finite integrated log-likelihood at a fixed variance"; break }
    if (pr$ilik > LL_int + 1e-3) prof_notmax <- TRUE
    say("profile: sigma^2 x %g -> integrated %.4f (estimate %.4f)", m, pr$ilik, LL_int)
  }
}
timer$profile <- proc.time()[["elapsed"]] - t0

# ---------------------------------------------------------------- d. reference check (tests only)
if (nzchar(REF_FILE)) {
  rf <- read.csv(REF_FILE, colClasses = "character")
  gr <- function(sec, nm) { v <- rf$value[rf$section == sec & rf$name == nm]; if (length(v) != 1) stop("reference: ", sec, "/", nm); as.numeric(v) }
  v_fix <- gr("fixed", "sigma2")
  pr <- tryCatch(refit_fixed(v_fix), error = function(e) e)
  if (!inherits(pr, "error") && (length(pr$beta) != P || anyNA(pr$beta) || !is.finite(pr$ppl) || !is.finite(pr$ilik)))
    pr <- simpleError(paste("fixed-variance fit returned unusable values: beta", paste(format(pr$beta), collapse = " "), "ppl", pr$ppl, "ilik", pr$ilik))
  if (inherits(pr, "error")) {
    add("refcheck", "error", conditionMessage(pr)); say("REFCHECK ERROR: %s", conditionMessage(pr))
  } else {
    bref <- vapply(COLS, function(cn) gr("fixed_beta", cn), 0)
    db <- max(abs(pr$beta - bref))
    dppl <- pr$ppl - gr("fixed", "ppl")
    di_d <- pr$ilik - gr("fixed", "ilik_laplace_diag"); di_e <- pr$ilik - gr("fixed", "ilik_laplace_exact")
    add("refcheck", "fixed_sigma2", v_fix); add("refcheck", "fixed_max_abs_diff_beta", db)
    add("refcheck", "fixed_ppl_diff", dppl); add("refcheck", "fixed_ilik_minus_python_diag", di_d)
    add("refcheck", "fixed_ilik_minus_python_exact", di_e)
    say("REFCHECK fixed variance %.4g: max |beta - Python| %.2e, PPL diff %.2e, integrated minus Python Laplace(diag) %.3e, minus Laplace(exact) %.3e -> %s",
        v_fix, db, dppl, di_d, di_e, if (db < 1e-3 && abs(dppl) < 1e-2) "PASS" else "DIFF")
    add("refcheck", "fixed_verdict", if (db < 1e-3 && abs(dppl) < 1e-2) "PASS" else "DIFF")
    for (form in c("diag", "exact")) {
      s2r <- gr(paste0("profiled_", form), "sigma2")
      bpr <- vapply(COLS, function(cn) gr(paste0("profiled_", form, "_beta"), cn), 0)
      add("refcheck", paste0("profiled_", form, "_sigma2"), s2r)
      add("refcheck", paste0("profiled_", form, "_max_abs_diff_beta"), max(abs(beta - bpr)))
      say("REFCHECK profiled (%s Laplace): Python sigma^2 %.4f vs coxme %.4f (ratio %.3f); max |beta diff| %.2e",
          form, s2r, s2, s2 / s2r, max(abs(beta - bpr)))
    }
    tru <- rf[rf$section == "truth", ]
    if (nrow(tru) > 0) {
      for (i in seq_len(nrow(tru))) add("refcheck", paste0("truth_", tru$name[i]), tru$value[i])
      say("REFCHECK truth (simulated data): sigma^2 %s; beta %s", tru$value[tru$name == "sigma2"],
          paste(tru$name[tru$name != "sigma2"], tru$value[tru$name != "sigma2"], sep = "=", collapse = " "))
    }
  }
}

# ---------------------------------------------------------------- e. write
add("flag", "inner_not_converged", max(abs(rc$dbeta)) > 1e-3)
add("flag", "profile_not_max", prof_notmax)
add("flag", "profile_error", nzchar(prof_err))
if (nzchar(prof_err)) add("profile", "error", prof_err)
add("flag", "laplace_not_diag", abs(rc$ilik_diag - LL_int) > 1e-2)
add("flag", "warnings", length(WARN))
add("flag", "mock", nzchar(MOCK))
for (i in seq_along(WARN)) add("warning", sprintf("w%02d", i), gsub("[\r\n]+", " ", WARN[i]))
add("time", "read", timer$read); add("time", "coxph", timer$coxph); add("time", "coxme", timer$coxme)
add("time", "coxme_retry", if (is.null(timer$coxme_retry)) 0 else timer$coxme_retry)
add("time", "profile", timer$profile); add("time", "total_this_run", proc.time()[["elapsed"]] - main_t0)
g <- gc()
j <- which(colnames(g) == "max used")
add("memory", "gc_max_used_mb", if (length(j) == 1 && colnames(g)[j + 1] == "(Mb)") sum(g[, j + 1]) else NA_real_)
hwm <- tryCatch({ l <- grep("^VmHWM", readLines("/proc/self/status"), value = TRUE); as.numeric(gsub("[^0-9]", "", l)) / 1024 },
                error = function(e) NA_real_, warning = function(w) NA_real_)
add("memory", "vmhwm_mb", if (length(hwm) == 1) hwm else NA_real_)
add("status", "status", "complete")
TRUE
}, error = function(e) {
  cl <- conditionCall(e)
  where <- if (!is.null(cl) && !grepl("^doTryCatch", deparse(cl)[1])) paste0("  [in ", paste(deparse(cl), collapse = " "), "]") else ""
  fail(paste0("ERROR: ", conditionMessage(e), where))
})

M <- do.call(rbind, RES$rows)
out <- data.frame(section = M[, 1], name = M[, 2], value = M[, 3], stringsAsFactors = FALSE)
tmp <- paste0(F_RESULT, ".tmp", Sys.getpid())
write.csv(out, tmp, row.names = FALSE)
if (!file.rename(tmp, F_RESULT)) fail("could not rename the result file into place")
if (file.exists(F_FAILED)) invisible(file.remove(F_FAILED))
say("complete %s  (%.1f s this run)", F_RESULT, proc.time()[["elapsed"]] - main_t0)
quit(save = "no", status = 0)
