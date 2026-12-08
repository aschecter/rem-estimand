# refit_pkgcheck.R -- used by setup_check.sh: versions and locations of the packages refit_fit.R needs.
# Prints PACKAGES PASS / PACKAGES FAIL and exits 0 / 1.
cat(R.version.string, "\n")
cat("library paths:\n", paste0("  ", .libPaths(), "\n"), sep = "")
ok <- TRUE
for (p in c("survival", "coxme", "bdsmatrix", "nlme")) {
  v <- tryCatch({
    suppressPackageStartupMessages(library(p, character.only = TRUE))
    as.character(packageVersion(p))
  }, error = function(e) { ok <<- FALSE; paste("NOT AVAILABLE:", conditionMessage(e)) })
  where <- tryCatch(dirname(find.package(p)), error = function(e) "-")
  cat(sprintf("  %-10s %s  (%s)\n", p, v, where))
}
cat("  jsonlite   ", if (requireNamespace("jsonlite", quietly = TRUE)) as.character(packageVersion("jsonlite")) else "not available (not needed)", "\n", sep = "")
if (ok) {
  # the functions and arguments refit_fit.R relies on
  need <- c("coxme", "coxme.control")
  miss <- need[!vapply(need, exists, TRUE)]
  if (length(miss)) { ok <- FALSE; cat("  missing functions:", miss, "\n") }
  fa <- names(formals(coxme))
  cat("  coxme() arguments:", paste(fa, collapse = ", "), "\n")
  cat("  coxme.control() arguments:", paste(names(formals(coxme.control)), collapse = ", "), "\n")
  if (!all(c("vfixed", "ties") %in% fa)) { ok <- FALSE; cat("  coxme() lacks vfixed or ties\n") }
}
cat(if (ok) "PACKAGES PASS\n" else "PACKAGES FAIL\n")
quit(save = "no", status = if (ok) 0 else 1)
