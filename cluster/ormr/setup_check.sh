#!/bin/bash
# ormr setup check (login node, a few minutes; up to ~10 more the first time if coxme must be compiled).
#   1. R module, survival and coxme (installs coxme into $HOME/R/ormr-library/<R x.y> if missing)
#   2. Python environment; export scikit-learn into /scratch/$USER/ormr_out/export (reused by the jobs)
#   3. R, QUICK mode, scikit-learn E1, end to end: coxph vs Python check, coxme, checkpoint, forced
#      failure, resume from the checkpoint, skip of a complete result, status
#   4. R on the simulated test unit (known random-intercept variance 1) and both reference checks
# Everything is also written to setup.log. The last line says PASSED or FAILED.
cd "$(dirname "$0")" || exit 1
HERE=$(pwd)
source ./config.sh
exec > >(tee setup.log) 2>&1
fail() { echo; echo "ormr setup check FAILED at: $1"; exit 1; }
echo "ormr setup check, $(date '+%Y-%m-%d %H:%M:%S'), host $(hostname)"

echo; echo "== 1. R and packages ($R_MODULE)"
(
  load_r || exit 1
  echo "R_LIBS_USER=$R_LIBS_USER"
  if ! Rscript -e 'suppressPackageStartupMessages(library(coxme))' >/dev/null 2>&1; then
    echo "coxme is not available: installing it from $CRAN into $R_LIBS_USER"
    Rscript -e "install.packages('coxme', lib = Sys.getenv('R_LIBS_USER'), repos = '$CRAN', dependencies = c('Depends', 'Imports', 'LinkingTo'))" </dev/null
  fi
  Rscript code/refit_pkgcheck.R || exit 1
) || fail "R module or packages (see above)"

echo; echo "== 2. Python environment and the scikit-learn export"
(
  load_py || exit 1
  python -c "import numpy, scipy, pandas, pyarrow; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__)" || exit 1
  cd code && python refit_export.py export --unit scikit-learn/scikit-learn --out "$OUT"
) || fail "Python environment or export"

echo; echo "== 3. R, QUICK mode, scikit-learn E1 (wiring test in $WIRE)"
rm -rf "$WIRE"; mkdir -p "$WIRE"
REF="$HERE/tests/ref_scikit-learn__scikit-learn__E1__quick.csv"
(
  load_r || exit 1
  cd code || exit 1
  echo "-- 3a. forced failure after the coxme checkpoint (expected: exit status 1, a .failed.txt, no result)"
  ORMR_QUICK=1 ORMR_FAIL=after_coxme Rscript refit_fit.R "$OUT/export" scikit-learn__scikit-learn E1 "$WIRE" "$REF" 2>&1 | tee "$WIRE/3a.log"
  st=${PIPESTATUS[0]}
  [ "$st" -eq 1 ] || { echo "expected exit status 1, got $st"; exit 1; }
  [ -f "$WIRE/fits/scikit-learn__scikit-learn__E1__quick.failed.txt" ] || { echo "no .failed.txt"; exit 1; }
  [ ! -f "$WIRE/fits/scikit-learn__scikit-learn__E1__quick.result.csv" ] || { echo "a result exists after a failure"; exit 1; }
  echo "-- 3b. resume (expected: reuses the checkpoint, completes)"
  ORMR_QUICK=1 Rscript refit_fit.R "$OUT/export" scikit-learn__scikit-learn E1 "$WIRE" "$REF" 2>&1 | tee "$WIRE/3b.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "the resumed run failed"; exit 1; }
  grep -q "COXPH CHECK PASSED" "$WIRE/3a.log" || { echo "no COXPH CHECK PASSED line"; exit 1; }
  grep -q "reusing checkpoint" "$WIRE/3b.log" || { echo "the checkpoint was not reused"; exit 1; }
  [ ! -f "$WIRE/fits/scikit-learn__scikit-learn__E1__quick.failed.txt" ] || { echo ".failed.txt left behind after success"; exit 1; }
  echo "-- 3c. rerun (expected: complete (skipped))"
  ORMR_QUICK=1 Rscript refit_fit.R "$OUT/export" scikit-learn__scikit-learn E1 "$WIRE" "$REF" 2>&1 | tee "$WIRE/3c.log"
  grep -q "complete (skipped)" "$WIRE/3c.log" || { echo "a complete result was not skipped"; exit 1; }
) || fail "R quick wiring test (see the lines above)"
(
  load_py || exit 1
  cd code && python refit_export.py status "$WIRE" --quick | tee "$WIRE/status.txt"
  grep -q "^ *scikit-learn/scikit-learn E1  complete" "$WIRE/status.txt"
) || fail "status of the wiring test (expected scikit-learn E1 complete)"

echo; echo "== 4. R on the simulated test unit (8 columns, true sigma^2 = 1)"
(
  load_r || exit 1
  cd code || exit 1
  Rscript refit_fit.R "$HERE/tests/export" sim E1 "$WIRE" "$HERE/tests/ref_sim__E1.csv" 2>&1 | tee "$WIRE/4.log"
  [ "${PIPESTATUS[0]}" -eq 0 ]
) || fail "R fit of the simulated test unit"

echo; echo "== summary"
cat "$WIRE/3b.log" "$WIRE/4.log" | grep -E "COXPH CHECK|REFCHECK|inner convergence|recomputed PPL|retry|PROFILE ERROR|captured warning|coxme:" | sed 's/^/  /'
if cat "$WIRE/3b.log" "$WIRE/4.log" | grep -q "REFCHECK.*-> DIFF\|REFCHECK ERROR\|PROFILE ERROR"; then
  echo "ormr setup check PASSED, BUT WITH REFERENCE DIFFERENCES: bring setup.log back before submitting the pilot"
else
  echo "ormr setup check PASSED: packages, export, coxph = Python, coxme, checkpoint, failure, resume, skip, status, simulated unit"
fi
