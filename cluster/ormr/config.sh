#!/bin/bash
# Settings shared by every ormr script (sourced, not run). Change the R module here only.
R_MODULE="R/4.4.2-gfbf-2024a"                 # one of: module spider R (4.2.1 ... 4.5.1 on Sapelo2)
PY_MODULE="Python/3.11.3-GCCcore-12.3.0"      # the round A / B environment's Python
PY_ENV="$HOME/ormsim_env"
CRAN="https://cloud.r-project.org"
SCRATCH="${ORMR_SCRATCH:-/scratch/$USER}"      # override only for a laptop test of the scripts
OUT="$SCRATCH/ormr_out"                 # exports, fits, checkpoints (pilot and full run share it)
WIRE="$SCRATCH/ormr_wire"               # setup_check.sh's quick wiring test
RLIB_ROOT="$HOME/R/ormr-library"              # coxme is installed here if the R module lacks it
SACCT_START="2026-12-01"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1

# R and Python are loaded in separate subshells: the two modules use different compiler
# toolchains (GCCcore 13 vs 12), and loading both at once can swap libraries under the other.
load_r() {
  module load "$R_MODULE" || { echo "could not load $R_MODULE: run  module spider R  and edit R_MODULE in config.sh"; return 1; }
  local v
  v=$(Rscript -e 'cat(paste(R.version$major, sub("\\..*", "", R.version$minor), sep = "."))') || return 1
  export R_LIBS_USER="$RLIB_ROOT/$v"
  mkdir -p "$R_LIBS_USER"
}
load_py() {
  module load "$PY_MODULE" || { echo "could not load $PY_MODULE"; return 1; }
  source "$PY_ENV/bin/activate" || { echo "$PY_ENV missing: run round A's setup_env.sh first"; return 1; }
}
