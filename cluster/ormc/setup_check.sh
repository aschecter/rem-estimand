#!/bin/bash
# Round C setup check (about 2-3 min, login node). Uses the round A environment ($HOME/ormsim_env).
# Quick wiring test of one task (cell 6, replication 0; all four pieces) with a forced failure,
# a resume, status and collect. Prints "ormc setup check PASSED" at the end if everything worked.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
ml Python/3.11.3-GCCcore-12.3.0 || { echo "Run: module spider Python  and edit the ml lines"; exit 1; }
source $HOME/ormsim_env/bin/activate || { echo "ormsim_env missing: run round A's setup_env.sh first"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c "import numpy, scipy, pandas, pyarrow; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__)"
T=/scratch/$USER/ormc_wire; rm -rf $T
cd code || exit 1
fail() { echo "ormc setup check FAILED at: $1"; exit 1; }
CONFIRM_QUICK=1 CONFIRM_FAIL=C_rs python sim_confirm.py run --task 100 --out $T
[ $? -eq 3 ] || fail "forced failure (expected exit code 3)"
CONFIRM_QUICK=1 python sim_confirm.py run --task 100 --out $T || fail "resume after the forced failure"
python sim_confirm.py status $T | tee $T/status.txt
grep -q "^confirm: 1/125 complete" $T/status.txt || fail "status (expected 1/125 complete)"
python sim_confirm.py collect $T $T/collected --present-only > /dev/null || fail "collect"
[ -s $T/collected/est.csv ] && [ -s $T/collected/worlds.csv ] || fail "collect wrote no est.csv / worlds.csv"
rm -rf $T
echo "ormc setup check PASSED: wiring test, forced failure, resume, status and collect all work"
