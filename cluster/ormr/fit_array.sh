#!/bin/bash
#SBATCH --job-name=ormr
#SBATCH --partition=batch
#SBATCH --array=1-10
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/ormr_%A_%a.out
# One array index = one line of tasks.txt (unit, specification). With an argument (a file of line
# numbers, as submit_pilot.sh passes), the array index picks a line of that file instead.
# Each task first exports its unit (Python; skipped if a complete export exists; under a minute even
# for "all"), then fits it (R). Safe to submit again: complete fits exit at once, failed and killed
# ones are retried (3 attempts per fit), a saved coxme checkpoint is reused.
cd "$SLURM_SUBMIT_DIR" || exit 1
source ./config.sh
LINE=$SLURM_ARRAY_TASK_ID
[ -n "$1" ] && LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
read -r UNIT SPEC < <(sed -n "${LINE}p" tasks.txt)
[ -n "$UNIT" ] && [ -n "$SPEC" ] || { echo "no task on line '$LINE' of tasks.txt"; exit 1; }
TAG=${UNIT//\//__}
echo "task line $LINE: unit $UNIT spec $SPEC (job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}, node $(hostname), $(date '+%Y-%m-%d %H:%M:%S'))"
( load_py && cd code && python refit_export.py export --unit "$UNIT" --out "$OUT" ) || { echo "EXPORT FAILED for $UNIT"; exit 1; }
( load_r && cd code && Rscript refit_fit.R "$OUT/export" "$TAG" "$SPEC" "$OUT" )
st=$?
echo "Rscript exit status $st ($(date '+%Y-%m-%d %H:%M:%S'))"
exit $st
