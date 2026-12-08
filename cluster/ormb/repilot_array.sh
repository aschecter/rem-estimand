#!/bin/bash
#SBATCH --job-name=ormb_pilot2
#SBATCH --output=logs/ormb_pilot2_%A_%a.out
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=48:00:00
# GitHub re-pilot (2026-11-30). Array index N runs line N of repilot_tasks.txt ("<mode> <task>", the
# gh_fits.tasks(<mode>) index). submit_repilot.sh sets --array and --time for each group of lines.
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
read MODE ID <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" repilot_tasks.txt)"
if [ -z "$MODE" ] || [ -z "$ID" ]; then echo "no line ${SLURM_ARRAY_TASK_ID} in repilot_tasks.txt"; exit 2; fi
echo "repilot line ${SLURM_ARRAY_TASK_ID}: $MODE $ID"
cd code && python gh_fits.py run --mode "$MODE" --task "$ID" --out /scratch/$USER/ormb_pilot2/gh
