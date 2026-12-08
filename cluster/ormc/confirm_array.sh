#!/bin/bash
#SBATCH --job-name=ormc
#SBATCH --partition=batch
#SBATCH --array=1-125
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ormc_%A_%a.out
# One array index = one task (cell x replication). With an argument (a tasks file, as
# submit_pilot.sh passes), the array index picks a line of that file instead.
# Safe to submit again: complete tasks exit at once, partial and missing ones resume.
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code || exit 1
if [ -n "$1" ]; then
  python sim_confirm.py run --tasks-file "../$1" --out /scratch/$USER/ormc_out
else
  python sim_confirm.py run --out /scratch/$USER/ormc_out
fi
