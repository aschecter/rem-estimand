#!/bin/bash
# Pilot at full production settings (audit 2026-11-11): S1, S2 (SD 1, r2 0.5), S3 rho 0.5 and 0.9,
# one cheap-bootstrap task and one random-slope-bootstrap task. Run this before the full arrays.
#SBATCH --job-name=orm_pilot
#SBATCH --partition=batch
#SBATCH --array=1-6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pilot_%A_%a.out
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
read MODE ID <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" pilot_tasks.txt)"
cd code && python sim_run.py --mode $MODE --task $ID --out /scratch/$USER/ormsim_pilot
