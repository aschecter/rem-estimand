#!/bin/bash
#SBATCH --job-name=ormb_s4
#SBATCH --array=1-400%200
#SBATCH --output=logs/ormb_s4_%A_%a.out
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
# S4 finished and was collected (2026-11). Kept as the record of how it ran; it no longer runs.
echo "s4_array.sh is retired: S4 is finished; this task does nothing"; exit 0
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code && python sim_s4.py run --out /scratch/$USER/ormb/s4
