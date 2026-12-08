#!/bin/bash
#SBATCH --job-name=ormb_ghmain
#SBATCH --array=1-25
#SBATCH --output=logs/ormb_ghmain_%A_%a.out
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=48:00:00
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code && python gh_fits.py run --mode main --out /scratch/$USER/ormb/gh
