#!/bin/bash
#SBATCH --job-name=ormb_ghbm
#SBATCH --array=1-100
#SBATCH --output=logs/ormb_ghbm_%A_%a.out
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code && python gh_fits.py run --mode boot_mix --out /scratch/$USER/ormb/gh
