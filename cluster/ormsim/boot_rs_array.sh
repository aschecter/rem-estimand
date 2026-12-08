#!/bin/bash
#SBATCH --job-name=orm_boot_rs
#SBATCH --partition=batch
#SBATCH --array=1-300%250
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --output=logs/boot_rs_%A_%a.out
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd code && python sim_run.py --mode boot_rs --out /scratch/$USER/ormsim
