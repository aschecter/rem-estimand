#!/bin/bash
# Pilot at full settings: scikit-learn E1 and E5, pytorch E1 (lines 1, 2, 7 of tasks.txt), written
# to the same folder as the full run (/scratch/$USER/ormr_out), so the full array skips them.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
sbatch --job-name=ormr_pilot --array=1-3 --output=logs/ormr_pilot_%A_%a.out fit_array.sh pilot_tasks.txt
