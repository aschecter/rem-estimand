#!/bin/bash
# Pilot at full settings: replication 0 of each cell (tasks in pilot_tasks.txt), written to the same
# folder as the full run (/scratch/$USER/ormc_out), so the full array skips these 5 tasks.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
sbatch --job-name=ormc_pilot --array=1-5 --output=logs/ormc_pilot_%A_%a.out confirm_array.sh pilot_tasks.txt
