#!/bin/bash
# Full GitHub run (after setup_check.sh passes); no S4. Writes to /scratch/$USER/ormb/gh.
# Safe to run again: complete tasks exit at once, partial and missing ones resume.
# Refuses to submit (preflight, exit 6) if /scratch/$USER/ormb/gh holds task files written by older code
# or under another manual bot list: those would be refused task by task (exit 5) and never fill in.
cd "$(dirname "$0")" || exit 1
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate || { echo "ormsim_env missing"; exit 1; }
(cd code && python gh_fits.py preflight /scratch/$USER/ormb/gh < /dev/null) || { echo "NOT SUBMITTED"; exit 1; }
mkdir -p logs
[ -f logs/ormb_full_since.txt ] || date +%F > logs/ormb_full_since.txt   # sacct start date for collect.sh
J=$(sbatch --parsable gh_main_array.sh) || exit 1
echo "gh main: job $J"
sbatch gh_boot_cheap_array.sh
sbatch gh_boot_rs_array.sh
sbatch --dependency=afterany:$J gh_boot_mix_array.sh
