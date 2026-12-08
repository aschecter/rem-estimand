#!/bin/bash
# GitHub re-pilot at full settings; no S4. Writes to /scratch/$USER/ormb_pilot2/gh.
# Stage 1 = lines 1-6 of repilot_tasks.txt: main all|primary, pytorch|primary, scikit-learn|primary,
#   all|chooser10 (48 h each); boot_cheap all chunk 0 (12 h); boot_rs all chunk 0 (24 h).
# Stage 2 = lines 7-8: boot_mix all chunk 0 and pytorch chunk 0 (24 h each); they need the main fits,
#   so they start only after every stage-1 job has ended (afterany).
# Running it again resubmits everything; complete tasks exit at once, partial ones resume.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
[ -f logs/ormb_pilot2_since.txt ] || date +%F > logs/ormb_pilot2_since.txt   # sacct start date for repilot_collect.sh
A=$(sbatch --parsable --array=1-4 --time=48:00:00 repilot_array.sh) || exit 1
B=$(sbatch --parsable --array=5 --time=12:00:00 repilot_array.sh) || exit 1
C=$(sbatch --parsable --array=6 --time=24:00:00 repilot_array.sh) || exit 1
D=$(sbatch --parsable --array=7-8 --time=24:00:00 --dependency=afterany:$A:$B:$C repilot_array.sh) || exit 1
echo "re-pilot stage 1: jobs $A (main) $B (boot_cheap) $C (boot_rs); stage 2: job $D (boot_mix, waits for stage 1)"
