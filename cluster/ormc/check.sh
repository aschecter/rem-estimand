#!/bin/bash
# What is actually done (complete / partial / exhausted / missing), plus unconverged fits.
# Counting files is not enough (lessons log L17).
cd "$(dirname "$0")" || exit 1
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate
(cd code && python sim_confirm.py status /scratch/$USER/ormc_out)
echo "--- logs showing partial tasks, failed pieces, time limits or tracebacks:"
grep -l -E "^partial|: error|TIME LIMIT|CANCELLED|Traceback|oom-kill|Out Of Memory" logs/*.out 2>/dev/null | head -20
