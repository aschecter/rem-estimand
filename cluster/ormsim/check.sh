#!/bin/bash
# What is actually done: complete / partial / exhausted / missing per mode, plus
# unconverged and unstable fits. Counting files is not enough (audit 2026-11-11).
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate
(cd code && python status_sim.py /scratch/$USER/ormsim)
echo "--- array tasks that exited non-zero (partial) or hit limits:"
grep -l -E "^partial|TIME LIMIT|CANCELLED|Traceback" logs/*.out 2>/dev/null | head
