#!/bin/bash
# GitHub tasks actually done (complete / partial / exhausted / missing), plus unconverged and unstable fits.
#   bash check.sh                                        full run   (/scratch/$USER/ormb/gh, logs/ormb_gh*.out)
#   bash check.sh /scratch/$USER/ormb_pilot2 ormb_pilot2  re-pilot
cd "$(dirname "$0")" || exit 1
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate
B=${1:-/scratch/$USER/ormb}
L=${2:-ormb_gh}
(cd code && python gh_fits.py status $B/gh)
echo "--- logs (logs/${L}*.out) showing partial or waiting tasks, refusals, time limits or tracebacks:"
grep -l -E "^partial|^waiting|^stale|TIME LIMIT|CANCELLED|Traceback|Killed|oom" logs/${L}*.out 2>/dev/null | head -20
