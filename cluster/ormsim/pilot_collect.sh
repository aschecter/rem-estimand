#!/bin/bash
# Collect the pilot and tar raw task files + tables + logs (the one file to bring back).
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
(cd code && python collect_sim.py /scratch/$USER/ormsim_pilot /scratch/$USER/ormsim_pilot/collected --present-only)
mkdir -p /scratch/$USER/ormsim_pilot/logs && cp logs/pilot_* /scratch/$USER/ormsim_pilot/logs/ 2>/dev/null
cd /scratch/$USER && rm -f ormsim_pilot.tar.gz && tar czf ormsim_pilot.tar.gz ormsim_pilot && echo "bring back /scratch/$USER/ormsim_pilot.tar.gz"
