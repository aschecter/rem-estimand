#!/bin/bash
# Merge results into CSVs and tar them with the sacct log, the logs and the task files
# (the one file to bring back). Works on an incomplete run too: status.csv and problems.txt
# record what is partial or missing. Uses only bash, tar and the loaded Python (no zip).
cd "$(dirname "$0")" || exit 1
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate
O=/scratch/$USER/ormc_out
C=/scratch/$USER/ormc_collected
rm -rf $C && mkdir -p $C/logs
sacct -u $USER -S 2026-11-30 --name=ormc,ormc_pilot --format=JobID%20,JobName%14,State,ExitCode,Elapsed,MaxRSS,NodeList > $C/sacct.txt
(cd code && python sim_confirm.py collect $O $C) || echo "WARNING: collect exited non-zero (see above)"
cp logs/*.out $C/logs/ 2>/dev/null
cd /scratch/$USER && rm -f ormc_results.tar.gz && tar czf ormc_results.tar.gz ormc_collected ormc_out \
  && echo "bring back /scratch/$USER/ormc_results.tar.gz"
