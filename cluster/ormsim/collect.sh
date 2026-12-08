#!/bin/bash
# Merge results into CSVs and tar them (zip is not installed on the Sapelo2 submit node; pilot 2026-11-12) (the one file to bring back). Run after check.sh says ALL COMPLETE,
# or anyway: status.csv and problems.txt record what is partial or missing.
ml Python/3.11.3-GCCcore-12.3.0
source $HOME/ormsim_env/bin/activate
(cd code && python collect_sim.py /scratch/$USER/ormsim /scratch/$USER/ormsim_collected)
cd /scratch/$USER && rm -f ormsim_results.tar.gz && tar czf ormsim_results.tar.gz ormsim_collected && echo "bring back /scratch/$USER/ormsim_results.tar.gz"
