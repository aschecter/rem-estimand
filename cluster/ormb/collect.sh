#!/bin/bash
# Full GitHub run: merge results into CSVs and tar them with the raw task JSONs, the .out logs and sacct
# (the one file to bring back; code/gh_results_check.py reads it). No S4.
cd "$(dirname "$0")" || exit 1
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate
B=/scratch/$USER/ormb
S=$(cat logs/ormb_full_since.txt 2>/dev/null); S=${S:-$(date +%F)}
mkdir -p $B/collected/gh_logs
sacct -u $USER -S $S --name=ormb_ghmain,ormb_ghbc,ormb_ghbr,ormb_ghbm --format=JobID%20,JobName%14,State,ExitCode,Elapsed,MaxRSS,NodeList > $B/collected/gh_logs/ormb_gh_sacct.txt
(cd code && python gh_fits.py collect $B/gh $B/collected/gh < /dev/null)
cp logs/ormb_gh*.out $B/collected/gh_logs/ 2>/dev/null
cd $B || exit 1
rm -f ../ormb_gh_results.tar.gz && tar czf ../ormb_gh_results.tar.gz collected/gh collected/gh_logs gh && echo "bring back /scratch/$USER/ormb_gh_results.tar.gz"
