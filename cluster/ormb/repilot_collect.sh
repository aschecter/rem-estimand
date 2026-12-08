#!/bin/bash
# Re-pilot: merge the task JSONs into CSVs, then tar the CSVs, the raw task JSONs, this pilot's .out
# logs and its sacct record into /scratch/$USER/ormb_pilot2.tar.gz (the one file to bring back).
cd "$(dirname "$0")" || exit 1
ml Python/3.11.3-GCCcore-12.3.0 >/dev/null 2>&1
source $HOME/ormsim_env/bin/activate
B=/scratch/$USER/ormb_pilot2
S=$(cat logs/ormb_pilot2_since.txt 2>/dev/null); S=${S:-$(date +%F)}
mkdir -p $B/collected/logs
sacct -u $USER -S $S --name=ormb_pilot2 --format=JobID%20,JobName%14,State,ExitCode,Elapsed,MaxRSS,NodeList > $B/collected/logs/ormb_pilot2_sacct.txt
(cd code && python gh_fits.py collect $B/gh $B/collected/gh --present-only)
cp logs/ormb_pilot2_*.out repilot_tasks.txt $B/collected/logs/ 2>/dev/null
cd $B || exit 1
rm -f ../ormb_pilot2.tar.gz && tar czf ../ormb_pilot2.tar.gz collected gh && echo "bring back /scratch/$USER/ormb_pilot2.tar.gz"
