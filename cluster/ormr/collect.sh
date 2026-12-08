#!/bin/bash
# Gather results, status, logs and the sacct record into /scratch/$USER/ormr_results.tar.gz (the one
# file to bring back). Works on an incomplete run too. Uses only bash, tar and the Python module
# (no zip). The coxme checkpoints (.rds) and the exported tables are left on scratch (large);
# the exports' .json files (counts, checksums, Python fits) are included.
cd "$(dirname "$0")" || exit 1
source ./config.sh
C="$SCRATCH/ormr_collected"
rm -rf "$C" && mkdir -p "$C/fits" "$C/export" "$C/logs"
sacct -u "$USER" -S "$SACCT_START" --name=ormr,ormr_pilot \
  --format=JobID%20,JobName%14,State,ExitCode,Elapsed,MaxRSS,NodeList > "$C/sacct.txt" 2>&1
( load_py >/dev/null 2>&1 && cd code && python refit_export.py status "$OUT" ) > "$C/status.txt" 2>&1
cp "$OUT"/fits/*.result.csv "$OUT"/fits/*.failed.txt "$OUT"/fits/*.attempts "$C/fits/" 2>/dev/null
cp "$OUT"/export/*.json "$OUT"/export/*.python.csv "$C/export/" 2>/dev/null
cp logs/*.out "$C/logs/" 2>/dev/null
cp setup.log "$C/" 2>/dev/null
cp -r "$WIRE" "$C/wire" 2>/dev/null && rm -f "$C"/wire/fits/*.rds
cat "$C/status.txt"
cd "$SCRATCH" && rm -f ormr_results.tar.gz && tar czf ormr_results.tar.gz ormr_collected \
  && echo "bring back $SCRATCH/ormr_results.tar.gz ($(du -h ormr_results.tar.gz | cut -f1))"
