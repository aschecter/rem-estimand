#!/usr/bin/env bash
# Stage one cluster round: copy the code and data it needs next to its Slurm scripts.
#   bash cluster/stage.sh <ormsim|ormb|ormc|ormr>
set -euo pipefail
cd "$(dirname "$0")/.."
R=${1:?usage: bash cluster/stage.sh <ormsim|ormb|ormc|ormr>}
SHARED="mrem_core.py mrem_continuous.py mrem_intensity.py sim_estimators.py phase1_numcheck.py"
META=1
case "$R" in
  ormsim) CODE="$SHARED sim_semisynth.py sim_run.py status_sim.py collect_sim.py" ;;
  ormb)   CODE="$SHARED gh_fits.py profile_choice_stats.py sim_s4.py" ;;
  ormc)   CODE="$SHARED sim_semisynth.py sim_run.py sim_confirm.py" ;;
  ormr)   CODE="sim_estimators.py profile_choice_stats.py refit_export.py refit_reference.py refit_fit.R refit_pkgcheck.R"; META=0 ;;
  *) echo "unknown round: $R"; exit 1 ;;
esac
D=cluster/$R
rm -rf "$D/code" "$D/outputs" "$D/tests"
mkdir -p "$D/code" "$D/logs"
for f in $CODE; do cp "code/$f" "$D/code/"; done
[ "$R" = ormb ] && cp -r code/github_api "$D/code/"
[ "$R" = ormr ] && cp -r code/refit_tests "$D/tests"
for p in outputs/choice_api/*/; do
  n=$(basename "$p"); mkdir -p "$D/outputs/choice_api/$n"
  cp "$p/choice_rows.parquet" "$D/outputs/choice_api/$n/"
  [ "$META" = 1 ] && cp "$p/actor_meta.csv" "$D/outputs/choice_api/$n/"
done
[ "$R" = ormb ] && { mkdir -p "$D/outputs/s4_base"; cp outputs/s4_base/n_events.csv "$D/outputs/s4_base/"; }
echo "staged $D"
