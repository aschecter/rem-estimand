#!/usr/bin/env bash
# Rebuild every result table, paper table and figure from the collected results in outputs/.
# No model is fit here (the fits ran on a Slurm cluster; see cluster/README.md).
# About 2 minutes on a laptop. Run from the repository root:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 MPLBACKEND=Agg
PY=${PYTHON:-python}

step() { echo; echo "[$1/14] $2"; }

step 1 "GitHub descriptive table  -> outputs/descriptives"
(cd code && $PY descriptive_table.py > /dev/null)

step 2 "Choice-side simulation tables  -> outputs/sim_full/tables"
$PY code/sim_results.py outputs/sim_full/ormsim_collected outputs/sim_full --sacct outputs/sim_full/full_sacct.txt

step 3 "Initiation-side simulation (S4) tables  -> outputs/round_b/s4_full/tables"
$PY code/s4_results.py outputs/round_b/s4_full outputs/round_b/s4_full

step 4 "Confirmation-round tables  -> outputs/sim_confirm/tables"
$PY code/confirm_results.py outputs/sim_confirm outputs/sim_full/ormsim_collected outputs/sim_confirm

step 5 "GitHub result tables  -> outputs/round_b/full/tables"
$PY code/gh_results_tables.py outputs/round_b/full outputs/round_b/full/tables

step 6 "Within-tier fits, collected  -> outputs/round_b/full/within_tier"
$PY code/gh_within_tier_collect.py > /dev/null

step 7 "Target random-intercept refit criterion  -> outputs/refit_full/refit_criterion.csv"
$PY code/refit_criterion.py outputs/refit_full/ormr_collected outputs/round_b/full/tables/divergence_long.csv outputs/refit_full/refit_criterion.csv > /dev/null

step 8 "Section tables, simulation  -> outputs/tables_paper"
$PY code/tab_sim.py
step 9 "Section tables, GitHub  -> outputs/tables_paper"
$PY code/tab_github.py
step 10 "Section figures, simulation  -> outputs/figures"
$PY code/fig_sim.py
step 11 "Section figures, GitHub  -> outputs/figures"
$PY code/fig_github.py

step 12 "Paper tables 2-5 and S3-S9  -> outputs/tables_paper/paper"
$PY code/tab_paper.py
step 13 "Supplement tables S11, S12  -> outputs/tables_paper/paper"
$PY code/tab_supp_v4.py
step 14 "Paper figures 1-6  -> outputs/figures/paper_v2"
$PY code/fig_paper_v2.py

echo; echo "Done. Paper tables: outputs/tables_paper/paper   Paper figures: outputs/figures/paper_v2"
