# The Estimand Problem in Relational Event Models: code and data

Replication package for

> Schecter, A. *The Estimand Problem in Relational Event Models: Information Weighting Under Actor
> Heterogeneity.* Working paper, 2026.

**Status: working paper.** Code, data and results may change until a tagged release says otherwise.

The paper shows that the coefficient of a pooled relational event model is a weighted average of
actor-level slopes, with weights that grow with each actor's number of events. It defines five
estimands a study might target (E1 to E5), uses a simulation built on real choice sets to show which
estimator reaches which, and applies the estimators to review and comment activity in four
open-source projects.

This repository holds

- the code for the simulations, the GitHub analysis, and every table and figure;
- the choice data for the four projects (account names of people replaced by codes);
- the collected results of every cluster run, from which all tables and figures are rebuilt;
- an R script for the paper's reporting steps (`code/workflow_sketch.R`), for use on your own data.

## Reproduce the tables and figures

```bash
pip install -r requirements.txt
bash run_all.sh
```

This takes about 2 minutes on a laptop. It rebuilds every result table, the paper's tables
(`outputs/tables_paper/paper/`) and figures (`outputs/figures/paper_v2/`) from the collected
results in `outputs/`. No model is fit in this step.

Checked on 2026-12-08 in a fresh virtual environment (Python 3.13.9, Windows 11, the versions in
`requirements.txt`): every regenerated CSV, Markdown table and PNG figure was byte-identical to
the file shipped here. PDF figures carry a creation time and were not compared. The run also writes
three `summary.md` files and one `.docx`, which are not tracked.

To check that the estimation code reproduces stored fits (about 20 seconds; pooled conditional
logits on the four projects and two bootstrap resamples):

```bash
cd code && PYTHONUTF8=1 OMP_NUM_THREADS=1 python gh_g4_runs.py check
```

## Rerun the fits

The fits ran as Slurm array jobs on a university cluster (one core per task; the GitHub run alone
is 245 tasks of up to 48 hours). `cluster/README.md` describes the four rounds and how to stage
them. Each round's `collect.sh` gathers the task files into the layout under `outputs/` that
`run_all.sh` reads.

| Paper section | Fitting code | Cluster round | Collected results | Tabulated by |
|---|---|---|---|---|
| Simulation, choice side (cells S1 to S3) | `sim_semisynth.py`, `sim_estimators.py`, `sim_run.py` | `cluster/ormsim` | `outputs/sim_full/ormsim_collected` | `sim_results.py` |
| Simulation, confirmation round | `sim_confirm.py` | `cluster/ormc` | `outputs/sim_confirm` | `confirm_results.py` |
| Simulation, initiation side (S4) | `sim_s4.py` | `cluster/ormb` (`s4_array.sh`) | `outputs/round_b/s4_full` | `s4_results.py` |
| GitHub fits and actor bootstrap | `gh_fits.py` | `cluster/ormb` | `outputs/round_b/full` | `gh_results_tables.py` |
| GitHub, target random-intercept refit (R, coxme) | `refit_export.py`, `refit_fit.R` | `cluster/ormr` | `outputs/refit_full` | `refit_results.py`, `refit_criterion.py` |
| GitHub, follow-up laptop fits | `gh_g4_runs.py`, `gh_within_tier.py`, `gh_crosstab_fits.py` | none | `outputs/round_b/full/{g4,within_tier,crosstab}` | `gh_within_tier_collect.py` |
| GitHub, form of the prior-edge term (R) | `prior_edge_form_check.R` | none | `outputs/prior_edge_form_check` | `table_S13.md` (assembled by hand) |
| Supplementary Appendix A numerical check | `phase1_numcheck.py` | none | `outputs/phase1` | |

`mrem_core.py`, `mrem_continuous.py` and `mrem_intensity.py` are the mixture and random-slope
estimators the scripts above call.

## Data

`outputs/choice_api/<project>/` holds the analysis data for pytorch/pytorch, home-assistant/core,
scikit-learn/scikit-learn and rust-lang/rust: comments and reviews on issues and pull requests,
1 September 2023 to 30 June 2024 (burn-in to 29 February 2024; modeled events from 1 March 2024).
Each modeled event is one row for the chosen target plus seven sampled alternatives. The pooled
unit has 797 actors and 136,260 events. Columns are described in
`docs/data_dictionary.md`; the build rules are in `code/github_api/design_api.json`.

**Account names.** Accounts not flagged as bots are renamed to `u` plus ten hex digits of a salted
hash; the salt is not published. The same account has the same code in every file. Bot accounts
keep their names. No estimate depends on the names. These codes are not anonymity: the data keep
public issue numbers and timestamps, so an account can be found again by matching against GitHub.
Please do not try.

**Raw data.** The raw API pulls are not redistributed. `code/github_api/pull_repo.py` pulls them
again (see `code/github_api/README_api.md`; needs a GitHub token), and
`code/build_choice_data_api.py` builds the choice rows from a pull. A new pull will not match the
frozen data exactly: GitHub's records change (deleted accounts and comments, edited labels), and
the build then uses real account names.

## Use the workflow on your own data

`code/workflow_sketch.R` implements the paper's reporting steps (Section 6; Online Supplement S9) with
the survival, data.table and RTMB packages. Input is one row per alternative per choice event with
columns `set`, `chosen`, `actor` and one column per statistic; the file header gives the details.
It computes the actor weights behind a pooled estimate, the capped-weight and activity-interacted
fits, random-slope fits, and an actor bootstrap. Its recorded output on the paper's data is in
`outputs/workflow_check/`. Mixture fits are in Python only (`sim_estimators.mixture`).

## Layout

```
code/                 analysis scripts (Python; three R scripts)
  github_api/         raw-data pull, frozen design rules, manual bot list
  refit_tests/        reference fits used to validate refit_fit.R
cluster/              Slurm scripts for the four cluster rounds
outputs/
  choice_api/         choice data, four projects
  sim_full/           choice-side simulation: collected results and tables
  sim_confirm/        confirmation round: task files, logs, tables
  round_b/full/       GitHub run: task files, logs, tables, follow-up fits
  round_b/s4_full/    initiation-side simulation: task files and tables
  round_b/pilot*/     pilot task files (the GitHub tables check the full run against them)
  refit_full/         target random-intercept refit
  tables_paper/       section tables; paper/ holds the paper's tables (see Table numbering)
  prior_edge_form_check/  check on the form of the prior-edge term
  figures/            section figures; paper_v2/ holds Figures 1-6
docs/                 data dictionary
run_all.sh            rebuilds tables and figures from outputs/
requirements.txt      Python packages and versions
```

## Table numbering

File names under `outputs/tables_paper/paper/` keep the numbering of an earlier draft. They map to
the current manuscript as follows.

| File | Manuscript |
|---|---|
| `table_2` to `table_5` | Tables 3 to 6 |
| `table_S3` to `table_S9` | Tables S2 to S8 |
| `table_S11`, `table_S12` | Tables S10, S11 |
| `table_S13` | Table S12 |

Tables 1, 2 and 7 of the manuscript are text tables and have no file here. The R code listed as
Section S9 of the supplement is `code/workflow_sketch.R`.

## Notes on the code

Comments and docstrings refer to project records that are not part of this repository: a frame
document (`frame §6.1`), a work plan (`work plan 3.3`), decision gates (`G2` to `G4`), a ledger of
analysis runs (`ledger A036`) and a lessons log (`L13`). Read them as provenance notes. Dates in
comments mark when a rule was set or changed; `code/github_api/manual_bots.json` records one change
made after seeing results, and the paper reports it as such.

Software: Python 3.13.9 for tables and figures; Python 3.11.3 with numpy, scipy, pandas, pyarrow
and scikit-learn on the cluster; R 4.4.2 with survival and coxme for `refit_fit.R`; R 4.6.2 with
survival, data.table and RTMB for `workflow_sketch.R`.

## License and citation

Code: MIT (`LICENSE`). Data and results under `outputs/`: CC BY 4.0 (`LICENSE-data`).
To cite, see `CITATION.cff`.

Questions and problems: please open an issue.
