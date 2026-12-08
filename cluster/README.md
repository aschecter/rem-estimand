# Cluster rounds

The fits ran on a Slurm cluster as array jobs, one core per task. The scripts here are the ones
that were submitted. They are written for that cluster: the `ml` / `module load` lines, the
`batch` partition and `/scratch/$USER` will need editing elsewhere.

| Folder | What it ran | Entry points |
|---|---|---|
| `ormsim/` | Choice-side simulation: 10 cells x 100 replications, plus bootstrap arrays | `setup_env.sh`, `main_array.sh`, `boot_cheap_array.sh`, `boot_rs_array.sh`, `collect.sh` |
| `ormb/` | GitHub fits (25 main tasks, 220 bootstrap tasks) and the initiation-side simulation S4 (400 tasks) | `setup_check.sh`, `submit_full.sh`, `s4_array.sh`, `collect.sh` |
| `ormc/` | Confirmation round for the random-slope estimator (125 tasks) | `setup_check.sh`, `submit_pilot.sh`, `confirm_array.sh`, `collect.sh` |
| `ormr/` | Target random-intercept refit in R with coxme (10 fits) | `setup_check.sh`, `submit_pilot.sh`, `submit_full.sh`, `collect.sh` |

Scripts named `pilot_*`, `repilot_*` and `submit_repilot.sh` are the pilot runs, kept as a record.
In `ormb/`, `s4_array.sh` exits at once as shipped (S4 had finished before the GitHub run); remove
the early exit to run it.

## Staging a round

Each round expects its own copy of the code and data next to its scripts (`<round>/code`,
`<round>/outputs/choice_api`, and for `ormr` also `<round>/tests`). From the repository root:

```bash
bash cluster/stage.sh ormb      # or ormsim, ormc, ormr
```

Then copy `cluster/<round>/` to the cluster, create the Python environment once with
`ormsim/setup_env.sh`, and follow the entry points above. `check.sh` reports complete, partial
and missing tasks; submitting again resumes them. `collect.sh` packs the results into one archive;
unpack it under `outputs/` in the layout `run_all.sh` reads (see the table in the top-level README).

`stage.sh` was written for this release and copies the current `code/`. It has not been run on a
cluster. The original `ormsim` round used an earlier version of `sim_estimators.py` and
`sim_semisynth.py`, from before the opt-in `common=` and `moderator=` arguments were added; with
those arguments left at their defaults the code path is the same.

Every task draws its random numbers from seeds fixed by the task index.
