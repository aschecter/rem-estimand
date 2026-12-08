#!/bin/bash
# One-time: Python environment for the ORM simulation.
ml Python/3.11.3-GCCcore-12.3.0 || { echo "Run: module spider Python  and edit the ml line"; exit 1; }
python -m venv $HOME/ormsim_env
source $HOME/ormsim_env/bin/activate
pip install --upgrade pip
pip install numpy scipy pandas pyarrow scikit-learn
cd "$(dirname "$0")/code" && ORMSIM_QUICK=1 python sim_run.py --mode main --task 701 --out /scratch/$USER/ormsim_test && rm -rf /scratch/$USER/ormsim_test && echo "ormsim_env ready; wiring test passed"
