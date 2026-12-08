#!/bin/bash
# Full run: all 10 fits (fits completed by the pilot exit at once). Safe to submit again.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
sbatch fit_array.sh
