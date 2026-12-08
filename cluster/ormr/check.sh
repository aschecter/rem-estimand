#!/bin/bash
# What is actually done: complete / failed / exhausted / killed_or_running / missing, per fit, with
# the flags each result carries (lessons log L17: counting files is not enough), then anything in
# the logs that points to a failure.
cd "$(dirname "$0")" || exit 1
source ./config.sh
( load_py >/dev/null 2>&1 && cd code && python refit_export.py status "$OUT" )
echo "--- log lines pointing to failures (FAILED, ACCESSOR, coxph check, R errors, time limit, memory):"
grep -H -E "FAILED|ACCESSOR|COXPH CHECK FAILED|^Error|Execution halted|DUE TO TIME LIMIT|CANCELLED|oom-kill|Out Of Memory|Killed|exhausted" logs/*.out 2>/dev/null | head -40
echo "--- inner convergence and retries reported by the fits:"
grep -H -E "inner convergence|refitting with coxme.control|PROFILE ERROR" logs/*.out 2>/dev/null | head -40
