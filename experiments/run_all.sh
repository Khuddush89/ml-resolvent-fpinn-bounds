#!/usr/bin/env bash
# Reproduce every number, table and figure of experiments E1-E6.
# Outputs: results/ (CSV, JSON, logs, tables) and figures/ (vector PDF).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../results ../figures
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
PY=${PYTHON:-python3}
time_it() { local t0; t0=$(date +%s); "$@"; echo "[$(( $(date +%s) - t0 )) s] $*"; }
time_it "$PY" check_mlf.py                  > ../results/log_check_mlf.txt 2>&1
time_it "$PY" exp_inequalities.py           > ../results/log_inequalities_stdout.txt 2>&1
time_it "$PY" exp_interval_certificate.py
time_it "$PY" exp_fpinn_scalar.py           > ../results/log_fpinn_scalar.txt 2>&1
time_it "$PY" exp_fpinn_spacetime.py        > ../results/log_fpinn_spacetime.txt 2>&1
time_it "$PY" make_report.py                > ../results/summary_stdout.txt 2>&1
