#!/usr/bin/env bash
# Gate 1: ALNS-KC on the benchmark (FR and PR), compared with the best-known solutions; the same runs with other seeds
# (A/A test); and runs with 25,000 iterations. The seeds 10-14 (A/A: 15-19, long runs: 10-11) were never used to choose
# the solver, whose settings were chosen with the seeds 0-4 on these instances. Resumable: stored runs are skipped.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe   # macOS/Linux | Windows
D=../data/schneider
mkdir -p logs results
$PY scripts/evaluate.py --data $D --methods kc --T 5000 --seeds 5 --seed-offset 10 --out results/e1.csv
$PY scripts/evaluate.py --data $D --methods kc --T 5000 --seeds 5 --seed-offset 15 --out results/e1_aa.csv
$PY scripts/evaluate.py --data $D --methods kc --T 25000 --seeds 2 --seed-offset 10 --out results/e1_long.csv
