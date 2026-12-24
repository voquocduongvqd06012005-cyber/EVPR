#!/usr/bin/env bash
# E1: validation of ALNS-KC against BKS (FR, PR), A/A test with disjoint seeds, long-budget run.
# prereg-v3.1 (docs/08 8.12, review 10 3.1): seeds 10-14 (A/A 15-19, long run 10-11), never used to choose the solver;
# seeds 0-4 served to choose the prereg-v3 settings on these benchmark instances.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe   # macOS/Linux | Windows
D=../data/schneider
mkdir -p logs results
$PY scripts/evaluate.py --data $D --methods kc --T 5000 --seeds 5 --seed-offset 10 --out results/e1.csv
$PY scripts/evaluate.py --data $D --methods kc --T 5000 --seeds 5 --seed-offset 15 --out results/e1_aa.csv
$PY scripts/evaluate.py --data $D --methods kc --T 25000 --seeds 2 --seed-offset 10 --out results/e1_long.csv
echo E1_DONE
