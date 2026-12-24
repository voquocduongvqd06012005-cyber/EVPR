#!/usr/bin/env bash
# Whole scenario from a clean checkout (E0, E1 and everything after them are run by run_all.sh).
set -e
cd "$(dirname "$0")"
mkdir -p logs results
bash run_all.sh >> logs/run_all.log 2>&1
