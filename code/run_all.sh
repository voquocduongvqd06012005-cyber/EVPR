#!/usr/bin/env bash
# All experiments of the paper, in the order of the protocol. A finished step leaves a marker results/.<step>.done and is
# skipped from then on, so the script can be stopped and started again. With the published results/ only the analyses
# run; to repeat the experiments, move results/ away first. The output of every step is kept in logs/.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe   # macOS/Linux | Windows
D=../data/schneider
mkdir -p logs results/tune results/models
step() { echo "[$(date '+%F %T')] $*"; }
once() { f=results/.$1.done; shift; [ -f $f ] && return 0; step "$*"; "$@" && touch $f; }
analyse() { step "$1"; "${@:2}" > logs/$1.log 2>&1; }                  # analyses are quick and always repeated

# ---------------------------------------------------------------- correctness tests; Gate 1: the base solver (Sect. 5.1)
once e0 bash -c "$PY tests/test_core.py > logs/test_core.log 2>&1"
once e1 bash -c "bash run_e1.sh >> logs/e1.log 2>&1"
analyse analyze_e1 $PY scripts/analyze_e1.py                           # also fixes the distance margin
analyse compare_bks $PY scripts/compare_bks.py --name lit_e1 --runs "results/e1.csv:kc=ALNS-KC (ours)" \
        "results/e1_long.csv:kc=ALNS-KC, 25k iterations (ours)"

# ---------------------------------------------------------------- headroom and tuned baselines, generated instances
once redsched_PR $PY scripts/tune.py redsched PR
for V in PR FR; do
  once head_$V      $PY scripts/tune.py head $V
  once static2_$V   $PY scripts/tune.py static2 $V
  once rw_$V        $PY scripts/tune.py rw $V
  if [ $V = PR ]; then once rule_$V $PY scripts/tune.py rule $V; fi    # the recharging lever exists only under PR
  once twophase_$V  $PY scripts/tune.py twophase $V
  once hsel_$V      $PY scripts/select_holdout.py $V
  once holdout_$V   $PY scripts/tune.py holdout $V
done
for S in 0.8 0.9 1.2; do once battery_$S $PY scripts/tune.py battery PR $S; done
once rejections $PY scripts/rejections.py
analyse analyze_tune $PY scripts/analyze_tune.py
analyse analyze_h1 $PY scripts/analyze_h1.py                           # against the earlier solvers, results_v*/
STP=$(cat results/tune/tuned_static_PR.txt); STF=$(cat results/tune/tuned_static_FR.txt)
RWP=$(cat results/tune/tuned_rw_PR.txt);     RWF=$(cat results/tune/tuned_rw_FR.txt)
RUP=$(cat results/tune/tuned_rule_PR.txt)
step "tuned baselines: PR $STP $RWP $RUP | FR $STF $RWF"

# ---------------------------------------------------------------- Gate 2: recorded before any policy is trained
if [ ! -f results/.gate2_recorded ]; then
  step "STOP: record the outcome of Gate 2 (results/e5_summary.json), then touch results/.gate2_recorded and start again"
  exit 0
fi

# ---------------------------------------------------------------- benchmark comparison of the tuned baselines (Table 3)
once e4b_PR $PY scripts/evaluate.py --data $D --variants PR --methods kc $RWP $STP rwp:3-0 $RUP --out results/e4.csv
once e4b_FR $PY scripts/evaluate.py --data $D --variants FR --methods kc $RWF $STF --out results/e4.csv
for S in 0.8 0.9 1.0 1.2; do                                           # generated test instances by battery scale
  once gen_$S $PY scripts/write_gen.py $S
  once e10b_$S $PY scripts/evaluate.py --data ../data/gen_b$S --variants PR --methods kc $STP rwp:3-0 --seeds 2 \
       --out results/e10_$S.csv
done
analyse analyze_b $PY scripts/analyze_b.py

# ---------------------------------------------------------------- exploratory policies (Table 3, Sect. 5.5)
# Gate 2 was not passed, so the protocol prescribed no training; three policies were trained to check that outcome.
# A training without DONE (stopped midway) starts from scratch, so that every policy comes from one uninterrupted run.
train() { [ -f results/models/$1/DONE ] && return 0; step "train $1"
          $PY -u scripts/train.py --name $1 --set "${@:2}" > logs/train_$1.log 2>&1 && touch results/models/$1/DONE; }
POL=""; SHUF=""
for s in 0 1 2; do
  train xpr_s$s seed=$s env.variant=1
  M=results/models/xpr_s$s/last.pt; POL="$POL sg:xpr_s$s=$M"; SHUF="$SHUF shuf:xpr_s$s:3=$M shuf:xpr_s$s:4=$M"
done
once e4x_PR $PY scripts/evaluate.py --data $D --variants PR --methods $POL --out results/e4x.csv
for s in 0 1 2; do once margx_$s $PY scripts/marginals.py results/e4x.csv xpr_s$s; done
once e4xs_PR $PY scripts/evaluate.py --data $D --variants PR --methods $SHUF --workers 16 --out results/e4xs.csv
analyse analyze_x $PY scripts/analyze_x.py
analyse analyze_x_v2_1 $PY scripts/analyze_x.py results_v2_1           # the policies trained on the solver v2.1

# ---------------------------------------------------------------- independent check of the solutions; figures 2 and 3
analyse check_lp $PY scripts/check_lp.py
analyse paper_figures $PY scripts/paper_figures.py
step ALL_DONE
