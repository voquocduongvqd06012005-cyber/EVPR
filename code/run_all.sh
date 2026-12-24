#!/usr/bin/env bash
# Full experimental scenario of the E-VRPTW paper after E0/E1 (resumable: finished steps are skipped).
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe   # macOS/Linux | Windows
D=../data/schneider
mkdir -p logs results/tune results/models
step() { echo "[$(date '+%F %T')] $*"; }
once() { f=results/.$1.done; shift; [ -f $f ] && return 0; step "$*"; "$@" && touch $f; }

# ---------------------------------------------------------------- E0 correctness tests (log read by write_numbers.py)
once e0 bash -c "$PY tests/test_core.py > logs/test_core.log 2>&1"
# ---------------------------------------------------------------- E1 (run_e1.sh is resumable; analyze_e1 fixes the TD margin)
once e1 bash -c "bash run_e1.sh >> logs/e1.log 2>&1"
$PY scripts/analyze_e1.py > logs/analyze_e1.log 2>&1
# ---------------------------------------------------------------- E5r headroom of the reduction timing (review 10, H2)
once redsched_PR $PY scripts/tune.py redsched PR
# ---------------------------------------------------------------- E5 headroom + tuned baselines (before training)
for V in PR FR; do
  once head_$V      $PY scripts/tune.py head $V
  once static2_$V   $PY scripts/tune.py static2 $V
  once rw_$V        $PY scripts/tune.py rw $V
  if [ $V = PR ]; then once rule_$V $PY scripts/tune.py rule $V; fi     # N2 (a4 exists only under PR)
  once twophase_$V  $PY scripts/tune.py twophase $V
  once hsel_$V      $PY scripts/select_holdout.py $V
  once holdout_$V   $PY scripts/tune.py holdout $V
done
for S in 0.8 0.9 1.2; do once battery_$S $PY scripts/tune.py battery PR $S; done
once rejections $PY scripts/rejections.py
$PY scripts/analyze_tune.py > logs/analyze_tune.log 2>&1
STP=$(cat results/tune/tuned_static_PR.txt); STF=$(cat results/tune/tuned_static_FR.txt)
RWP=$(cat results/tune/tuned_rw_PR.txt);     RWF=$(cat results/tune/tuned_rw_FR.txt)
RUP=$(cat results/tune/tuned_rule_PR.txt)
step "gates and tuned baselines fixed: PR $STP $RWP $RUP | FR $STF $RWF"
# Gate 2 must be recorded before any policy is trained (preregistration): write the headroom after hold-out into
# gates.json and the paper, commit, tag gate2, then create this marker and run the script again. prereg-v3.1: the
# decision tree of review 10 (3.3) on gate 2 and E5r (results/tune/redsched_PR.json) fixes what is trained below.
if [ ! -f results/.gate2_recorded ]; then
  step "STOP before training: record gate 2 and E5r (decision tree), commit, tag gate2-v3.1, then: touch results/.gate2_recorded"
  exit 0
fi

# ---------------------------------------------------------------- gate-2 branch (decision tree of review 10, 3.3)
# Fixed by gate 2 (results/e5_summary.json) and E5r (results/tune/redsched_PR.json), recorded in docs/08 8.12 and
# tagged gate2-v3.1: A = gate 2 met, train E-CARL; A1 = gate 2 not met but E5r large, A1 as the main model (needs the
# a7 head of branch ecarl-a1); B = both small, the protocol trains no policy (outcome B, with H1 as the main result).
BRANCH=$($PY -c "import json; g = json.load(open('results/e5_summary.json'))['gate2']; r = json.load(open('results/tune/redsched_PR.json')); print('A' if g['outcome'] == 'A' else ('A1' if r['large'] else 'B'))")
step "gate-2 branch $BRANCH"
$PY scripts/analyze_h1.py > logs/analyze_h1.log 2>&1 || step "analyze_h1 failed (logs/analyze_h1.log)"   # H1, every branch
# Weak-solver evidence from the prereg-v2.1 round (decision of 17/12/2026, docs/08 8.12): its tuned baselines, H4 and
# its trained E-CARL, read from results_prereg_v2_1 (macros prefixed Basic). Every branch.
if [ -d results_prereg_v2_1 ]; then
  B_TAG=_v21 $PY scripts/analyze_b.py results_prereg_v2_1 > logs/analyze_b_v21.log 2>&1 \
    || step "analyze_b of v2.1 failed (logs/analyze_b_v21.log)"
  for V in PR FR; do
    X_VARIANT=$V X_TAG=_v21_$V $PY scripts/analyze_x.py results_prereg_v2_1 > logs/analyze_x_v21_$V.log 2>&1 \
      || step "analyze_x of v2.1 $V failed (logs/analyze_x_v21_$V.log)"
  done
fi
if [ "$BRANCH" = A1 ]; then step "branch A1 needs the a7 head of branch ecarl-a1 (not merged)"; exit 1; fi

# TRAIN_JOBS trainings run concurrently (each uses ppo.n_envs = 8 environment processes); the order is unchanged.
# Default 1 (review 08): two trainings x 8 environment processes exhaust 8 GB of RAM, swap and distort the timings.
# A training without DONE (killed midway) restarts from scratch, so that every model comes from one uninterrupted run.
TRAIN_JOBS=${TRAIN_JOBS:-1}
train() { name=$1; shift; [ -f results/models/$name/DONE ] && return 0; step "train $name";
          ( $PY -u scripts/train.py --name $name --set "$@" > logs/train_$name.log 2>&1 && touch results/models/$name/DONE ) &
          while [ "$(jobs -rp | wc -l)" -ge "$TRAIN_JOBS" ]; do sleep 30; done; }

if [ "$BRANCH" = B ]; then
  # Tiers of review 10 (3.4) that need no policy: E4 with the tuned baselines (benchmark, 5 seeds; H4 on the benchmark
  # through ALNS-OptC) and E10 with 2 seeds (H4 by battery scale). E2, E6, E7, E8, E9, N3 and the "when" map compare
  # a trained policy and are not run.
  once e4b_PR $PY scripts/evaluate.py --data $D --variants PR --methods kc $RWP $STP rwp:3-0 $RUP --out results/e4.csv
  once e4b_FR $PY scripts/evaluate.py --data $D --variants FR --methods kc $RWF $STF --out results/e4.csv
  for S in 0.8 0.9 1.0 1.2; do
    once gen_$S $PY scripts/write_gen.py $S
    once e10b_$S $PY scripts/evaluate.py --data ../data/gen_b$S --variants PR --methods kc $STP rwp:3-0 --seeds 2 --out results/e10_$S.csv
  done
  $PY scripts/analyze_b.py > logs/analyze_b.log 2>&1 || step "analyze_b failed (logs/analyze_b.log)"
  { $PY scripts/write_numbers.py && $PY scripts/make_figures.py; } || step "numbers or figures failed"
  step "outcome B analyses done"
  # Exploratory, outside the protocol (docs/08 8.12, decision of 17/12/2026): E-CARL trained with the preregistered
  # recipe although gate 2 was not met, PR only, training seeds 0-2 (models xpr_s*). Benchmark runs in results/e4x.csv
  # (default 8 workers, so that run times compare with E4); marginal shuffles of a4 and a5 in results/e4xs.csv
  # (16 workers; their run times are not used).
  for s in 0 1 2; do train xpr_s$s seed=$s env.variant=1; done
  wait
  for s in 0 1 2; do [ -f results/models/xpr_s$s/DONE ] || { step "training failed: xpr_s$s (see logs/train_xpr_s$s.log)"; exit 1; }; done
  SGX=""; SHX=""
  for s in 0 1 2; do SGX="$SGX sg:xpr_s$s=results/models/xpr_s$s/last.pt"
                     SHX="$SHX shuf:xpr_s$s:3=results/models/xpr_s$s/last.pt shuf:xpr_s$s:4=results/models/xpr_s$s/last.pt"; done
  once e4x_PR $PY scripts/evaluate.py --data $D --variants PR --methods $SGX --out results/e4x.csv
  for s in 0 1 2; do once margx_$s $PY scripts/marginals.py results/e4x.csv xpr_s$s; done
  once e4xs_PR $PY scripts/evaluate.py --data $D --variants PR --methods $SHX --workers 16 --out results/e4xs.csv
  $PY scripts/analyze_x.py > logs/analyze_x.log 2>&1 || step "analyze_x failed (logs/analyze_x.log)"
  # Table of both solvers (basic = prereg-v2.1, final = prereg-v3.1) -> ../paper/generated/tab_solvers.tex
  $PY scripts/tab_solvers.py > logs/tab_solvers.log 2>&1 || step "tab_solvers failed (logs/tab_solvers.log)"
  step ALL_DONE
  exit 0
fi

# ---------------------------------------------------------------- training
for s in 0 1 2 3 4; do train pr_s$s seed=$s env.variant=1; train fr_s$s seed=$s env.variant=0; done
train pr_s0_noplacebo seed=0 env.variant=1 model.placebo=false     # check that the placebo head does not alter training
A=$(echo $STP | cut -d: -f2 | tr '-' ' '); set -- $A
train pr_chgonly seed=0 env.variant=1 'env.use_heads=[false,false,false,true,true]' "env.fix={0: $1, 1: $2, 2: $3}"
train pr_noenergy seed=0 env.variant=1 env.energy=false
train pr_neutral  seed=0 env.variant=1 model.prior=false
train pr_g099     seed=0 env.variant=1 ppo.gamma=0.99
train pr_lam5     seed=0 env.variant=1 env.lam_nv=5.0      # reward of prereg-v1 (not lexicographic), N1 ablation
train pr_K25      seed=0 env.variant=1 env.K=25
train pr_K100     seed=0 env.variant=1 env.K=100
train pr_b08      seed=0 env.variant=1 env.battery_scale=0.8
train pr_loco     seed=0 env.variant=1 "env.classes=[R1, C1, C2, RC1, RC2]"
wait
for m in results/models/*/; do [ -f "$m/DONE" ] || { step "training failed: $m (see logs/train_*.log)"; exit 1; }; done

# ---------------------------------------------------------------- N3 distilled trees (tuning instances only)
for s in 0 1 2 3 4; do once distill_pr$s $PY scripts/distill.py results/models/pr_s$s; once distill_fr$s $PY scripts/distill.py results/models/fr_s$s; done

# ---------------------------------------------------------------- E4 main comparison (with E-CARL-Rule and the trees)
SGP=""; SGF=""; TRP=""; TRF=""
for s in 0 1 2 3 4; do SGP="$SGP sg:pr_s$s=results/models/pr_s$s/last.pt"; SGF="$SGF sg:fr_s$s=results/models/fr_s$s/last.pt"
                       TRP="$TRP tree:pr_s$s=results/models/pr_s$s/tree.json"; TRF="$TRF tree:fr_s$s=results/models/fr_s$s/tree.json"; done
once e4_PR $PY scripts/evaluate.py --data $D --variants PR --methods kc $RWP $STP rwp:3-0 $RUP $SGP $TRP --out results/e4.csv
once e4_FR $PY scripts/evaluate.py --data $D --variants FR --methods kc $RWF $STF $SGF $TRF --out results/e4.csv
for s in 0 1 2 3 4; do once marg_pr$s $PY scripts/marginals.py results/e4.csv pr_s$s; once marg_fr$s $PY scripts/marginals.py results/e4.csv fr_s$s; done
SHP=""; SHF=""
for s in 0 1 2 3 4; do SHP="$SHP shuf:pr_s$s:3=results/models/pr_s$s/last.pt shuf:pr_s$s:4=results/models/pr_s$s/last.pt";
                       SHF="$SHF shuf:fr_s$s:4=results/models/fr_s$s/last.pt"; done
once e4s_PR $PY scripts/evaluate.py --data $D --variants PR --methods $SHP --out results/e4.csv
once e4s_FR $PY scripts/evaluate.py --data $D --variants FR --methods $SHF --out results/e4.csv
ABL=""
for m in pr_chgonly pr_noenergy pr_neutral pr_g099 pr_lam5 pr_K25 pr_K100 pr_b08 pr_loco; do ABL="$ABL sg:$m=results/models/$m/last.pt"; done
once e9 $PY scripts/evaluate.py --data $D --variants PR --methods $ABL --out results/e9.csv

# ---------------------------------------------------------------- E2 / E8 probes
M=""
for s in 0 1 2 3 4; do M="$M pr_s$s=results/models/pr_s$s/last.pt:PR fr_s$s=results/models/fr_s$s/last.pt:FR"; done
for m in pr_chgonly pr_noenergy pr_neutral pr_g099; do M="$M $m=results/models/$m/last.pt:PR"; done
once probe $PY scripts/probe.py --models $M --out results/probe.csv --features

# ---------------------------------------------------------------- E6 equal time (limit = mean time of E-CARL seed 0)
once e6_PR $PY scripts/evaluate.py --data $D --variants PR --methods kc $RWP $STP rwp:3-0 --time-from results/e4.csv:sg:pr_s0 --out results/e6.csv
once e6_FR $PY scripts/evaluate.py --data $D --variants FR --methods kc $RWF $STF --time-from results/e4.csv:sg:fr_s0 --out results/e6.csv

# ---------------------------------------------------------------- E7 budgets
once e7 $PY scripts/evaluate.py --data $D --variants PR --methods kc $STP rwp:3-0 sg:pr_s0=results/models/pr_s0/last.pt --T 1000 2500 10000 20000 --seeds 3 --out results/e7.csv

# ---------------------------------------------------------------- E10 battery tightness on generated test instances
for S in 0.8 0.9 1.0 1.2; do
  once gen_$S $PY scripts/write_gen.py $S
  once e10_$S $PY scripts/evaluate.py --data ../data/gen_b$S --variants PR --methods kc $STP rwp:3-0 sg:pr_s0=results/models/pr_s0/last.pt sg:pr_b08=results/models/pr_b08/last.pt --seeds 3 --out results/e10_$S.csv
done
# ---------------------------------------------------------------- N4 "when" map, numbers and figures of the paper
$PY scripts/when_map.py > logs/when_map.log 2>&1
$PY scripts/analyze_main.py && $PY scripts/write_numbers.py && $PY scripts/make_figures.py
step ALL_DONE
