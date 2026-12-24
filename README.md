# E-CARL: does reinforcement learning control ALNS for the E-VRPTW?

Code, data and results of a study on the electric vehicle routing problem with time windows (E-VRPTW), with full
recharging (FR) and partial recharging (PR).

The question: once the base solver is strong, does a learned controller (graph neural network + PPO, called E-CARL)
still have something to gain over a well-tuned fixed configuration of adaptive large neighbourhood search (ALNS)?
Before any training, the *headroom* of every control lever is measured on held-out seeds: the gap between an oracle
that picks the best setting per instance class or per search phase and the best fixed setting.

## Main results

Benchmark of Schneider et al. (2014), 56 instances with 100 customers, 5 run seeds, 5,000 iterations. Differences are
against ALNS-KC (roulette wheel, minimum recharging); negative is better. Distance is compared on instances with the
same modal fleet, and *p* values are Holm-corrected Wilcoxon tests over instances.

| Variant | Method | Total vehicles | Δ vehicles | Δ distance (%) | *p* (distance) |
|---|---|---:|---:|---:|---:|
| PR | ALNS-KC | 432.2 | – | – | – |
| PR | ALNS-RW, tuned | 431.8 | −0.4 | −0.15 | 0.110 |
| PR | Static configuration, tuned | 431.6 | −0.6 | −0.20 | 0.114 |
| PR | ALNS-OptC (SLACK recharging) | 432.0 | −0.2 | −0.33 | 0.001 |
| PR | Rule, tuned | 432.8 | +0.6 | −0.27 | 0.028 |
| PR | E-CARL, 3 training seeds (exploratory) | 431.9 | −0.3 | −0.26 | 0.001 |
| FR | ALNS-KC | 449.8 | – | – | – |
| FR | ALNS-RW, tuned (same setting as ALNS-KC) | 449.8 | 0.0 | 0.00 | 1.000 |
| FR | Static configuration, tuned | 449.8 | 0.0 | +0.43 | <0.001 |

- The target lever (recharging policy, PR) has a held-out headroom of 0.021 vehicles per instance, below the
  registered threshold of 0.1, so the protocol trains no controller. E-CARL was trained anyway as an exploratory check.
- E-CARL is statistically equivalent (TOST, margins 0.1 vehicle per instance and 0.5 % distance) to every tuned
  baseline in PR. Its greedy policy is an almost fixed configuration.
- In separate seeds, ALNS-KC reaches the best-known fleet on 43/56 (FR) and 47/56 (PR) instances.

## Layout

| Path | Content |
|---|---|
| `code/sgalnse/` | Solver and learning: Numba kernels (`core.py`), ALNS (`alns.py`), environment, policy network, PPO |
| `code/scripts/` | Tuning, training, evaluation, analysis, tables and figures |
| `code/tests/test_core.py` | Correctness tests: exact LP comparison, independent solution checker, local search and route reduction |
| `code/run_all.sh` | Whole experimental scenario, resumable |
| `code/results/` | Raw runs (`e1*.csv`, `e4*.csv`, `e10_*.csv`, `tune/`), summaries (`*.json`), trained policies (`models/xpr_s0`–`xpr_s2`) |
| `data/schneider/` | Benchmark instances |
| `data/bks_fr.csv`, `data/bks_pr.csv` | Best-known solutions; the source of every value is in `data/bks_sources.md` |
| `data/literature.csv` | Per-instance results of published methods |
| `data/gen_b*/` | Generated test instances by battery scale (0.8, 0.9, 1.0, 1.2) |

## Setup

Python 3.12. All commands are run from `code/`.

```bash
cd code
python -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash); on Linux and macOS: source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The first run compiles the Numba kernels and is slower.

## Usage

```bash
# correctness tests (several minutes)
python tests/test_core.py

# ALNS-KC and a trained policy on one benchmark instance
python scripts/evaluate.py --data ../data/schneider --pattern "c101_21*" --variants PR \
       --methods kc sg:xpr_s0=results/models/xpr_s0/last.pt --seeds 1 --out results_demo/demo.csv

# train a policy (about two hours on an Intel Core i5-12500H)
python scripts/train.py --name my_policy --set env.variant=1 seed=0

# tables and figures from the stored results (written to ../paper/)
python scripts/analyze_b.py
python scripts/analyze_x.py
python scripts/fig_compare.py
```

`bash run_all.sh` runs the whole scenario. It skips the steps already marked as done in `code/results/`; to start from
scratch, move that folder away first. The script stops before training until Gate 2 has been recorded.

## Notes

- Runs are reproducible on one machine with the same package versions. Results can differ between platforms.
- Some comments refer to `docs/`, to earlier solver versions (`results_prereg_v2_1`, `results_prereg_v3`) or to the
  branch `ecarl-a1`. These are internal and not part of this repository, so `scripts/analyze_h1.py` cannot be rerun
  here; its output is stored in `code/results/h1_summary.json`.
