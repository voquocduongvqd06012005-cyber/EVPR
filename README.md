# Headroom Analysis of Reinforcement Learning Control for ALNS in Electric Vehicle Routing

Code, data and raw results of the paper.

Adaptive large neighbourhood search (ALNS) for the electric vehicle routing problem with time windows (E-VRPTW) can be
controlled by a learned policy. Before training one, this study measures how much any controller could gain: the
*headroom* of a control lever is the gap, on held-out seeds, between an oracle that picks the best setting per instance
class or per search phase and the best fixed setting. The same measurement is repeated on three versions of the solver,
and policies trained with a graph neural network and PPO (E-CARL) check the outcome. Both recharging variants are
covered: full (FR) and partial (PR).

## Main results

Benchmark of Schneider et al. (2014), 56 instances with 100 customers, 5 run seeds, 5,000 iterations. Differences are
against ALNS-KC (roulette wheel, minimum recharging); negative is better. Distance is compared on the instances with the
same modal fleet, and the *p* values are Holm-corrected Wilcoxon tests over the instances.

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

- The target lever (recharging policy, PR) has a held-out headroom of 0.021 vehicles per instance, below the registered
  threshold of 0.1. The protocol therefore prescribed no training; three policies were trained as an exploratory check.
- These policies are statistically equivalent (margins: 0.1 vehicle per instance, 0.5 % distance) to every tuned
  baseline, and each of them is an almost fixed configuration.
- On separate seeds, ALNS-KC reaches the best-known fleet on 43/56 (FR) and 47/56 (PR) instances.

## Contents

| Path | Content |
|---|---|
| `code/ecarl/` | Solver (Numba kernels in `core.py`, ALNS in `alns.py`), environment, policy network, PPO |
| `code/scripts/` | Tuning, training, evaluation, analyses, solution check, figures |
| `code/tests/` | Correctness tests: exact comparison with linear programs, solution checker, local search, route removal |
| `code/run_all.sh` | All experiments in the order of the protocol, resumable |
| `code/results/` | Raw runs of the final solver (v3.1), summaries, the three trained policies |
| `code/results_v2_1/`, `code/results_v3/` | Runs of the two earlier solver versions used in the paper |
| `data/schneider/` | Benchmark instances |
| `data/bks_fr.csv`, `data/bks_pr.csv` | Best-known solutions; `data/bks_sources.md` gives the source of every value |
| `data/literature.csv` | Per-instance results of published methods |
| `data/gen_b*/` | Generated test instances by battery scale (0.8, 0.9, 1.0, 1.2) |

Where the results of the paper come from (scripts in `code/scripts/`, files in `code/results/`):

| Paper | Scripts | Files |
|---|---|---|
| Sect. 5.1, base solver (Gate 1) | `evaluate.py`, `analyze_e1.py`, `compare_bks.py` | `e1*.csv`, `gates.json`, `lit_e1.*` |
| Fig. 2, where the fleet is decided | `evaluate.py`, `paper_figures.py` | `e4.csv` |
| Table 2, headroom per lever (Gate 2) | `tune.py`, `select_holdout.py`, `analyze_tune.py` | `tune/`, `e5_summary.json` |
| Fig. 3, headroom across solver versions | `analyze_h1.py`, `paper_figures.py` | `h1_summary.json`, `results_v2_1/`, `results_v3/` |
| Table 3, benchmark comparison | `evaluate.py`, `analyze_b.py`, `analyze_x.py` | `e4.csv`, `e4x.csv`, `b_summary.json`, `x_summary.json` |
| Sect. 5.5, recharging rule by battery scale | `tune.py`, `write_gen.py`, `analyze_b.py` | `tune/battery_*.csv`, `e10_*.csv` |
| Sect. 5.5, levers drawn at random | `marginals.py`, `evaluate.py`, `analyze_x.py` | `e4xs.csv` |
| Check of all 3,864 solutions | `check_lp.py` | `e1.csv`, `e1_long.csv`, `e4.csv`, `e4x.csv` |

Methods in the CSV files: `kc` = ALNS-KC, `rwt:…` = tuned ALNS-RW, `static:…` = tuned static configuration, `rwp:3-0` =
ALNS-OptC, `rule:…` = tuned rule, `sg:…` = E-CARL policy, `shuf:…` = the same policy with one lever drawn at random from
its own action distribution. The full list is in `code/ecarl/methods.py`.

## Setup

Python 3.12 (the experiments ran on Windows 11 with an Intel Core i5-12500H). All commands are run from `code/`.

```bash
cd code
python -m venv .venv
source .venv/Scripts/activate        # Windows, Git Bash; on Linux: source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Usage

```bash
# correctness tests (several minutes)
python tests/test_core.py

# ALNS-KC and a trained policy on one benchmark instance (the first run compiles the solver and is slower)
python scripts/evaluate.py --data ../data/schneider --pattern "c101_21*" --variants PR \
       --methods kc sg:xpr_s0=results/models/xpr_s0/last.pt --seeds 1 --out results_demo/demo.csv

# train a policy (about two hours)
python scripts/train.py --name my_policy --set env.variant=1 seed=0

# check every stored solution with a linear program per route, independently of the solver
python scripts/check_lp.py

# figures 2 and 3 of the paper, written to results/figures/
python scripts/paper_figures.py

# all analyses, from the stored runs
bash run_all.sh
```

`run_all.sh` skips the experiments already stored in `code/results/` and repeats only the analyses (under a minute). To
repeat the experiments as well, move that folder away first: about 265 core hours, plus the three trainings. The script
then stops before training until the outcome of Gate 2 has been recorded.

## Notes

- With the same package versions, runs are reproducible on one machine; results can differ between platforms.
- The column `git_hash` of the result files refers to commits of the development repository, which is not public.
- `results_v2_1/e4.csv` holds the partial-recharging runs quoted in the paper, without the routes, to save space.
- The options that reproduce the earlier solver versions are given in the docstring of `code/ecarl/alns.py`.

## Licence

The code, the generated instances and the raw runs are released under the MIT licence (`LICENSE`). Two parts of `data/`
belong to others and are not covered by it:

- `data/schneider/`: the E-VRPTW instances of Schneider, Stenger and Goeke (2014), published by D. Goeke under
  CC BY-NC 3.0, [doi:10.17632/h3mrm5dhxw.1](https://doi.org/10.17632/h3mrm5dhxw.1);
- `data/bks_*.csv` and `data/literature.csv`: values reported in the papers listed in `data/bks_sources.md`.
