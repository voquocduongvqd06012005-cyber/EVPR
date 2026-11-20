# Spatial Graph-Driven ALNS for EVRPTW (SG-ALNS-E)

An optimized, high-performance metaheuristic and reinforcement learning framework for the **Electric Vehicle Routing Problem with Time Windows and Recharging Stations (EVRPTW)**.

The framework features:
- **Numba C-speed ALNS Core:** Ultra-fast route evaluation ($< 5\mu s$), exact battery feasibility verification, and dynamic forward slack calculation.
- **Lexicographic Fleet Optimization:** Strict hierarchical minimization prioritizing fleet size ($NV$) first, followed by total distance ($TD$), using station-assisted route elimination and intra-route 2-opt.
- **Multi-Head Spatial Graph RL:** Deep Reinforcement Learning (PPO/BDQ) policy over Graph Neural Networks (GNN) dynamically selecting destroy/repair operators, charging policies, and station selection rules.
- **Full Benchmark Suite:** Ready-to-use 56 Schneider et al. (2014) benchmark instances and world-record Best-Known Solutions (BKS).

---

## 🚀 Quick Start

### 1. Installation

Works on **Linux**, **macOS**, and **Windows**:

```bash
git clone https://github.com/voquocduongvqd06012005-cyber/EVPR.git
cd EVPR

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### 2. Verify with Unit Tests

Run the complete test suite:

```bash
pytest tests/
```

### 3. Run Benchmark Comparison vs BKS

Evaluate the 6 representative Schneider benchmark classes against world-record BKS:

```bash
python scripts/quick_benchmark.py
```

Sample output:
```text
Instance   | Our NV | BKS NV | Gap NV | Our TD     | BKS TD     | Gap TD % | Time (s) | Feasible
------------------------------------------------------------------------------------------
C101_21    | 10     | 10     | 0      | 862.31     | 828.94     | 4.03     | 2.26     | True
C201_21    | 4      | 3      | 1      | 663.43     | 591.56     | 12.15    | 3.15     | True
R101_21    | 23     | 19     | 4      | 1818.38    | 1650.80    | 10.15    | 2.68     | True
R201_21    | 5      | 4      | 1      | 1414.80    | 1253.23    | 12.89    | 3.03     | True
RC101_21   | 19     | 14     | 5      | 1873.07    | 1696.94    | 10.38    | 2.59     | True
RC201_21   | 7      | 4      | 3      | 1504.35    | 1406.91    | 6.93     | 4.15     | True
```

---

## 📂 Project Structure

```text
EVRPTW/
├── evrpalns/                # Core Python package
│   ├── alns.py              # ALNS Engine, route elimination, and baseline runners
│   ├── core.py              # Compiled Numba JIT kernels for state and operators
│   ├── env.py               # Gymnasium-compliant RL environments (SegmentEnv, VecEnv)
│   ├── policy.py            # Graph Neural Network (GNN) actor-critic policy
│   ├── ppo.py               # PPO training algorithm
│   ├── dqn.py               # Branching DQN (BDQ) algorithm
│   ├── instance.py          # EVRP file parser and mathematical solution verifier
│   └── methods.py           # Evaluation method dispatchers
├── data/
│   ├── evrp_benchmark/      # 56 Schneider et al. (2014) benchmark instances
│   └── bks.csv              # Schneider et al. Best-Known Solutions (BKS)
├── scripts/
│   ├── quick_benchmark.py   # Quick verification script comparing with BKS
│   ├── evaluate.py          # Multiprocessing benchmark evaluator
│   ├── train.py             # RL policy training script
│   └── tune.py              # Offline hyperparameter tuner
├── tests/                   # Automated unit test suite
│   ├── test_core.py         # Numba kernel correctness tests
│   ├── test_instance.py     # Instance parser and validator tests
│   ├── test_env.py          # RL environment step & reset tests
│   └── test_policy.py       # GNN policy and gradient flow tests
├── pyproject.toml           # PEP 518 standard build specification
├── setup.py                 # Setuptools packaging file
└── requirements.txt         # Package dependencies
```

---

## 🔬 Benchmark Methodology

All evaluations follow the standard Schneider et al. (2014) EVRPTW benchmark protocol:
- **Hierarchical Objective:** Minimum fleet size ($NV$) primary, minimum total distance ($TD$) secondary.
- **Feasibility Verification:** 100% strict adherence to vehicle capacity, battery discharge/recharge dynamics, and service time windows checked via [check_solution](file:///C:/EVRPTW/evrpalns/instance.py).

---

## 📄 License
MIT License.
