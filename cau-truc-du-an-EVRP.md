# Cấu Trúc Dự Án EVRP — SG-ALNS cho Electric Vehicle Routing Problem

> Dựa trên codebase SG-ALNS gốc (VRPTW), mở rộng cho EVRP với ràng buộc sạc pin xe điện.

---

## 1. Tổng Quan Kiến Trúc

### 1.1. Ánh xạ từ SG-ALNS (VRPTW) → EVRP

| Module gốc (VRPTW) | Module EVRP | Thay đổi chính |
|---|---|---|
| `core.py` — Numba kernels | `core.py` | **Thêm battery state, charging logic, energy consumption** |
| `instance.py` — Instance reader/generator | `instance.py` | **Thêm charging stations, battery capacity, energy rate** |
| `alns.py` — ALNS engine | `alns.py` | **Thêm station insertion/removal operators** |
| `env.py` — Segment-level MDP | `env.py` | **Thêm battery features vào state, charging actions** |
| `policy.py` — GNN + heads | `policy.py` | **Thêm node types (customer vs station), thêm action head** |
| `ppo.py` — PPO trainer | `ppo.py` | Giữ nguyên phần lớn, điều chỉnh reward |
| `methods.py` — Run methods | `methods.py` | Thêm EVRP-specific methods |
| `dqn.py` — BDQ agent | `dqn.py` | Giữ nguyên cấu trúc |

### 1.2. Cây thư mục đề xuất

```
C:\EVRP\
├── configs/
│   └── default.yaml              # Config mặc định cho EVRP
│
├── data/
│   ├── evrp_benchmark/           # Benchmark instances (Schneider et al., Keskin & Çatay)
│   │   ├── small/                # n ≤ 100
│   │   └── large/                # n > 100
│   ├── bks.csv                   # Best-known solutions
│   └── charging_stations/        # Dữ liệu trạm sạc
│
├── evrpalns/                     # Package chính (tương đương sgalns/)
│   ├── __init__.py
│   ├── core.py                   # ★ Numba kernels: battery, charging, energy
│   ├── instance.py               # ★ EVRP instance: customers + stations + battery
│   ├── alns.py                   # ★ ALNS engine với charging operators
│   ├── env.py                    # ★ Segment-level MDP cho EVRP
│   ├── policy.py                 # ★ GNN policy với battery/charging heads
│   ├── ppo.py                    # PPO trainer (mostly inherited)
│   ├── dqn.py                    # BDQ agent (mostly inherited)
│   └── methods.py                # Method runner
│
├── scripts/
│   ├── train.py                  # Huấn luyện policy
│   ├── evaluate.py               # Đánh giá trên benchmarks
│   ├── tune.py                   # Grid search tuned baselines
│   ├── probe_state.py            # Counterfactual analysis
│   └── paper/                    # Scripts tạo bảng/hình cho paper
│       ├── make_paper_tables.py
│       └── make_figures.py
│
├── tests/
│   ├── test_core.py              # Unit tests cho battery/charging kernels
│   ├── test_env.py               # Tests cho environment
│   └── test_instance.py          # Tests cho instance reader
│
├── results/                      # Kết quả training
├── logs/                         # Training logs
├── requirements.txt
├── README.md
└── run_all.sh                    # Script chạy toàn bộ thí nghiệm
```

---

## 2. Chi Tiết Từng Module

### 2.1. `core.py` — Numba Kernels (Thay đổi LỚN NHẤT)

**Gốc VRPTW:** Solution state = `(routes, rl, bt, fs, ld, rc, where)`

**EVRP mở rộng:** Thêm battery state tracking

```python
"""
Solution state cho EVRP:
    routes  int32[R, L]      nodes visited (customers + charging stations), 0-padded
    rl      int32[R]         number of nodes per route
    bt      float64[R, L+1]  start of service/charging per position
    fs      float64[R, L+1]  forward time slack
    ld      float64[R]       route cargo load
    rc      float64[R]       route distance
    where   int32[N_total]   route of each node (-1 if unrouted)
    ── MỚI CHO EVRP ──
    batt    float64[R, L+1]  battery level at each position (sau khi arrive)
    chrg    float64[R, L+1]  energy charged at each position (0 nếu không phải station)

Instance EVRP:
    d, dem, e, l, s, cap, adj, dmax   ← giữ nguyên từ VRPTW
    ── MỚI ──
    energy_rate   float64             energy consumption per unit distance (kWh/km)
    battery_cap   float64             maximum battery capacity (kWh)
    charge_rate   float64             charging rate (kWh/min) — hoặc per-station
    is_station    bool[N_total]       True nếu node là charging station
    station_ids   int32[S]            danh sách station node IDs
"""
```

**Các hàm cần thêm/sửa:**

| Hàm | Thay đổi |
|---|---|
| `rebuild()` | Tính `batt[r, p]` dọc route, check battery feasibility |
| `insert_at()` | Check battery feasibility khi chèn |
| `best_in_route()` | Thêm battery feasibility check (batt ≥ 0 tại mọi điểm) |
| `remove_cust()` | Cập nhật battery state sau khi xóa |
| **`insert_station()`** | **MỚI:** Chèn trạm sạc vào route |
| **`remove_station()`** | **MỚI:** Xóa trạm sạc khỏi route |
| **`battery_feasible()`** | **MỚI:** Kiểm tra route có khả thi về pin không |
| **`energy_consumed()`** | **MỚI:** Tính năng lượng tiêu thụ giữa 2 nodes |
| **`optimal_charge()`** | **MỚI:** Tính mức sạc tối ưu tại station |
| `node_dyn()` | Thêm battery features (SoC, distance to nearest station) |
| `fval()` | Thêm penalty cho violations hoặc thêm objective component |

**Logic battery trong `rebuild()`:**

```python
@njit(cache=True)
def rebuild(st, ins, r):
    """Recompute schedule, battery, forward slack, load and distance."""
    routes, rl, bt, fs, ld, rc, where, batt, chrg = st
    d, dem, e, l, s, cap, adj, dmax, erate, bcap, crate, is_sta = ins
    n = rl[r]
    if n == 0:
        batt[r, 0] = bcap  # Full battery at depot
        # ... reset khác
        return

    prev = 0
    current_batt = bcap  # Xuất phát từ depot với pin đầy
    for p in range(n):
        c = routes[r, p]
        # Energy consumed từ prev → c
        consumed = erate * d[prev, c]
        current_batt -= consumed
        batt[r, p] = current_batt

        # Nếu là charging station, sạc thêm
        if is_sta[c]:
            charge_amount = min(bcap - current_batt, chrg[r, p])
            current_batt += charge_amount

        prev = c

    # Energy to return to depot
    consumed_return = erate * d[prev, 0]
    batt[r, n] = current_batt - consumed_return
```

---

### 2.2. `instance.py` — EVRP Instance (Thay đổi TRUNG BÌNH)

```python
class EVRPInstance:
    """EVRP instance: customers + charging stations + electric vehicle specs."""

    def __init__(self, name, xy, demand, ready, due, service, cap,
                 battery_cap, energy_rate, charge_rate,
                 is_station, knn=10):
        # Kế thừa từ VRPTW Instance
        self.name = name
        self.xy = np.asarray(xy, float)
        self.n_customers = sum(~is_station[1:])  # Số khách hàng (trừ depot)
        self.n_stations = sum(is_station[1:])     # Số trạm sạc
        self.n = len(self.xy) - 1                 # Tổng nodes (trừ depot)

        # Battery specs
        self.battery_cap = float(battery_cap)     # kWh
        self.energy_rate = float(energy_rate)      # kWh per distance unit
        self.charge_rate = float(charge_rate)      # kWh per time unit
        self.is_station = np.asarray(is_station, bool)

        # ... distances, knn_edges, etc. giống VRPTW
        # Nhưng knn graph bao gồm cả customers và stations
```

**Instance generators:**

```python
def generate_evrp(n_cust, n_stations, kind, wide, rng, name=None):
    """Generate Solomon-like EVRP instance with charging stations."""
    # 1. Generate customer locations (giống VRPTW)
    # 2. Place charging stations (random hoặc clustering-based)
    # 3. Set battery_cap sao cho cần ít nhất 1 lần sạc
    # 4. Return EVRPInstance

def read_evrp_benchmark(path, knn=10):
    """Read standard EVRP benchmark format (Schneider et al. 2014)."""
    # Parse EVRP-specific format
```

---

### 2.3. `alns.py` — ALNS Engine (Thay đổi TRUNG BÌNH)

**Destroy operators mới cho EVRP:**

| Operator | Mô tả |
|---|---|
| `d_station_remove` | **MỚI:** Xóa trạm sạc khỏi route (giảm thời gian sạc) |
| `d_battery_worst` | **MỚI:** Xóa customers gây tiêu thụ pin cao nhất |
| `d_charge_cluster` | **MỚI:** Xóa cụm customers gần 1 trạm sạc |

**Repair operators mới:**

| Operator | Mô tả |
|---|---|
| `r_greedy_charge` | **MỚI:** Greedy insertion + tự chèn station khi cần |
| `r_regret_charge` | **MỚI:** Regret-k + station insertion |
| `r_station_opt` | **MỚI:** Tối ưu vị trí/mức sạc các stations trong route |

**Tổng operators:**

```python
# VRPTW gốc: N_D=6 destroy, N_R=3 repair → 18 cặp + RW = 19 actions cho a1
# EVRP đề xuất:
N_D = 9   # 6 gốc + 3 mới (station_remove, battery_worst, charge_cluster)
N_R = 5   # 3 gốc + 2 mới (greedy_charge, station_opt)
# → N_A1 = 9 * 5 + 1 = 46 actions cho a1
```

---

### 2.4. `env.py` — Segment-level MDP (Thay đổi LỚN)

**Action space mở rộng:**

```python
# VRPTW gốc: (a1, a2, a3) = (operator pair, destroy scale, temp)
# EVRP đề xuất: (a1, a2, a3, a4) hoặc giữ 3 nhưng mở rộng
#
# Option A: Thêm a4 cho charging strategy
#   a4 ∈ {0: full charge, 1: partial optimal, 2: min feasible, 3: adaptive}
#
# Option B: Giữ (a1, a2, a3) nhưng a1 bao gồm EVRP operators

# Đề xuất Option A:
Q_RATIOS = (0.05, 0.10, 0.20, 0.30, None)      # a2: destroy scale
TEMP_MULT = (0.3, 1.0, 3.0)                     # a3: temperature
CHARGE_STRATEGY = (0, 1, 2, 3)                   # a4: charging strategy
N_A1 = N_D * N_R + 1                             # operators + RW
N_A2 = len(Q_RATIOS)                             # 5
N_A3 = len(TEMP_MULT)                            # 3
N_A4 = len(CHARGE_STRATEGY)                       # 4 (MỚI)
```

**State features mở rộng:**

```python
# Node features (per customer/station):
#   6 static (giữ nguyên): xy, demand, time window, service time
#   ── MỚI ──
#   2 static EVRP: is_station flag, charge_rate (normalized)
#
#   6 dynamic (giữ nguyên): wait, slack, FTS, load ratio, position, routed
#   ── MỚI ──
#   4 dynamic EVRP:
#     - battery_level / battery_cap (SoC tại node)
#     - energy_to_depot / battery_cap (tỷ lệ pin cần để về depot)
#     - distance_to_nearest_station (normalized)
#     - charge_amount / battery_cap (lượng sạc tại station, 0 nếu customer)

NODE_DIM = 12 + 6  # = 18 (thay vì 12)
EDGE_DIM = 2       # giữ nguyên (distance, solution flag)
G_DIM = 6 + N_OPS + 3  # thêm: mean_battery, min_battery, n_stations_used
```

**Reward function:**

```python
# VRPTW gốc:
#   r_h = 100 * (1 - TD*_h / TD*_0) + λ * (NV*_{h-1} - NV*_h)
#
# EVRP đề xuất:
#   r_h = 100 * (1 - TD*_h / TD*_0)
#         + λ_nv * (NV*_{h-1} - NV*_h)
#         + λ_charge * (ChargeTime*_{h-1} - ChargeTime*_h) / ChargeTime*_0
#         + λ_battery * battery_feasibility_bonus
```

---

### 2.5. `policy.py` — Graph Neural Network (Thay đổi TRUNG BÌNH)

```python
class EVRPPolicy(nn.Module):
    """GNN policy cho EVRP: 3×GINE + 4 categorical heads."""

    def __init__(self, h=64, layers=3, encoder="gnn",
                 use_a1=True, use_a2=True, use_a3=True, use_a4=True,
                 expert=True, ctx=False, prior=True):
        super().__init__()
        # Encoder: giữ GINE layers nhưng NODE_DIM = 18
        self.inp = nn.Linear(NODE_DIM, h)  # 18 → 64
        self.convs = nn.ModuleList([GINE(h, EDGE_DIM) for _ in range(layers)])

        # Global MLP: G_DIM lớn hơn
        self.gmlp = nn.Sequential(
            nn.Linear(G_DIM + (CTX_DIM if ctx else 0), 64),
            nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )

        # Heads: 4 thay vì 3
        z = 2 * h + 64
        self.trunk = nn.Sequential(nn.Linear(z, 64), nn.ReLU())
        self.pi1 = nn.Linear(64, N_A1)   # operator pair (46)
        self.pi2 = nn.Linear(64, N_A2)   # destroy scale (5)
        self.pi3 = nn.Linear(64, N_A3)   # temperature (3)
        self.pi4 = nn.Linear(64, N_A4)   # charging strategy (4) ← MỚI
        self.v = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 1))
```

---

### 2.6. `configs/default.yaml`

```yaml
env:
  T: 2500
  K: 50
  sizes: [50, 100]
  red_iters: null
  p_main: 0.7
  use_a1: true
  use_a2: true
  use_a3: true
  use_a4: true              # MỚI: charging strategy
  dyn: true
  reward: td
  lam_nv: 5.0
  lam_charge: 1.0           # MỚI: weight cho charging time reduction
  # EVRP-specific
  battery_cap: 200.0        # kWh
  energy_rate: 1.0           # kWh per distance unit
  charge_rate: 3.33          # kWh per time unit
  n_stations_ratio: 0.2     # stations = 20% of customers

model:
  h: 64
  layers: 3
  encoder: gnn

ppo:
  n_envs: 8
  episodes: 2400
  lr: 3.0e-4
  gamma: 0.99
  lam: 0.95
  clip: 0.2
  epochs: 4
  minibatch: 256
  ent_start: 0.01
  ent_end: 0.001
  val_every: 5
  val_instances: 24
  val_size: 100
  torch_threads: 2
  curriculum: true
  curriculum_switch: 0.4

algo: ppo
seed: 0
```

---

## 3. Kế Hoạch Phát Triển

```mermaid
flowchart LR
    P1["Phase 1<br/>Instance & Core"]
    P2["Phase 2<br/>ALNS Operators"]
    P3["Phase 3<br/>RL Environment"]
    P4["Phase 4<br/>Training & Eval"]
    P5["Phase 5<br/>6 Controls"]

    P1 --> P2 --> P3 --> P4 --> P5

    P1 --- P1D["• EVRPInstance class<br/>• Battery tracking in core.py<br/>• rebuild() với energy<br/>• Benchmark reader<br/>• Instance generator<br/>• Unit tests"]

    P2 --- P2D["• Station insert/remove<br/>• Battery-aware feasibility<br/>• 3 destroy mới<br/>• 2 repair mới<br/>• Vehicle reduction + battery<br/>• Integration tests"]

    P3 --- P3D["• Battery node features<br/>• Action space (a4)<br/>• Reward with charging<br/>• VecEnv cho EVRP<br/>• Segment-level MDP"]

    P4 --- P4D["• PPO training<br/>• Baseline evaluation<br/>• Tuned static baselines<br/>• BDQ comparison<br/>• Solomon-like results"]

    P5 --- P5D["• Counterfactual tests<br/>• Seed replication (5 seeds)<br/>• Tuned baselines<br/>• Headroom search<br/>• Equal time comparison<br/>• Transfer (n, T)"]
```

### Timeline ước tính

| Phase | Thời gian | Deliverable |
|---|---|---|
| **Phase 1:** Instance & Core | 2-3 tuần | `core.py`, `instance.py` chạy được, unit tests pass |
| **Phase 2:** ALNS Operators | 2-3 tuần | ALNS baseline (RW, Uni) chạy được trên EVRP benchmarks |
| **Phase 3:** RL Environment | 1-2 tuần | `env.py`, `policy.py` chạy được, training loop hoạt động |
| **Phase 4:** Training & Eval | 2-3 tuần | Trained policies, evaluation results |
| **Phase 5:** 6 Controls | 2-3 tuần | Counterfactual, ablation, tuned baselines, statistical tests |

---

## 4. Khác Biệt Chính EVRP vs VRPTW

| Khía cạnh | VRPTW (SG-ALNS gốc) | EVRP (dự án này) |
|---|---|---|
| **Nodes** | Depot + customers | Depot + customers + **charging stations** |
| **Feasibility** | Capacity + time windows | Capacity + time windows + **battery ≥ 0** |
| **Quyết định route** | Thứ tự visit | Thứ tự visit + **khi nào/ở đâu/bao nhiêu sạc** |
| **Objective** | min NV → min TD | min NV → min TD (+ **min charging time**?) |
| **State space** | 12 node features | **18 node features** (thêm battery) |
| **Action space** | 285 actions (19×5×3) | **~690 actions** (46×5×3) hoặc ~2760 (46×5×3×4) |
| **Headroom** | ~0.23% (rất nhỏ) | **Có thể lớn hơn** (battery decisions dynamic) |
| **Collapse risk** | 17/20 policies collapsed | **Cần theo dõi** — battery state có thể prevent collapse |

---

## 5. Files Cần Tạo Đầu Tiên

Theo thứ tự ưu tiên:

1. **`evrpalns/instance.py`** — EVRP instance class, reader, generator
2. **`evrpalns/core.py`** — Battery-aware Numba kernels
3. **`tests/test_core.py`** — Unit tests cho battery logic
4. **`evrpalns/alns.py`** — Engine với charging-aware operators
5. **`tests/test_env.py`** — Integration tests
6. **`evrpalns/env.py`** — MDP với battery state/actions
7. **`evrpalns/policy.py`** — GNN với battery features
8. **`configs/default.yaml`** — Configuration
9. **`scripts/train.py`** — Training script
10. **`scripts/evaluate.py`** — Evaluation script
