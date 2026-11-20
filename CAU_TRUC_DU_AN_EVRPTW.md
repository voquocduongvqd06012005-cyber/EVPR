# KIẾN TRÚC TỔNG THỂ DỰ ÁN EVRPTW (SG-ALNS FOR EVRPTW)

> **Dự án:** Electric Vehicle Routing Problem with Time Windows (EVRPTW)  
> **Phương pháp cốt lõi:** Spatial-Guided Adaptive Large Neighborhood Search (SG-ALNS) kết hợp Học tăng cường sâu (Deep Reinforcement Learning - PPO/GNN)  
> **Mục tiêu:** Tối ưu hóa thứ bậc: Giảm thiểu số lượng xe điện (NV - Number of Vehicles) $\rightarrow$ Giảm thiểu tổng quãng đường di chuyển (TD - Total Distance) và thời gian sạc pin (Charging Time).

---

## 1. TỔNG QUAN HỆ THỐNG & LUỒNG DỮ LIỆU

### 1.1. Sơ đồ kiến trúc phân tầng (Layered Architecture)

Hệ thống được thiết kế theo 4 tầng độc lập nhưng gắn kết chặt chẽ:

```mermaid
flowchart TD
    subgraph DataLayer["1. Data & Instance Layer"]
        BKS["Benchmark Datasets<br/>(Schneider 2014, Keskin 2016)"]
        GEN["Instance Generator<br/>(Solomon Clustered/Random/Mixed)"]
        INST["Instance Object<br/>(xy, dem, tw, battery, stations)"]
    end

    subgraph CoreLayer["2. High-Performance Core (Numba njit)"]
        STATE["Solution State (9-tuple)<br/>routes, rl, bt, fs, ld, rc, where, batt, mbf"]
        KERNELS["Core Kernels<br/>rebuild(), best_in_route(), insert_at(), fix_stations()"]
        OPERATORS["ALNS Operators (Portfolio)<br/>Destroy (N_D) & Repair (N_R)"]
        SA["Simulated Annealing Acceptance<br/>Temperature cooling schedule"]
    end

    subgraph RLLayer["3. Reinforcement Learning & MDP Layer"]
        ENV["EVRP Segment-level VecEnv<br/>Step = K iterations of ALNS"]
        FEAT["Feature Extractor<br/>Node (18-d), Edge (2-d), Global Features"]
        POLICY["GNN Policy (GINEConv + Multi-Head)<br/>a1: Operator, a2: Destroy scale,<br/>a3: Temperature, a4: Charging Strategy"]
        PPO["PPO Trainer & BDQ Agent<br/>GAE, Clipped Surrogate, Rollout Buffer"]
    end

    subgraph AppLayer["4. Execution, Scripts & Evaluation"]
        TRAIN["scripts/train.py"]
        EVAL["scripts/evaluate.py"]
        BENCH["scripts/run_benchmarks.py"]
        PAPER["scripts/paper/ (Tables, Plots)"]
    end

    BKS --> INST
    GEN --> INST
    INST --> STATE
    STATE --> KERNELS
    KERNELS --> OPERATORS
    OPERATORS --> SA
    SA --> ENV
    ENV --> FEAT
    FEAT --> POLICY
    POLICY --> PPO
    PPO --> TRAIN
    POLICY --> EVAL
    SA --> EVAL
```

---

## 2. CÂY THƯ MỤC CHUẨN CỦA DỰ ÁN

```text
C:\EVRP\
├── configs/                            # Cấu hình thực nghiệm (YAML)
│   ├── default.yaml                    # Tham số mặc định (môi trường, ALNS, PPO)
│   ├── ppo_evrp.yaml                   # Cấu hình huấn luyện PPO chuyên sâu
│   └── eval_benchmarks.yaml            # Cấu hình đánh giá trên tập benchmark chuẩn
│
├── data/                               # Dữ liệu bài toán
│   ├── evrp_benchmark/                 # Bộ benchmark kinh điển (Schneider et al. 2014)
│   │   ├── c101_21.txt ...             # Clustered customers & stations
│   │   ├── r101_21.txt ...             # Random customers & stations
│   │   └── rc101_21.txt ...            # Mixed customers & stations
│   ├── bks.csv                         # Best Known Solutions (BKS) cập nhật
│   └── generated/                      # Instance sinh ngẫu nhiên dùng cho training
│
├── evrpalns/                           # Thư viện lõi Python (Core Package)
│   ├── __init__.py                     # Package init
│   ├── instance.py                     # Quản lý Instance: Reader, Generator, Validator
│   ├── core.py                         # Numba JIT kernels: Quản lý pin, thời gian, toán tử
│   ├── alns.py                         # ALNS Engine: Vòng lặp giải, Simulated Annealing
│   ├── env.py                          # MDP Environment: Segment-level Gym Env & Vectorized Env
│   ├── policy.py                       # PyTorch GNN Architecture (GINE Conv + 4 Decision Heads)
│   ├── ppo.py                          # Thuật toán PPO (Actor-Critic, GAE, Rollout Buffer)
│   ├── dqn.py                          # Thuật toán Branching DQN (BDQ baseline đối sánh)
│   └── methods.py                      # Bộ điều phối thực thi các phương pháp (Uni, RW, PPO, BDQ)
│
├── scripts/                            # Scripts dòng lệnh phục vụ nghiên cứu & thực nghiệm
│   ├── train.py                        # Huấn luyện mô hình PPO với ALNS
│   ├── evaluate.py                     # Đánh giá mô hình đã huấn luyện so với BKS và ALNS truyền thống
│   ├── tune.py                         # Grid-search / Bayesian Optimization siêu tham số ALNS
│   ├── probe_state.py                  # Phân tích Counterfactual & Feature Attribution
│   ├── download_benchmarks.py          # Script tải và chuẩn hóa bộ Schneider (2014)
│   └── paper/                          # Tạo biểu đồ và bảng kết quả cho báo cáo / bài báo khoa học
│       ├── make_tables.py
│       └── make_figures.py
│
├── tests/                              # Bộ kiểm thử tự động (Unit Tests & Integration Tests)
│   ├── __init__.py
│   ├── test_instance.py                # Test I/O, tạo instance, kiểm tra tính hợp lệ
│   ├── test_core.py                    # Test Numba kernels: pin, forward slack, trạm sạc
│   ├── test_operators.py               # Test toàn bộ các toán tử Destroy & Repair
│   ├── test_env.py                     # Test Gymnasium environment, step(), observation
│   └── test_policy.py                  # Test GNN forward, shapes, gradient flow
│
├── results/                            # Thư mục lưu checkpoint, tensorboard logs, kết quả chạy
├── requirements.txt                    # Thư viện phụ thuộc của dự án
├── README.md                           # Giới thiệu dự án & Hướng dẫn cài đặt / chạy
├── cau-truc-du-an-EVRP.md              # Tài liệu kiến trúc sơ bộ ban đầu
├── CAU_TRUC_DU_AN_EVRPTW.md           # [TÀI LIỆU NÀY] Kiến trúc chi tiết hoàn chỉnh
└── HUONG_DAN_CODE_AI_EVRPTW.md         # Hướng dẫn chi tiết dành cho các AI Agent khi code
```

---

## 3. MÔ TẢ TRÁCH NHIỆM TỪNG MODULE (MODULE CONTRACTS)

### 3.1. `evrpalns/instance.py` — Quản Lý Dữ Liệu Bài Toán
* **Nhiệm vụ:**
  * Đọc định dạng benchmark EVRPTW của Schneider et al. (2014) và Keskin & Çatay (2016).
  * Bộ sinh dữ liệu tổng hợp (`generate()`) theo phân bố Solomon: C (cụm), R (ngẫu nhiên), RC (kết hợp) với tỉ lệ trạm sạc chỉ định.
  * Tính toán ma trận khoảng cách Euclidean 64-bit không làm tròn, ma trận k-NN, danh sách cạnh đồ thị thưa `knn_edges` cho GNN.
  * Bộ thẩm định độc lập `check_solution()`: Kiểm tra độc lập xem nghiệm có vi phạm tải trọng, cửa sổ thời gian hoặc dung lượng pin hay không.

### 3.2. `evrpalns/core.py` — Siêu Tốc Độ Với Numba JIT (Performance Critical)
* **Nhiệm vụ:** Chứa toàn bộ các thuật toán tính toán nặng và vòng lặp trong ALNS, được biên dịch sang mã máy thông qua `@njit(cache=True, fastmath=False)`.
* **Cấu trúc trạng thái giải (State 9-tuple):**
  1. `routes` (`int32[R, L]`): Ma trận thứ tự các điểm dừng (khách hàng và trạm sạc).
  2. `rl` (`int32[R]`): Chiều dài thực tế của từng tuyến.
  3. `bt` (`float64[R, L+1]`): Thời điểm bắt đầu phục vụ hoặc bắt đầu sạc pin.
  4. `fs` (`float64[R, L+1]`): Forward Time Slack (độ chùng thời gian tiến).
  5. `ld` (`float64[R]`): Tổng tải trọng hàng hóa trên từng tuyến.
  6. `rc` (`float64[R]`): Tổng quãng đường di chuyển của từng tuyến.
  7. `where` (`int32[N+1]`): Chỉ số tuyến xe chứa node $u$ (-1 nếu unrouted).
  8. `batt` (`float64[R, L+1]`): Mức pin còn lại khi xe rời khỏi vị trí (sau khi sạc nếu là trạm).
  9. `mbf` (`float64[R, L+1]`): Minimum Battery Forward trong chặng hiện tại, hỗ trợ kiểm tra tính khả thi dung lượng pin khi chèn điểm mới trong $O(1)$.
* **Toán tử ALNS (Destroy & Repair):**
  * Destroy: Ngẫu nhiên (Random), Cụm (Shaw/Relatedness), Tuyến đường tồi (Worst-cost), Xóa trạm sạc thừa (`station_remove`), Xóa khách ngốn pin (`battery_worst`).
  * Repair: Chèn tham lam (Greedy), Chèn hối tiếc (Regret-2, Regret-3, Regret-4), Tự động chèn trạm sạc thích ứng (`greedy_charge`, `fix_stations`).

### 3.3. `evrpalns/alns.py` — Bộ Điều Phối ALNS & Khởi Tạo
* **Nhiệm vụ:**
  * Thuật toán khởi tạo Solomon I1 tích hợp chèn trạm sạc tự động (`fix_stations`).
  * Giai đoạn giảm số lượng xe (Vehicle Reduction Phase) sử dụng cơ chế penalty nhân tạo.
  * Bộ giải quyết Simulated Annealing (SA) với lịch làm nguội hình học: $T_{k+1} = T_k \times \alpha$.
  * Phân đoạn thực thi (Segment execution): Chạy $K$ bước lặp ALNS cho một bước quyết định của tác tử RL.

### 3.4. `evrpalns/env.py` — Segment-level MDP Gym Environment
* **Nhiệm vụ:**
  * Chuẩn hóa bài toán thành Markov Decision Process (MDP) ở cấp độ phân đoạn (Segment).
  * Không gian quan sát (Observation Space):
    * Node Features ($18$ chiều): Tọa độ $(x, y)$, nhu cầu, ready time, due date, service time, wait time, slack, forward slack, cumulative load, position, routed flag, battery SoC, energy to depot, nearest station distance, is_station flag, charge rate.
    * Edge Features ($2$ chiều): Khoảng cách chuẩn hóa, cờ cạnh thuộc nghiệm hiện tại.
    * Global Features: Tỷ lệ khách đã phục vụ, số xe hiện tại, tổng cự ly chuẩn hóa, tiến độ vòng lặp ALNS, nhiệt độ SA, mức pin trung bình toàn mạng.
  * Không gian hành động đa nhánh (Multi-head Action Space):
    * $a_1$: Cặp toán tử Destroy & Repair ($N_D \times N_R + 1$).
    * $a_2$: Tỷ lệ phá hủy $q$ ($5$ mức: $5\%, 10\%, 20\%, 30\%$, ngẫu nhiên).
    * $a_3$: Hệ số nhiệt độ Simulated Annealing ($3$ mức: làm lạnh nhanh, chuẩn, khám phá cao).
    * $a_4$: Chiến lược sạc pin (Sạc đầy $100\%$, Sạc tối thiểu khả thi, Sạc thích ứng theo time window).
  * Hàm phần thưởng (Reward Function): Kết hợp giữa việc giảm tổng quãng đường (TD), giảm số lượng xe (NV), và tối ưu hóa thời gian sạc pin (Charging Time).

### 3.5. `evrpalns/policy.py` — Mạng Nơ-ron Đồ Thị (Spatial GNN Policy)
* **Nhiệm vụ:**
  * Bộ mã hóa đồ thị không gian (Spatial Graph Encoder) sử dụng $3$ lớp `GINEConv` (Graph Isomorphism Network with Edge features).
  * Global Graph Pooling (kết hợp Mean Pooling và Max Pooling) kết hợp với Global State MLP.
  * Kiến trúc Multi-Head Actor: $4$ đầu ra tương ứng với $4$ nhánh hành động ($a_1, a_2, a_3, a_4$).
  * Critic Head: Ước lượng hàm giá trị trạng thái $V(s)$ phục vụ thuật toán PPO.

### 3.6. `evrpalns/ppo.py` — Huấn Luyện PPO Chuyên Biệt Cho EVRP
* **Nhiệm vụ:**
  * Triển khai thuật toán Proximal Policy Optimization (PPO) tối ưu hóa đồng thời 4 categorical heads.
  * Generalized Advantage Estimation (GAE) tính toán lợi thế đa bước.
  * Chiến lược huấn luyện phân cấp (Curriculum Learning): Huấn luyện trước trên instance nhỏ ($n=50$), sau đó chuyển tiếp sang instance lớn ($n=100$).
  * Entropy Annealing: Giảm dần độ hỗn loạn để cân bằng giữa khám phá (exploration) và khai thác (exploitation).

### 3.7. `evrpalns/methods.py` — Runner Đa Phương Pháp
* **Nhiệm vụ:** Cung cấp giao diện đồng nhất để chạy và so sánh thực nghiệm giữa các phương pháp:
  1. `Uni`: ALNS chọn toán tử ngẫu nhiên đồng đều (Uniform random).
  2. `RW`: ALNS truyền thống với Roulette-Wheel thích ứng tần suất/điểm số.
  3. `PPO`: ALNS có Spatial-GNN dẫn đường (SG-ALNS).
  4. `BDQ`: Branching Deep Q-Network.

---

## 4. CHI TIẾT CẤU HÌNH THỰC NGHIỆM (`configs/default.yaml`)

| Nhóm tham số | Tên tham số | Giá trị đề xuất | Ý nghĩa |
|---|---|---|---|
| **Môi trường EVRP** | `battery_cap` | 77.0 kWh | Dung lượng pin tối đa của xe điện |
| | `energy_rate` | 1.0 kWh/km | Mức tiêu hao năng lượng trên 1 đơn vị khoảng cách |
| | `charge_rate` | 3.33 kWh/min | Tốc độ sạc pin tại trạm |
| | `n_stations_ratio`| 0.20 | Tỷ lệ trạm sạc trên tổng số khách hàng ($20\%$) |
| **ALNS Phân đoạn** | `T` | 2500 / 5000 | Tổng số bước lặp ALNS trong một lượt giải |
| | `K` | 50 | Số bước lặp ALNS trong một phân đoạn (1 bước RL) |
| | `red_iters` | 1000 | Số bước lặp cho giai đoạn giảm số lượng xe |
| **Reward Weights** | `reward` | "td" | Mục tiêu chính: Giảm Total Distance |
| | `lam_nv` | 5.0 | Hệ số thưởng khi giảm thành công 1 xe điện |
| | `lam_charge` | 1.0 | Hệ số thưởng khi tiết kiệm thời gian sạc |
| **GNN Model** | `h` | 64 | Kích thước ẩn (Hidden dimension) của GNN và MLP |
| | `layers` | 3 | Số lớp tích chập đồ thị `GINEConv` |
| **PPO Hyperparams** | `n_envs` | 8 | Số môi trường song song (Vectorized Environments) |
| | `episodes` | 2400 | Tổng số episode huấn luyện |
| | `lr` | 3.0e-4 | Learning rate của Adam optimizer |
| | `gamma` | 0.99 | Hệ số chiết khấu phần thưởng tương lai |
| | `lam` | 0.95 | Hệ số GAE |
| | `clip` | 0.2 | Biên độ cắt tỷ lệ chính sách (PPO Clipping parameter) |
| | `curriculum` | true | Bật học tăng tiến từ cỡ nhỏ sang cỡ lớn |

---

## 5. KẾ HOẠCH ĐÁNH GIÁ & TIÊU CHUẨN NGHIỆM THU

Để chứng minh tính ưu việt khoa học của mô hình học sâu kết hợp ALNS cho EVRPTW, hệ thống cần vượt qua 5 bài kiểm chứng (Controls):
1. **Kiểm chứng tính khả thi 100%:** Nghiệm sinh ra từ bất kỳ phương pháp nào phải vượt qua hàm thẩm định `check_solution()` (Không âm pin, không vi phạm time windows, không quá tải).
2. **So sánh Gap với BKS:** Đánh giá phần trăm chênh lệch so với Best Known Solutions trên bộ dữ liệu chuẩn Schneider (2014):
   $$\text{Gap}(\%) = \frac{\text{Cost}_{\text{algo}} - \text{Cost}_{\text{BKS}}}{\text{Cost}_{\text{BKS}}} \times 100\%$$
3. **So sánh ngang thời gian tính toán (Equal-time comparison):** SG-ALNS (PPO) phải vượt trội hơn ALNS Roulette-Wheel khi cả hai chạy trong cùng một khoảng thời gian thực tế (CPU/GPU wall-clock time).
4. **Kiểm chứng Counterfactual & Ablation:** Đánh giá đóng góp độc lập của từng nhánh hành động ($a_1, a_2, a_3, a_4$) và đặc trưng đồ thị (Graph features) đối với hiệu quả hội tụ.
5. **Khả năng chuyển giao (Generalization / Transferability):** Đánh giá mô hình huấn luyện trên bài toán 50 khách hàng khi chạy trực tiếp trên bài toán 100 khách hàng mà không cần huấn luyện lại.
