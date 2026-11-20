# HƯỚNG DẪN DÀNH CHO AI AGENT: CODE GÌ VÀ CODE NHƯ THẾ NÀO TRONG DỰ ÁN EVRPTW

> **Mục đích tài liệu:** Đây là cẩm nang kỹ thuật chi tiết nhất (Developer & AI Agent Specification) hướng dẫn bất kỳ mô hình AI nào (Gemini, Claude, GPT) khi tiếp nhận dự án EVRPTW biết chính xác:
> 1. Hiện trạng mã nguồn đang có những gì và còn thiếu những gì.
> 2. Cần viết những file nào tiếp theo theo thứ tự ưu tiên.
> 3. Cấu trúc dữ liệu, kiểu dữ liệu, ràng buộc Numba và PyTorch chi tiết đến từng biến.
> 4. Logic toán học và thuật toán cụ thể cho từng module.
> 5. Quy chuẩn kiểm thử (Unit test & Validation) để nghiệm thu code đạt 100% không lỗi.

---

## 1. QUY TẮC BẤT DI BẤT DỊCH (GOLDEN RULES FOR AI CODING)

Khi viết hoặc sửa bất kỳ dòng code nào trong dự án này, AI Agent **BẮT BUỘC** tuân thủ 6 nguyên tắc sau:

1. **Tuân thủ triệt để Numba nopython mode (`@njit(cache=True)`):**
   * Trong file `evrpalns/core.py`, **TUYỆT ĐỐI KHÔNG** sử dụng: Python `dict`, `set`, dynamic list `append()`, list comprehension, generator, chuỗi string (`str`), hoặc các thư viện không tương thích Numba.
   * Tất cả mảng phải là **NumPy arrays contiguous** với dtype rõ ràng (`np.int32`, `np.int64`, `np.float64`, `np.bool_`).
   * Sử dụng mảng cấp phát sẵn (pre-allocated buffers) truyền qua tham số để tránh cấp phát bộ nhớ (allocation overhead) trong các vòng lặp hàng triệu lần.

2. **Quy ước đánh chỉ mục Node (Node Indexing Convention):**
   * `0`: Trạm xuất phát (Depot).
   * `1 .. n_cust`: Khách hàng (Customers) có nhu cầu hàng hóa $dem > 0$. Khách hàng bắt buộc phải được phục vụ **đúng 1 lần**.
   * `n_cust + 1 .. N`: Trạm sạc pin (Charging Stations) có $dem = 0$. Trạm sạc có thể được ghé thăm **0 lần, 1 lần hoặc nhiều lần** bởi cùng một xe hoặc nhiều xe khác nhau.
   * Ma trận tuyến đường `routes[r, p]` có kích thước `(R, L)` được đệm số `0` ở cuối (0-padded). `rl[r]` lưu số lượng node thực tế của tuyến `r`.

3. **Hợp đồng trạng thái nghiệm (State Contract - 9-tuple `st`):**
   * Mọi hàm Numba xử lý nghiệm đều nhận tuple `st`:
     ```python
     st = (routes, rl, bt, fs, ld, rc, where, batt, mbf)
     ```
     * `routes`: `int32[R, L]` — Thứ tự các node ghé thăm trên từng xe.
     * `rl`: `int32[R]` — Số node thực tế trên tuyến $r$.
     * `bt`: `float64[R, L+1]` — Thời điểm bắt đầu phục vụ/sạc tại vị trí $p$. `bt[r, rl[r]]` là thời điểm về lại Depot.
     * `fs`: `float64[R, L+1]` — Forward Time Slack (độ chùng thời gian tiến theo Savelsbergh 1992).
     * `ld`: `float64[R]` — Tải trọng hàng hóa trên tuyến (chỉ tính tổng nhu cầu khách hàng).
     * `rc`: `float64[R]` — Tổng quãng đường di chuyển của tuyến $r$.
     * `where`: `int32[N+1]` — Tuyến xe đang chứa node $u$ (-1 nếu chưa được gán).
     * `batt`: `float64[R, L+1]` — Mức pin khả dụng khi rời vị trí $p$ (sau khi đã sạc nếu là trạm sạc).
     * `mbf`: `float64[R, L+1]` — Minimum Battery Forward (mức pin tối thiểu trong chặng hiện tại cho đến trạm sạc tiếp theo hoặc Depot), cho phép kiểm tra khả thi dung lượng pin khi chèn node mới trong độ phức tạp $O(1)$.

4. **Hợp đồng tham số Instance (Instance Contract - 13-element tuple `ins`):**
   ```python
   ins = (d, dem, e, l, s, cap, adj, dmax, erate, bcap, crate, is_sta, n_cust)
   ```
   * `d`: `float64[N+1, N+1]` — Ma trận khoảng cách Euclidean không làm tròn.
   * `dem`: `float64[N+1]` — Nhu cầu tải trọng từng node ($dem[0]=0$, trạm sạc có $dem=0$).
   * `e`, `l`: `float64[N+1]` — Cửa sổ thời gian $[e_i, l_i]$ (Ready time & Due date).
   * `s`: `float64[N+1]` — Thời gian phục vụ (Service time). Tại trạm sạc $s_i = 0$ (thời gian sạc tính riêng theo lượng pin hao hụt).
   * `cap`: `float64` — Tải trọng tối đa của xe điện.
   * `adj`: `int32[N, N-1]` — Bảng láng giềng gần nhất (Nearest neighbours).
   * `dmax`: `float64` — Khoảng cách lớn nhất giữa 2 node bất kỳ.
   * `erate`: `float64` — Tỉ lệ tiêu thụ pin (kWh trên 1 đơn vị cự ly).
   * `bcap`: `float64` — Dung lượng pin tối đa của xe (kWh).
   * `crate`: `float64` — Tốc độ sạc pin tại trạm (kWh trên 1 đơn vị thời gian).
   * `is_sta`: `bool_[N+1]` — Cờ đánh dấu True nếu node là trạm sạc.
   * `n_cust`: `int32` — Tổng số lượng khách hàng.

5. **Mô hình sạc pin (Charging Model):**
   * Xe luôn xuất phát từ Depot với mức pin đầy: $batt = bcap$.
   * Di chuyển từ $i \to j$ tiêu thụ: $\Delta b = erate \times d[i, j]$.
   * Khi đến trạm sạc $s$, pin lúc đến là $b_{arr} = b_{prev} - \Delta b$. Xe sạc đầy đến $bcap$.
   * Thời gian sạc tại trạm: $chrg\_t = \max(0.0, (bcap - b_{arr}) / crate)$.
   * Thời gian bắt đầu sạc: $bt[r, p] = \max(arrival\_time, e[s])$.
   * Thời điểm rời trạm: $departure = bt[r, p] + chrg\_t$.
   * Tuyệt đối không cho phép nghiệm có mức pin âm ($b_{arr} < -\epsilon$, $\epsilon = 10^{-9}$).

6. **Không bao giờ làm mất tính tương thích ngược (Backward Compatibility):**
   * Giữ nguyên giao diện các hàm đã hoàn thành và đã pass test trong `core.py`, `instance.py`, `alns.py`.

---

## 2. BẢNG PHÂN TÍCH HIỆN TRẠNG & DANH SÁCH VIỆC CẦN LÀM

| Module | Đường dẫn file | Trạng thái hiện tại | Công việc AI cần làm |
|---|---|---|---|
| **Instance** | `evrpalns/instance.py` | Đã có: class `Instance`, `read_evrp`, `write_evrp`, `generate`, `check_solution` | Viết thêm bộ tải benchmark Schneider 2014 chuẩn, bổ sung kiểm tra format Keskin. |
| **Core Kernels** | `evrpalns/core.py` | Đã có: Numba rebuild, forward slack, battery tracking, `best_in_route`, `fix_stations`, `run_segment`, 6 destroy & 3 repair cơ bản | Hoàn thiện: Bổ sung 3 destroy operator đặc thù pin (`station_remove`, `battery_worst`, `charge_cluster`) và 2 repair operator. |
| **ALNS Engine** | `evrpalns/alns.py` | Đã có: Solomon I1, Vehicle reduction, Simulated Annealing schedule, Engine class, baseline `run_baseline` | Hoàn thiện: Tích hợp đầy đủ danh mục toán tử mới, bổ sung thống kê chi tiết cho từng phân đoạn. |
| **Gym Environment** | `evrpalns/env.py` | **CHƯA CÓ (CẦN CODE)** | Viết `EVRPEnv` và `VecEVRPEnv`: Trích xuất 18 node features, 2 edge features, global features, 4 action heads, tính toán reward. |
| **GNN Policy** | `evrpalns/policy.py` | **CHƯA CÓ (CẦN CODE)** | Viết `GINEConv`, `EVRPPolicy` (3 lớp GNN, Global Pooling, 4 Categorical Actor Heads, 1 Critic Head). |
| **PPO Trainer** | `evrpalns/ppo.py` | **CHƯA CÓ (CẦN CODE)** | Viết thuật toán PPO: Multi-head Categorical distributions, GAE, Clipped surrogate loss, Entropy schedule, Curriculum switch. |
| **DQN Baseline** | `evrpalns/dqn.py` | **CHƯA CÓ (CẦN CODE)** | Viết Branching DQN (BDQ) agent làm baseline đối sánh theo mô hình phân nhánh. |
| **Methods Runner** | `evrpalns/methods.py` | **CHƯA CÓ (CẦN CODE)** | Viết module điều phối thống nhất: `run_method(inst, method, ...)`. |
| **Training Script** | `scripts/train.py` | **CHƯA CÓ (CẦN CODE)** | Viết script huấn luyện dòng lệnh, hỗ trợ multi-environment, lưu checkpoint, logging CSV/Tensorboard. |
| **Evaluation Script**| `scripts/evaluate.py`| **CHƯA CÓ (CẦN CODE)** | Viết script đánh giá so sánh PPO vs Uniform vs RW vs BKS trên 56 instances Schneider. |
| **Unit Tests** | `tests/` | Đã có `test_core.py` (cần bổ sung test env, test policy) | Viết `test_instance.py`, `test_env.py`, `test_policy.py`. |

---

## 3. ĐẶC TẢ CHI TIẾT TỪNG MODULE CẦN CODE

### 3.1. MODULE `evrpalns/env.py` (Độ ưu tiên: CAO NHẤT)

File này biến bài toán ALNS thành môi trường Reinforcement Learning theo mô hình phân đoạn (Segment-level MDP). Mỗi step trong môi trường tương ứng với việc chạy **$K$ bước ALNS** (mặc định $K=50$).

#### Cấu trúc Class cần tạo:
```python
class EVRPEnv:
    """Segment-level MDP cho EVRPTW.
    Mỗi step thực hiện K bước ALNS với bộ siêu tham số được chọn từ Action."""
    
    def __init__(self, inst: Instance, K=50, T=2500, p_main=0.7,
                 dyn=True, reward_type="td", lam_nv=5.0, lam_charge=1.0,
                 use_a1=True, use_a2=True, use_a3=True, use_a4=True):
        ...
```

#### Không gian hành động (Action Space - 4 Heads):
1. **$a_1 \in \{0, \dots, N_{A1}-1\}$ (Toán tử ALNS):**
   * $N_{A1} = N_D \times N_R + 1$.
   * Các cặp $(d_i, r_j)$ kết hợp.
   * Hành động cuối cùng ($a_1 = N_{A1}-1$) đại diện cho việc dùng Roulette-Wheel (chế độ thích ứng tự động).
2. **$a_2 \in \{0, 1, 2, 3, 4\}$ (Destroy Scale $q$):**
   * $0: 5\%$ số khách hàng.
   * $1: 10\%$ số khách hàng.
   * $2: 20\%$ số khách hàng.
   * $3: 30\%$ số khách hàng.
   * $4$: Ngẫu nhiên trong khoảng $[5\%, 30\%]$ (None).
3. **$a_3 \in \{0, 1, 2\}$ (Hệ số nhiệt độ SA Temperature Multiplier):**
   * $0: 0.3\times$ (Làm lạnh nhanh - khai thác nghiệm sâu).
   * $1: 1.0\times$ (Nhiệt độ chuẩn theo lịch).
   * $2: 3.0\times$ (Nhiệt độ cao - khám phá vùng nghiệm mới).
4. **$a_4 \in \{0, 1, 2, 3\}$ (Chiến lược sạc pin - Charging Strategy):**
   * $0$: Sạc đầy chuẩn (Full-charge tại mọi trạm).
   * $1$: Sạc nhanh tối thiểu (Chỉ sạc vừa đủ về depot hoặc trạm kế tiếp + $10\%$ dự phòng).
   * $2$: Sạc cân bằng (Adaptive theo forward time slack).
   * $3$: Giữ nguyên hiện trạng.

#### Không gian quan sát (Observation Dict):
* `x` (`float32[N+1, 18]`): Đặc trưng của $N+1$ node (Node features):
  * $0..5$ (Static cơ bản): $x, y$ (chuẩn hóa), demand ($dem/cap$), ready time ($e/H$), due date ($l/H$), service time ($s/H$) với $H = l[0]$ (độ dài ngày làm việc).
  * $6..11$ (Dynamic VRPTW): wait time, slack time, forward time slack, cumulative route load, normalized stop position, is_routed flag.
  * $12..17$ (EVRP Battery & Station):
    * $12$: State of Charge: $batt[r, p] / bcap$ (mức pin hiện tại).
    * $13$: Energy needed to return to depot: $(erate \times d[u, 0]) / bcap$.
    * $14$: Distance to nearest charging station: $\min_{s} d[u, s] / dmax$.
    * $15$: Is station flag: $1.0$ nếu $u$ là trạm sạc, ngược lại $0.0$.
    * $16$: Station charging speed: $crate / bcap$.
    * $17$: Charge amount at this position: lượng điện đã sạc tại node này / $bcap$.
* `edge_index` (`int64[2, E]`): Các cạnh của đồ thị thưa k-NN kết hợp các cạnh thuộc nghiệm hiện tại (`sol_edges`).
* `edge_attr` (`float32[E, 2]`):
  * Cột 0: Khoảng cách cạnh chuẩn hóa $d[i, j] / dmax$.
  * Cột 1: Cờ nhị phân ($1.0$ nếu cạnh đang nằm trong nghiệm hiện tại, $0.0$ nếu không).
* `g` (`float32[G_DIM]`): Vector đặc trưng toàn cục (Global graph state):
  * Tỷ lệ khách hàng đã phục vụ ($1.0$).
  * Số lượng xe hiện tại / số xe ban đầu: $NV / NV_0$.
  * Tổng quãng đường hiện tại / ban đầu: $TD / TD_0$.
  * Tiến độ thời gian: $iter / T$.
  * Nhiệt độ hiện tại: $tau / tau_0$.
  * Mức pin trung bình toàn mạng: $\text{mean}(batt) / bcap$.
  * Tỷ lệ trạm sạc đang được sử dụng.

#### Hàm phần thưởng (Reward Calculation):
$$r_t = 100 \times \left(1.0 - \frac{TD^*_t}{TD^*_0}\right) + \lambda_{nv} \times (NV^*_{t-1} - NV^*_t) + \lambda_{charge} \times \frac{\text{ChargeTime}^*_{t-1} - \text{ChargeTime}^*_t}{\text{ChargeTime}^*_0}$$
* Trong đó $TD^*, NV^*, \text{ChargeTime}^*$ là các giá trị của nghiệm tốt nhất (Best Solution) tính đến thời điểm hiện tại.

---

### 3.2. MODULE `evrpalns/policy.py` (Độ ưu tiên: CAO)

File này chứa kiến trúc Mạng nơ-ron đồ thị (Spatial GNN) dự đoán 4 nhánh hành động và ước lượng hàm giá trị.

```mermaid
flowchart LR
    subgraph Input
        NF["Node Features<br/>(N+1, 18)"]
        EF["Edge Features<br/>(E, 2)"]
        EI["Edge Index<br/>(2, E)"]
        GF["Global Features<br/>(G_DIM)"]
    end

    subgraph GNN_Backbone
        LIN["Linear(18 -> 64)"]
        G1["GINEConv Layer 1<br/>(64, Edge_dim=2)"]
        G2["GINEConv Layer 2<br/>(64, Edge_dim=2)"]
        G3["GINEConv Layer 3<br/>(64, Edge_dim=2)"]
        POOL["Global Pooling<br/>Mean + Max (128)"]
    end

    subgraph Decision_Heads
        TRUNK["Shared Trunk MLP<br/>Linear(128+64 -> 64)"]
        PI1["Head 1: Operator Pair<br/>Linear(64 -> N_A1)"]
        PI2["Head 2: Destroy Scale<br/>Linear(64 -> 5)"]
        PI3["Head 3: SA Temperature<br/>Linear(64 -> 3)"]
        PI4["Head 4: Charging Strategy<br/>Linear(64 -> 4)"]
        CRITIC["Critic Value V(s)<br/>Linear(64 -> 1)"]
    end

    NF --> LIN --> G1 --> G2 --> G3 --> POOL
    EF --> G1
    EF --> G2
    EF --> G3
    EI --> G1
    EI --> G2
    EI --> G3
    GF --> TRUNK
    POOL --> TRUNK
    TRUNK --> PI1
    TRUNK --> PI2
    TRUNK --> PI3
    TRUNK --> PI4
    TRUNK --> CRITIC
```

#### Chi tiết cài đặt lớp `GINEConv`:
Nếu môi trường không cài đặt thư viện `torch_geometric` (PyG), AI Agent **tự viết phiên bản thuần PyTorch** của `GINEConv` để đảm bảo code chạy độc lập không phụ thuộc:
```python
import torch
import torch.nn as nn

class GINEConv(nn.Module):
    """Custom GINEConv (Hu et al. 2020) thuần PyTorch."""
    def __init__(self, h, edge_dim):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(edge_dim, h), nn.ReLU(), nn.Linear(h, h))
        self.node_mlp = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        msg = torch.relu(x[src] + self.edge_mlp(edge_attr))
        out = torch.zeros_like(x)
        out.index_add_(0, dst, msg)
        return self.node_mlp((1.0 + self.eps) * x + out)
```

---

### 3.3. MODULE `evrpalns/ppo.py` (Độ ưu tiên: CAO)

Triển khai thuật toán PPO Actor-Critic hỗ trợ không gian hành động đa nhánh (Multi-head Discrete Actions):
1. **Phân phối hành động:** Sử dụng 4 phân phối `torch.distributions.Categorical`:
   $$\log \pi(a | s) = \log \pi_1(a_1 | s) + \log \pi_2(a_2 | s) + \log \pi_3(a_3 | s) + \log \pi_4(a_4 | s)$$
   $$\mathcal{H}(\pi) = \mathcal{H}(\pi_1) + \mathcal{H}(\pi_2) + \mathcal{H}(\pi_3) + \mathcal{H}(\pi_4)$$
2. **Clipped Surrogate Objective:**
   $$r_t(\theta) = \exp(\log \pi_\theta(a_t | s_t) - \log \pi_{\theta_{old}}(a_t | s_t))$$
   $$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t) \right]$$
3. **Loss tổng hợp:**
   $$L(\theta) = - L^{CLIP}(\theta) + c_1 L^{VF}(\theta) - c_2 \mathcal{H}(\pi)$$
4. **Curriculum Learning Switch:**
   * Trong $40\%$ số episode đầu tiên: Huấn luyện trên instance 50 khách hàng.
   * $60\%$ số episode tiếp theo: Tự động chuyển sang instance 100 khách hàng.

---

### 3.4. MODULE `evrpalns/methods.py` (Độ ưu tiên: TRUNG BÌNH)

Cung cấp các hàm thực thi chuẩn hóa để so sánh đồng bộ:
```python
def run_method(inst, method="ppo", T=2500, seed=42, policy=None, config=None):
    """
    method in ["uni", "rw", "ppo", "bdq"]
    Trả về dict:
    {
        "f_best": float,
        "nv": int,
        "td": float,
        "time": float,
        "routes": list,
        "trace": list of (iter, wall_clock_time, f_val)
    }
    """
```

---

### 3.5. SCRIPTS THỰC NGHIỆM (`scripts/train.py`, `scripts/evaluate.py`)

#### `scripts/train.py`:
* Đọc config từ file YAML (`configs/default.yaml`).
* Khởi tạo `VecEVRPEnv` với `n_envs=8`.
* Khởi tạo `EVRPPolicy` và `PPOTrainer`.
* Chạy vòng lặp huấn luyện, định kỳ đánh giá (Validation) sau mỗi 5 epochs trên tập 24 instances cố định.
* Lưu `best_model.pt` và xuất log ra `results/train_log.csv`.

#### `scripts/evaluate.py`:
* Tải checkpoint `best_model.pt`.
* Đọc danh sách file benchmark trong `data/evrp_benchmark/`.
* Chạy 4 phương pháp (`Uni`, `RW`, `PPO`, `BKS`).
* Tính toán Gap (%) so với BKS và xuất bảng so sánh Markdown / CSV.

---

## 4. CHI TIẾT LOGIC TOÁN HỌC & CÁC CẠM BẪY CẦN TRÁNH

### 4.1. Cập nhật Forward Time Slack khi có Trạm Sạc
Trong VRPTW truyền thống, thời gian phục vụ $s_i$ tại mọi khách hàng là hằng số. Trong EVRPTW, thời gian sạc pin tại trạm $i$ là **biến số động**:
$$chrg\_t = \frac{bcap - batt\_arrive_i}{crate}$$
Khi tính Forward Time Slack $fs[r, p]$, nếu vị trí $p$ là trạm sạc:
* Bất kỳ sự chậm trễ nào xảy ra trước trạm sạc sẽ **không làm thay đổi lượng pin khi đến trạm** (nếu lộ trình không đổi), nhưng làm lùi thời điểm đến.
* Tuy nhiên, nếu chèn thêm khách hàng vào trước trạm sạc, lượng pin khi đến trạm sẽ giảm đi, dẫn đến thời gian sạc tại trạm tăng lên, gây ra hiệu ứng tích lũy độ trễ (delay propagation) cho các khách hàng phía sau trạm.
* **Quy tắc an toàn cho AI:** Khi hàm `best_in_route()` thử chèn node $u$ vào route $r$, luôn sử dụng `mbf` (Minimum Battery Forward) để kiểm tra xem đoạn hành trình đến trạm sạc tiếp theo có bị cạn pin không. Nếu vượt qua điều kiện $mbf$, mới kiểm tra cửa sổ thời gian qua $fs$.

### 4.2. Xử lý Trạm Sạc Thừa (Station Redundancy)
Trong quá trình ALNS phá hủy (Destroy) khách hàng khỏi tuyến, một trạm sạc trước đây là cần thiết nay có thể trở thành **thừa thãi** (xe vẫn đủ pin đi từ khách trước trạm đến khách sau trạm mà không cần sạc).
* **AI Cần Code:** Trong toán tử `d_station_remove`, quét qua toàn bộ các trạm sạc trên tuyến; nếu việc loại bỏ trạm sạc đó vẫn giữ nguyên tính khả thi về pin cho toàn tuyến, hãy lập tức loại bỏ trạm sạc đó để tiết kiệm thời gian và quãng đường!

---

## 5. KẾ HOẠCH HÀNH ĐỘNG TỪNG BƯỚC CHO AI AGENT

Khi bắt đầu code, AI hãy tiến hành theo trình tự từng bước sau đây:

```
[BƯỚC 1: Hoàn thiện Tests & Core]
  └── Kiểm tra tests/test_core.py, đảm bảo tất cả tests hiện tại pass.
  └── Bổ sung các test cho toán tử trạm sạc.

[BƯỚC 2: Viết evrpalns/env.py]
  └── Cài đặt EVRPEnv (Gymnasium/Gym interface).
  └── Cài đặt hàm trích xuất 18 node features, 2 edge features, global features.
  └── Viết tests/test_env.py để xác thực observation shapes và reward values.

[BƯỚC 3: Viết evrpalns/policy.py]
  └── Cài đặt GINEConv thuần PyTorch và EVRPPolicy.
  └── Viết tests/test_policy.py kiểm tra tensor shapes và backward pass gradient flow.

[BƯỚC 4: Viết evrpalns/ppo.py]
  └── Cài đặt RolloutBuffer, PPO update loop với 4 action heads.
  └── Kiểm tra quá trình tính GAE và loss không bị NaN/Inf.

[BƯỚC 5: Viết evrpalns/methods.py & scripts/]
  └── Viết runner đồng nhất methods.py.
  └── Viết scripts/train.py và scripts/evaluate.py.
  └── Viết script scripts/download_benchmarks.py tải tập dữ liệu Schneider et al. (2014).
```

---

## 6. TIÊU CHUẨN NGHIỆM THU CODE (ACCEPTANCE CHECKLIST)

Trước khi coi một module là hoàn thành, AI Agent phải tự rà soát danh sách kiểm tra sau:

- [ ] **Không còn cú pháp không tương thích Numba:** Không có `list.append()`, không có `dict` trong hàm `@njit`.
- [ ] **Kiểm tra biên (Boundary Check):** Node $0$ luôn là Depot, không bao giờ bị xóa hoặc biến đổi thành khách hàng.
- [ ] **Dung lượng pin không âm:** $batt \ge 0.0$ tại mọi điểm dừng dọc tuyến đường.
- [ ] **Cửa sổ thời gian không vi phạm:** $bt[r, p] \le l[c] + 10^{-7}$ với mọi $c = routes[r, p]$.
- [ ] **Độ dài mảng đồng nhất:** Kích thước tensor PyTorch khớp chính xác với `NODE_DIM = 18`, `EDGE_DIM = 2`, `G_DIM = 15`.
- [ ] **Unit tests tự động:** Mọi module mới đều có file test tương ứng trong `tests/` và chạy thành công mà không có warning nghiêm trọng.
