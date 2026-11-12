# Cốt Lõi Bài Báo: SG-ALNS — Segment-Level Graph RL for ALNS Configuration in VRPTW

**Tác giả:** Duong Q. Vo, Sang X. Tran, Uyen T. Nguyen — Vinh University, Vietnam

---

## 1. Vấn Đề Nghiên Cứu

Bài báo đặt ra câu hỏi trung tâm:

> **Khi RL (Reinforcement Learning) được dùng để điều khiển ALNS, liệu nó thật sự *điều khiển thích nghi* (adaptive control) — tức phản ứng theo trạng thái tìm kiếm — hay chỉ đơn thuần *tìm ra một cấu hình tĩnh tốt* (learned configuration)?**

### Bối cảnh
- **VRPTW** (Vehicle Routing Problem with Time Windows): Tìm tuyến đường tối ưu phục vụ mọi khách hàng trong khung thời gian cho phép, tối thiểu số xe rồi mới đến tổng quãng đường.
- **ALNS** (Adaptive Large Neighbourhood Search): Metaheuristic phổ biến — mỗi vòng lặp: phá (destroy) → sửa (repair) → chấp nhận SA → cập nhật roulette wheel.
- Các nghiên cứu trước (DRLH, DR-ALNS, GRLOS, PPO-ALNS) dùng deep RL để thay thế roulette wheel nhưng **không kiểm chứng** liệu policy có thực sự phụ thuộc trạng thái.

---

## 2. Phương Pháp: SG-ALNS

### 2.1. Segment-level MDP (thay vì iteration-level)

| Đặc điểm | Chi tiết |
|---|---|
| **Đơn vị quyết định** | Mỗi **segment** = K = 50 vòng lặp ALNS (không phải từng iteration) |
| **Episode** | Một lần chạy hoàn chỉnh T = 2,500 iterations → H = T/K = 50 quyết định |
| **Hành động** | Bộ 3: `(a₁, a₂, a₃)` gồm: |
| | • `a₁` ∈ {0..18}: chọn cặp destroy–repair hoặc dùng roulette wheel (a₁=18) |
| | • `a₂`: destroy scale q ∈ {5%, 10%, 20%, 30%}n hoặc U[5,30%]n |
| | • `a₃`: hệ số nhiệt độ m ∈ {0.3, 1, 3} |
| **Không gian hành động** | Bao gồm luôn hành động "RW gốc" → **expert-inclusive** |

### 2.2. Biểu diễn trạng thái dạng đồ thị (Graph State)

- **Node features:** 6 tĩnh (tọa độ, demand, time window, service time) + 6 động (waiting time, slack, forward time slack, load ratio, route position, routed flag)
- **Cạnh:** 10 nearest-neighbour arcs + cạnh incumbent solution
- **Global vector:** progress, temperature, stagnation, gap, success rates

### 2.3. Policy Network

- **3 lớp GINE residual** (Graph Isomorphism Network with Edge features) + mean/max pooling
- **3 categorical heads** (cho a₁, a₂, a₃) + 1 value head
- Chỉ **58k tham số** — rất nhẹ
- Output bias ban đầu ưu tiên hành động expert (RW)

### 2.4. Huấn luyện

- **PPO** với GAE (γ=0.99, λ=0.95)
- 300 updates × 8 episodes song song
- Trên instance Solomon-like tự sinh (n=50 → {50,100}), **không dùng benchmark**
- Thời gian: 21–23 phút / run trên Apple M1

### 2.5. Hàm thưởng

```
rₕ = 100 × (1 − TD*ₕ/TD*₀) + λ × (NV*_{h-1} − NV*ₕ),   λ = 5
```

Mỗi xe giảm được ≈ 5% khoảng cách ban đầu.

---

## 3. Giao thức Đánh giá — 6 Kiểm soát (Controls)

> [!IMPORTANT]
> Đây là **đóng góp phương pháp luận quan trọng nhất** của bài báo.

| # | Kiểm soát | Mục đích |
|---|---|---|
| 1 | **Counterfactual policy inspection** | Thay đổi state → xem policy có đổi action không |
| 2 | **Training-seed replication** | Chạy 5 seeds → kiểm tra policy có ổn định không |
| 3 | **Tuned baselines** | So với cấu hình tĩnh được tune (36 RW configs, 30 constant actions) |
| 4 | **Dynamic-headroom search** | Tìm lịch 2 pha tốt nhất → xác định headroom lý thuyết |
| 5 | **Equal run time** | Cho baseline gấp đôi iterations để bù inference overhead |
| 6 | **Transfer across budgets & sizes** | Test trên n=100, 200, 400 và T=1k, 5k, 10k, 20k |

---

## 4. Kết Quả Chính

### 4.1. SG-ALNS tìm được cấu hình tốt...

| Phương pháp | CNV (tổng số xe) | Gap (%) |
|---|---|---|
| **BKS** | 405 | 0.00 |
| **SG-ALNS (seed 0)** | **418.0** | **1.48** |
| SG-ALNS (5 seeds, mean) | 419.3 ± 0.9 | 1.77 |
| ALNS-RW (gốc) | 421.4 | 1.86 |
| Tuned static | 418.6 | 1.69 |
| ALNS-Uni | 421.0 | 2.09 |
| Iteration-level RL | 425.3 | 2.63 |

### 4.2. ...nhưng KHÔNG phải adaptive control

> [!CAUTION]
> **17/20 policy đã huấn luyện chọn MỘT hành động cố định 100% thời gian** và hoàn toàn bỏ qua mọi thay đổi counterfactual của state.

- Seed 0 (tốt nhất): luôn chọn `RW weights, q=30%, m=3` — đây chỉ là **ALNS-RW tham số hóa lại**.
- 5 seeds học ra **4 hằng số khác nhau** → RL chỉ đang **tìm kiếm cấu hình**, không học điều khiển.
- 3 policy không collapse: 2 trong số đó **kém hơn** SG-ALNS.
- ~30,000 counterfactual queries: **0.0%** thay đổi greedy action ở collapsed policies.

### 4.3. Tuned baselines tương đương thống kê

- ∆CNV vs tuned static: −0.6 xe (p = 0.581) → **không có ý nghĩa thống kê**
- TOST equivalence test: tương đương trong biên 0.1 xe/instance
- W/T/L = 25/16/15 vs ALNS-RW → sign test **không significant** (p = 0.154 sau Holm)

### 4.4. Headroom cho control rất nhỏ

- Tìm kiếm trực tiếp 90 lịch 2-pha: lịch tốt nhất **cùng số xe** nhưng ∆TD = −0.23%
- Headroom phụ thuộc thời gian tồn tại nhưng **nhỏ**, và RL không tìm được nó.

---

## 5. Ý Nghĩa Đối Với Bài EVRP

> [!TIP]
> Bài báo kết luận rõ ràng trong phần Future Work: **"Future work will test continuous, size-relative actions, stronger base algorithms and electric VRPs."**

### 5.1. Bài học rút ra cho EVRP

1. **RL-controlled ALNS trên VRPTW gần như chỉ là automated configuration** — cần thiết kế cẩn thận hơn nếu muốn true adaptive control cho EVRP.

2. **EVRP có thêm quyết định sạc (charging)** → action space phức tạp hơn → **có thể tạo ra headroom lớn hơn** cho adaptive control (thời điểm sạc, trạm sạc nào, mức sạc bao nhiêu phụ thuộc mạnh vào trạng thái hiện tại).

3. **6 controls đánh giá là bắt buộc** khi claim RL mang lại lợi ích cho EVRP:
   - So với tuned static baselines
   - Kiểm tra policy có collapse không
   - Counterfactual tests
   - Equal run time comparison

4. **Segment-level MDP là hướng đúng** (vs iteration-level): cho phép train trên full runs, giảm horizon, ổn định hơn.

5. **Expert-inclusive action space** (bao gồm hành động RW gốc) → nên áp dụng cho EVRP.

### 5.2. Cơ hội mở cho EVRP

| Khía cạnh | VRPTW (bài này) | EVRP (cơ hội) |
|---|---|---|
| Headroom cho control | Rất nhỏ (~0.23% TD) | **Có thể lớn hơn** do ràng buộc sạc |
| Action space | Rời rạc, nhỏ (285 actions) | Nên thử **continuous** + thêm quyết định sạc |
| State dynamics | Ít thay đổi chất | **Mức pin thay đổi liên tục** → state informative hơn |
| Base algorithm gap | ~13 xe vs BKS | Cần **base EVRP solver mạnh** trước khi thêm RL |

### 5.3. Khuyến nghị thiết kế cho bài EVRP

```mermaid
flowchart TD
    A["Base EVRP-ALNS mạnh"] --> B["Segment-level MDP"]
    B --> C["Graph state + battery features"]
    C --> D["Actions: operators + q + τ + charging strategy"]
    D --> E["PPO training on generated EVRP instances"]
    E --> F{"6 Controls Evaluation"}
    F -->|"Pass"| G["✅ Claim adaptive control"]
    F -->|"Fail: policy collapse"| H["⚠️ Report as learned configuration"]
    H --> I["So sánh với tuned static → vẫn có giá trị thực tiễn"]
```

---

## 6. Tóm Tắt Một Câu

> SG-ALNS cho thấy RL-controlled ALNS trên VRPTW thực chất chỉ tìm ra cấu hình tĩnh tốt chứ không thực sự điều khiển thích nghi — đây là **cảnh báo phương pháp luận** và **cơ hội nghiên cứu** cho EVRP, nơi ràng buộc sạc pin có thể tạo ra không gian lớn hơn cho true adaptive control.
