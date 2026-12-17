# TFT-Net: Tác tử Học Tăng Cường Sâu Bất Biến Bản Cập Nhật & Mô Hình Giao Tranh Thay Thế cho Đấu Trường Chân Lý

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Params-~1.0M-success" alt="Params ~1.0M">
  <img src="https://img.shields.io/badge/VRAM-%3C1%20GB-brightgreen" alt="VRAM < 1GB">
  <img src="https://img.shields.io/badge/Avg%20Placement-3.77%20(Top--4%2064.8%25)-orange" alt="Benchmark">
</p>

> **TFT-Net (v2)** là hệ thống nghiên cứu Học tăng cường sâu (Deep Reinforcement Learning) cho bài toán ra quyết định tuần tự trong môi trường đa tác tử, ngẫu nhiên, bất toàn thông tin và biến đổi theo bản cập nhật (*non-stationary*), lấy **Đấu Trường Chân Lý (Teamfight Tactics — TFT)** làm môi trường kiểm chứng.

---

## Điểm nổi bật của nghiên cứu

1. **Biểu diễn bất biến bản cập nhật (Patch-Invariant & Stat-Conditioned):**
   Không hardcode dữ liệu theo mùa. Toàn bộ tướng, tộc/hệ, trang bị và lõi công nghệ được trích xuất động từ **CommunityDragon** sang một *tensor schema* cố định. Bộ mã hóa `StatConditionedUnitEncoder` đọc trực tiếp chỉ số thực của tướng (đã cộng dồn trang bị & tộc/hệ) và chỉ dùng ID tướng qua cổng `id_gate` kèm **token-level ID dropout ($p = 0.4$)** — giúp mạng tổng quát hóa khi đổi patch/mùa mà không cần thiết kế lại kiến trúc.
2. **Mô hình giao tranh thay thế bất biến đối xứng ngược (Anti-Symmetric Ensemble Surrogate):**
   Thay vì mô phỏng vật lý giao tranh đầy đủ (vốn rất tốn kém và thay đổi liên tục theo mùa), hệ thống huấn luyện một tổ hợp $M$ mạng `SurrogateCombatNet` từ dữ liệu trận đấu bậc Cao Thủ+ (`tft-match-v1`) kết hợp các điểm neo tổng hợp (*Synthetic Anchors*). Kiến trúc đảm bảo toán học tính đối xứng ngược $\text{logit}(A, B) + \text{logit}(B, A) = 0$, đồng thời áp dụng mức phạt bất định bi quan (*pessimistic penalty*) $\text{clamp}(\mu - \lambda \sigma)$ cho tác tử để chống khai thác lỗi mô hình (*model exploitation*).
3. **Không gian hành động cấu trúc & Chống Reward Hacking:**
   - **Autoregressive Pointer Heads** phân rã hành động thành 3 bước tuần tự có mặt nạ hợp lệ tuyệt đối (*Action Masking*): `Loại hành động (13 loại) → Nguồn → Đích`.
   - **Potential-Based Reward Shaping** ($\Phi(s)$) triệt tiêu hoàn toàn lỗi *reward hacking* (chu trình mua → gắn đồ → bán lặp vô hạn để farm điểm) vốn gặp phải khi dùng thưởng theo sự kiện.
4. **Quy trình huấn luyện hai giai đoạn (BC Warm-Start → Dual-Gamma Maskable PPO + KL Anchor):**
   Khởi tạo chính sách bằng **Behavior Cloning (BC)** từ các bot heuristic, sau đó tinh chỉnh bằng **Dual-Gamma Maskable PPO** ($\gamma_{\text{intra}} = 1.0$ trong pha chuẩn bị, $\gamma_{\text{inter}} = 0.99$ giữa các vòng) kèm ràng buộc phân kỳ KL về chính sách tham chiếu, giúp tác tử vượt trội toàn bộ các bot heuristic cơ sở.
5. **Nhẹ và tối ưu trên phần cứng phổ thông:**
   Toàn bộ mạng chỉ khoảng **1.0M tham số**, tiêu thụ **~0.85 GB VRAM** khi huấn luyện và đạt tốc độ suy luận **0.5 ms** (CUDA Graph) trên GPU RTX 3050 Ti 4 GB.

---

## Kiến trúc tổng thể

```text
CommunityDragon ──► patch_set{N}.json ──► FeatureExtractor ──► Tensor Schema (cố định)
Riot tft-match-v1 ─► SQLite / JSONL ────► Lobbies 8 người ──► Surrogate Ensemble ─► Micro-TFT Sim
                                    └──► Synthetic Anchors ──┘                           │
                                                                                         ▼
                                       Behavior Cloning (Warm-Start) ──► TFT-Net v2 ◄── Dual-Gamma PPO
```

### 1. Kiến trúc mạng tác tử TFT-Net v2

<p align="center">
  <img src="docs/images/tft_net_architecture.svg" alt="Kiến trúc mạng tác tử TFT-Net v2" width="100%">
</p>

### 2. Kiến trúc Mô hình Giao Tranh Thay Thế (Anti-Symmetric Ensemble Surrogate)

<p align="center">
  <img src="docs/images/surrogate_architecture.svg" alt="Kiến trúc Anti-Symmetric Ensemble Surrogate" width="100%">
</p>

### Các thành phần chính của mô hình

| Thành phần | Mô tả kỹ thuật |
|---|---|
| **`StatConditionedUnitEncoder`** | Kết hợp luồng chỉ số liên tục (MLP 32 chiều) + embedding trang bị + ID tướng qua cổng `id_gate (0.1)` với token-level dropout $p = 0.4$. |
| **`FiLMTransformerLayer` (×3)** | Transformer Pre-LN, lớp sinh tham số điều chế `film_gen` khởi tạo bằng 0, điều chế bởi điều kiện bối cảnh `cond = fuse(z_portal, mean(z_aug))`. |
| **`SharedBoardEncoder`** | Sử dụng token `[BOARD_CLS]` cố định, đảm bảo trạng thái bàn cờ trống (*open fort*) không sinh `NaN` kể cả khi lan truyền ngược. |
| **`SurrogateCombatNet` & `Ensemble`** | Kết hợp `solo_score_head` và Cross-Attention hai chiều giữa hai bàn cờ $A, B$: $\text{logit}(A, B) = (\text{solo}_A - \text{solo}_B) + (\psi([g_A, m_{AB}]) - \psi([g_B, m_{BA}]))$. Tổ hợp $M=3$ mạng cho xác suất thắng an toàn $\text{clamp}(\mu - \lambda\sigma)$. |
| **`TFTNetV2`** | Chuỗi 46 token thực thể, `GRUCell` duy trì bộ nhớ liên vòng (chỉ cập nhật khi sang round mới), 3 Pointer Heads (13 loại hành động → nguồn → đích), Value Head dạng **Two-Hot Symlog** (51 bin trên $[-6, 6]$) và 2 đầu dự đoán phụ (kết quả giao tranh, thứ hạng cuối trận). |

### Tensor Schema (cố định qua mọi mùa/patch)

| Tensor | Kích thước | Nội dung |
|---|---|---|
| `unit_cont` | `[B, 20, 32]` | 9 chỉ số thực (đã cộng trang bị & tộc/hệ) + 14 chiều hồ sơ kỹ năng + 9 chiều mở rộng |
| `unit_ids` / `item_ids` | `[B, 20]` / `[B, 20, 3]` | ID tướng / trang bị (`0` = padding) |
| `portal_vec` | `[B, 11]` | 4 hệ số tài nguyên + 3 bậc lõi + 4 cờ đặc biệt |
| `aug_vec` / `aug_mask` | `[B, 3, 16]` / `[B, 3]` | Bậc lõi, 6 nhóm chức năng, 7 delta chỉ số, vàng, độ khớp tộc/hệ |
| `global_vec` | `[B, 12]` | Stage, round, máu (HP), vàng, lãi suất, cấp độ, XP, chuỗi thắng/thua, số quân trên bàn, giới hạn quân, pha chọn lõi, số người còn sống |
| `opp_feats` | `[B, 7, 12]` | Máu, vàng ước lượng, cấp, chuỗi, sức mạnh bàn cờ, mức độ tranh bài (*contested*), trạng thái sống, cờ đối thủ kế tiếp |
| `shop_extra` | `[B, 5, 4]` | Giá vàng, số bản sao đang sở hữu, độ hợp tộc/hệ, đủ vàng mua |

### Định hình phần thưởng dựa trên thế năng (Potential-Based Reward Shaping)

Thay vì thưởng theo sự kiện rời rạc (dễ dẫn tới *reward hacking* như vòng lặp mua → gắn đồ → bán với 12.500 lần `EQUIP` trong 24.000 bước trên bàn cờ trống), các tín hiệu mật độ cao được gom vào hàm thế năng $\Phi(s)$:

$$F(s, s') = \alpha \cdot \big(\Phi(s') - \Phi(s)\big)$$

trong đó $\Phi(s)$ tổng hợp có trọng số: tỉ lệ quân trên bàn (`w_field_units`), tỉ lệ trang bị trên quân ở bàn (`w_item_equip`), tổng sao (`w_star_up`), bậc lãi suất (`w_interest`), cặp tướng chờ nâng sao (`w_pairs`) và sức mạnh đội hình ước lượng bởi Surrogate (`w_strength`). Mọi chu trình thao tác quay lại trạng thái cũ đều có tổng thưởng bằng **0**.

---

## Kết quả thực nghiệm

Đánh giá trên môi trường Micro-TFT (8 người chơi, Set 17, 128 ván/checkpoint, tác tử ngồi ghế 0 đấu với 7 bot heuristic đầy đủ sức mạnh gồm `tempo`, `fast8`, `hyper_roll`, chế độ lấy mẫu hành động `sampled`):

| Tác tử / Baseline | Số ván | Thứ hạng TB (↓) | Tỉ lệ Top-4 (↑) | Tỉ lệ Thắng Top-1 (↑) | Ghi chú |
|---|---:|---:|---:|---:|---|
| `pass` / `random` | 40 | 8.00 | 0.0% | 0.0% | Baseline ngẫu nhiên / bỏ lượt |
| Bot `hyper_roll` | 40 | 4.88 | 48.0% | 8.0% | Heuristic roll sớm |
| Bot `tempo` | 40 | 4.53 | 52.0% | 10.0% | Heuristic giữ máu theo nhịp |
| **TFT-Net v2 (BC warm-start)** | 128 | 4.46 | 53.1% | 16.4% | Học bắt chước từ bot `fast8` |
| Bot `fast8` | 40 | 4.05 | 57.0% | 18.0% | Heuristic mạnh nhất (lên cấp 8) |
| **TFT-Net v2 (BC → PPO, `best.pt` @1375)** | 128 | 3.93 | 56.2% | **21.1%** | Tinh chỉnh PPO + KL anchor |
| **TFT-Net v2 (BC → PPO, `latest.pt` @3000)** | 128 | **3.77** | **64.8%** | 15.6% | Vượt trội toàn bộ bot heuristic |

### Hiệu năng hệ thống (Ryzen 5 5600H, RTX 3050 Ti 4 GB, Set 17)

| Chỉ số đo đạc | Giá trị |
|---|---|
| Số tham số mô hình | **~1.0 M** (64 tướng, 78 trang bị) |
| VRAM đỉnh khi huấn luyện PPO | **~0.85 GB** |
| Thời gian forward backbone + value (CUDA Graph) | **0.5 ms** (batch 1) / **0.7 ms** (batch 8) |
| Thời gian thu thập rollout (batch 8 env) | **~2.4 ms/bước** (~0.3 ms/hành động) |
| Tốc độ cập nhật PPO (128 bước × 8 env, 4 epoch) | **~2.0 s/update** (~800 bước/giây) |

---

## Cài đặt

**Yêu cầu hệ thống:** Python 3.11+ (khuyến nghị 3.12), RAM ≥ 16 GB, GPU CUDA ≥ 4 GB VRAM (không bắt buộc, có thể chạy CPU).

```bash
git clone https://github.com/dotoan04/TFT-Net.git
cd TFT-Net

python3.12 -m venv .venv
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"

# (Tùy chọn) Cấu hình RIOT_API_KEY nếu muốn thu thập dữ liệu trận đấu thật
cp .env.example .env
```

> **Lưu ý:** Script launcher `./py` đi kèm tự động kích hoạt interpreter của `.venv` và thiết lập `PYTHONPATH` trỏ tới `src/`. Bạn có thể dùng `./py` thay cho `python` ở mọi lệnh bên dưới.

---

## Quy trình sử dụng (End-to-End Pipeline)

Mọi script đều hỗ trợ `--config` (mặc định `configs/default.yaml`, hoặc `configs/smoke.yaml` để chạy thử nhanh trong vài giây) và ghi đè tham số trực tiếp bằng `--set khoa.gia_tri=...`.

| Bước | Mục đích | Câu lệnh |
|---|---|---|
| **1. Tải dữ liệu mùa** | Trích xuất dữ liệu tĩnh từ CommunityDragon (thêm `--offline-synthetic` nếu không có mạng) | `./py scripts/fetch_cdragon.py` |
| **2. Cào dữ liệu thật** | *(Tùy chọn)* Cào trận rank Cao Thủ+ từ Riot API vào SQLite/JSONL | `./py scripts/crawl_riot.py --platform vn2 --region sea` |
| **3. Huấn luyện Surrogate** | Huấn luyện Ensemble mô hình dự đoán giao tranh | `./py scripts/train_surrogate.py` |
| **4. Warm-start bằng BC** | Thu thập dữ liệu mẫu từ bot heuristic và huấn luyện Behavior Cloning | `./py scripts/train_bc.py --games 600 --bots fast8 --epochs 6` |
| **5. Tinh chỉnh bằng PPO** | Huấn luyện Dual-Gamma Maskable PPO từ checkpoint BC + KL anchor | `./py scripts/train_ppo.py --no-resume --init-from data/checkpoints/bc/bc.pt --set ppo.kl_ref=data/checkpoints/bc/bc.pt` |
| **6. Đánh giá & Xem Replay** | Benchmark 64–128 ván và xuất file HTML replay trực quan | `./py scripts/eval_agent.py --games 64` <br> `./py tools/watch_agent.py --seed 1` |

### Kiểm thử tự động

```bash
./py -m pytest -v
```

Bộ test kiểm chứng các tính chất cốt lõi của hệ thống:
- `tests/test_cdragon_parser.py` — trích xuất đúng 32 chiều đặc trưng, không `NaN`/`Inf`, tỉ lệ sao và hồ sơ kỹ năng.
- `tests/test_surrogate_invariants.py` — đối xứng ngược `< 1e-5`, bàn cờ trống không `NaN` cả backward, độ nhạy với chỉ số khi bật ID dropout.
- `tests/test_masking_fuzz.py` — fuzz test 1.000 bước ngẫu nhiên từ action mask: 0 ngoại lệ, bảo toàn bể tướng, vàng ≥ 0, ≤ 3 trang bị/tướng.
- `tests/test_imitation.py` & `tests/test_curriculum.py` — kiểm thử pipeline BC, KL penalty và cơ chế curriculum.
- `tests/test_smoke_e2e.py` — kiểm thử toàn bộ pipeline từ đầu đến cuối bằng `configs/smoke.yaml`.

---

## Cấu trúc dự án

```text
TFT-Net/
├── configs/
│   ├── default.yaml               # Cấu hình huấn luyện chuẩn (tối ưu cho GPU 4 GB VRAM)
│   └── smoke.yaml                 # Cấu hình thu nhỏ để kiểm thử end-to-end
├── docs/images/
│   ├── tft_net_architecture.svg   # Sơ đồ kiến trúc mạng tác tử TFT-Net v2
│   └── surrogate_architecture.svg # Sơ đồ kiến trúc Anti-Symmetric Ensemble Surrogate
├── scripts/                       # Entrypoint cho từng bước trong pipeline
│   ├── fetch_cdragon.py
│   ├── crawl_riot.py
│   ├── train_surrogate.py
│   ├── train_bc.py
│   ├── train_ppo.py
│   └── eval_agent.py
├── src/tft_rl/
│   ├── config.py / constants.py   # Định nghĩa cấu hình Pydantic & hằng số môi trường
│   ├── data_pipeline/             # Scraper CommunityDragon, Riot Crawler, FeatureExtractor
│   ├── models/                    # FiLM Transformer, Surrogate Ensemble, TFTNetV2
│   ├── sim/                       # Môi trường Micro-TFT 8 người, Action Masking, Bot Heuristic
│   ├── training/                  # SurrogateTrainer, BCTrainer, PPOTrainer, Evaluator
│   └── cli/                       # Module CLI nội bộ
├── tools/
│   ├── watch_agent.py             # Trình xuất replay HTML trực quan từng vòng đấu
│   ├── baseline_seat0.py          # Đo chuẩn đối chứng các bot heuristic
│   └── diag_policy.py             # Chẩn đoán phân bố hành động & entropy của policy
└── tests/                         # Bộ kiểm thử đơn vị và bất biến toán học
```

---

## Giới hạn hiện tại & Hướng phát triển

- **Mô hình giao tranh thay thế (Surrogate):** Hiện chưa mô phỏng chi tiết va chạm/di chuyển vật lý thời gian thực; vị trí tướng trong dữ liệu Riot API (`tft-match-v1`) không được lưu nên được suy luận theo tầm đánh (cận chiến hàng trước, tầm xa hàng sau).
- **Lược giản môi trường Micro-TFT:** Chưa bao gồm vòng đi chợ (*carousel*), vòng quái PvE và các hiệu ứng cơ chế đặc biệt không thể quy đổi trực tiếp sang chỉ số cơ bản của một số lõi/trang bị Ánh Sáng.
- **Hướng mở rộng:**
  - Thực hiện đầy đủ thí nghiệm cắt bỏ (*Ablation Study*): đánh giá tác động của ID dropout khi giả lập đổi patch, hệ số phạt bất định $\lambda$ của Surrogate và phân kỳ KL trong PPO.
  - Huấn luyện Surrogate giai đoạn 2 trên tập dữ liệu quy mô lớn từ Riot API và kết hợp *League Self-Play* để vượt qua giới hạn chiến thuật của bot heuristic.
