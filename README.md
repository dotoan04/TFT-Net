# TFT-RL v2 — TFT-Net + Ensemble Surrogate Combat Model

Hệ thống RL chơi Đấu Trường Chân Lý (TFT) chạy cục bộ: một tác tử **TFT-Net v2**
(Entity-Centric FiLM Transformer + Autoregressive Pointer Heads) học bằng **Dual-Gamma
Maskable PPO** trong một mô phỏng 8 người chơi, với trọng tài giao tranh là **Ensemble
Surrogate Combat Model** học từ dữ liệu thật của Riot (`tft-match-v1`).

Mục tiêu thiết kế: **không hardcode theo mùa**. Toàn bộ tướng, tộc/hệ, trang bị, lõi được
tải từ `data/processed/patch_set{N}.json` (CommunityDragon). Mạng đọc *chỉ số thực* của
tướng (Stat-Conditioned) và chỉ dùng ID tướng làm tín hiệu phụ có dropout, nên đổi patch
chỉ cần chạy lại scraper.

```
CommunityDragon ──► patch_set{N}.json ──► FeatureExtractor ──► Tensor Schema (cố định)
Riot tft-match-v1 ─► SQLite/JSONL ──────► lobbies 8 người ──► Surrogate Ensemble ─► sim/ (Micro-TFT)
                                     └──► Synthetic Anchors ─┘                        │
                                                                     TFT-Net v2 ◄── Dual-Gamma PPO
```

## Cài đặt

Yêu cầu: Python 3.11+ (khuyến nghị 3.12), GPU ≥ 4 GB VRAM (không bắt buộc), 16 GB RAM.

```bash
python3.12 -m venv .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env        # điền RIOT_API_KEY nếu muốn cào trận thật
```

> **Lưu ý môi trường:** một số launcher/sandbox ghi đè `sys.executable` của interpreter,
> làm Python không nhận diện được `.venv` (triệu chứng: `ModuleNotFoundError: No module
> named 'torch'` dù đã cài). Dùng launcher `./py` đi kèm — nó chạy interpreter của `.venv`
> và tự thêm `src/` + `site-packages` vào `PYTHONPATH`:
>
> ```bash
> ./py -m pytest -v
> ./py scripts/train_ppo.py --config configs/default.yaml
> ```

## Quy trình 5 bước

| Bước | Lệnh | Kết quả |
|---|---|---|
| 1. Dữ liệu tĩnh mùa mới nhất | `./py scripts/fetch_cdragon.py [--set-number 17] [--force]` | `data/processed/patch_set{N}.json` |
| 2. Cào trận rank Cao Thủ+ | `./py scripts/crawl_riot.py --platform vn2 --region sea` | `data/raw/riot_matches.sqlite` (+ `.jsonl`) |
| 3. Huấn luyện Surrogate | `./py scripts/train_surrogate.py` | `data/checkpoints/surrogate.pt` |
| 4. Huấn luyện TFT-Net v2 | `./py scripts/train_ppo.py` | `data/checkpoints/ppo/{latest,best}.pt` |
| 5. Benchmark | `./py scripts/eval_agent.py --games 64` | Avg Placement / Top-4 / Win rate |

Không có mạng / không có API key: thêm `--offline-synthetic` ở bước 1 để sinh patch tổng hợp
(`set 99`); bước 3 tự bỏ qua giai đoạn 2 nếu không có trận thật.

Mọi file cấu hình nhận `--config` (mặc định `configs/default.yaml`) và ghi đè nhanh bằng
`--set khoa.gia_tri=...`, ví dụ `--set ppo.lr=1e-4 --set env.n_envs=6`. `configs/smoke.yaml`
là bản thu nhỏ chạy end-to-end trong vài giây.

### Đổi patch (mỗi 2 tuần)

1. `./py scripts/fetch_cdragon.py` — chỉ tải lại khi `ETag`/`Last-Modified` đổi (hoặc `--force`).
   Scraper tự chọn set mới nhất *chơi được* (bỏ qua set chưa phát hành trên PBE).
2. `./py scripts/crawl_riot.py --game-version "<Releases/17.5>"` (tùy chọn lọc patch).
3. Huấn luyện lại surrogate (vocab ID thay đổi → `train_ppo.py` khởi tạo mạng mới từ
   surrogate; checkpoint PPO cũ không tương thích nếu số tướng/trang bị đổi).

## Tensor schema (cố định qua mọi patch)

| Tensor | Shape | Nội dung |
|---|---|---|
| `unit_cont` | `[B, 20, 32]` | 9 chỉ số (đã cộng đồ + tộc/hệ) + 14 chiều hồ sơ kỹ năng + 9 chiều mở rộng |
| `unit_ids` / `item_ids` | `[B, 20]` / `[B, 20, 3]` | ID (0 = padding) |
| `portal_vec` | `[B, 11]` | 4 hệ số tài nguyên + 3 bậc lõi + 4 cờ |
| `aug_vec` / `aug_mask` | `[B, 3, 16]` / `[B, 3]` | tier, 6 nhóm, 7 delta chỉ số, vàng, khớp tộc/hệ |
| `global_vec` | `[B, 12]` | stage, round, HP, vàng, lãi, cấp, XP, chuỗi, quân trên bàn, giới hạn, pha lõi, số người sống |
| `opp_feats` | `[B, 7, 12]` | HP, vàng ước lượng, cấp, chuỗi, sức mạnh, contested, sống, đối thủ kế tiếp, … |
| `shop_extra` | `[B, 5, 4]` | giá, số bản sao đang có, hợp tộc/hệ, đủ vàng |

7 kênh chỉ số cộng thêm (`hp, armor, mr, ad, as, crit, mana`): `ad` và `as` là **tỉ lệ trên
chỉ số gốc** (B.F. Sword = `0.10`), `crit` là tỉ lệ 0–1, `mana` là điểm phẳng. Sức mạnh phép
(AP) được quy về kênh `ad` như một chỉ số sát thương tương đương.

Vì `tft-match-v1` không lưu tọa độ, bàn cờ thật được dựng lại theo luật tầm đánh: cận chiến
(`range ≤ 1`) ở hàng 0–1, tầm xa ở hàng 2–3, trải đều 7 cột.

## Kiến trúc

* **`StatConditionedUnitEncoder`** — luồng chỉ số (MLP) + embedding trang bị + ID có cổng
  `id_gate` (0.1) với **token-level dropout p = 0.4** lúc huấn luyện.
* **`FiLMTransformerLayer`** ×3 — Pre-LN, `film_gen` khởi tạo 0; điều chế bởi
  `cond = fuse(z_portal, mean(z_aug))`.
* **`SharedBoardEncoder`** — luôn có token `[BOARD_CLS]`, bàn trống (open fort) không sinh NaN.
* **`SurrogateCombatNet`** — `solo_score_head` + cross-attention hai chiều;
  `logit(A,B) = (solo_a − solo_b) + (ψ([g_a, m_ab]) − ψ([g_b, m_ba]))` nên
  **`logit(A,B) + logit(B,A) == 0`** chính xác ở chế độ eval.
* **`SurrogateEnsemble`** (M mạng) — `safe_win_prob = clamp(mean − λ·std)` cho tác tử;
  đối thủ nhận `mean_prob`.
* **`TFTNetV2`** — chuỗi 46 token, GRUCell liên vòng (chỉ cập nhật khi sang round mới),
  3 pointer head (13 loại hành động → nguồn → đích), value head Two-Hot Symlog 51 bin
  trong [−6, 6], 2 head phụ (thắng giao tranh, thứ hạng).

Tham số: ≈ **1.0 M** với set 17 (64 tướng, 78 trang bị); smoke config ≈ 0.2 M.

### Phần thưởng dày = potential-based shaping

Các tín hiệu dày (nâng sao, ghép đồ, mốc lãi suất, số quân trên bàn) **không** phải thưởng
theo sự kiện mà là trọng số của một thế năng `phi(s)`:

```
phi(s) = w_field · quân_trên_bàn/cấp + w_item · đồ_trên_quân_ở_bàn/(3·cấp)
       + w_star  · tổng_sao_quân_ở_bàn/(3·cấp) + w_interest · bậc_lãi/5
F(s, s') = reward_scale · (phi(s') − phi(s))
```

Đây là điểm sửa quan trọng rút ra từ thực nghiệm: với thưởng theo sự kiện, tác tử tìm được
chu trình *mua → gắn đồ → bán (đồ về bench) → mua → gắn lại* để farm thưởng (12 500 lần
EQUIP trong 24 000 bước) trong khi bàn cờ trống. Với potential, mọi chu trình mua/bán/gắn
lại có tổng thưởng bằng 0.

## Hiệu năng đo được (Ryzen 5 5600H, RTX 3050 Ti 4 GB, set 17)

| Chỉ số | Giá trị |
|---|---|
| VRAM đỉnh khi train PPO | ≈ 0.85 GB |
| Forward backbone + value (CUDA Graph) | **0.5 ms** (batch 1), 0.7 ms (batch 8) |
| Forward eager đầy đủ (3 head + lấy mẫu) | ≈ 4.6 ms GPU / 2.5 ms CPU |
| Một bước thu rollout, batch 8 env (graph + head + lấy mẫu) | ≈ 2.4 ms (≈ 0.3 ms/hành động) |
| Một vòng PPO (128 bước × 8 env + 4 epoch cập nhật) | ≈ 2.0 s (≈ 800 bước/s) |
| Surrogate, batch 64 lobby (set 17) | ≈ 65 ms/bước (sinh anchor song song 4 tiến trình) |

Đo lại trên máy của bạn:

```bash
./py -c "import torch; from tft_rl.config import ModelConfig; from tft_rl.data_pipeline.feature_extractor import OBS_DIM; \
from tft_rl.models.tft_net import TFTNetV2; from tft_rl.training.evaluator import benchmark_inference; \
m = TFTNetV2(ModelConfig(num_units_vocab=64, num_items_vocab=78)); print(benchmark_inference(m, OBS_DIM, 'cuda'))"
```

## Kiểm thử

```bash
./py -m pytest -v
```

| File | Kiểm chứng |
|---|---|
| `tests/test_cdragon_parser.py` | parser CommunityDragon → đúng 32 chiều, không NaN/Inf, hồ sơ kỹ năng, tỉ lệ sao |
| `tests/test_surrogate_invariants.py` | đối xứng ngược `< 1e-5`, open fort không NaN (cả backward), độ nhạy −40% HP/AD khi bật ID dropout |
| `tests/test_masking_fuzz.py` | 1 000 bước ngẫu nhiên từ mask: 0 exception, vàng ≥ 0, ≤ 3 đồ/tướng, bảo toàn bể tướng |
| `tests/test_smoke_e2e.py` | toàn pipeline với `configs/smoke.yaml`, checkpoint save/resume, CLI chạy offline |
| `tests/test_riot_crawler.py` | rate limit, 429/`Retry-After`, backoff 5xx, lọc trận, SQLite resumable |

## Kết quả thực nghiệm đo được (chưa hội tụ)

Các lượt chạy dưới đây dùng set 17 thật, surrogate huấn luyện 400 bước × 3 mạng (chưa có
trận Riot thật → chỉ giai đoạn 1), PPO với cấu hình mặc định. Chúng cho biết pipeline học
được gì trong vài phút, **không phải** kết quả của một checkpoint đã huấn luyện đủ:

| Chạy | Bước | Return/ván (đầu → cuối) | Avg placement (train) | Eval greedy vs bot |
|---|---|---|---|---|
| Chỉ bot, thưởng theo sự kiện (trước khi sửa) | 41 k | −2.6 → −2.0 | 8.0 | 8.0 |
| Chỉ bot, shaping thế năng | 154 k | −2.6 → −1.0 | 8.0 | 8.0 |
| Chỉ bot, mã cuối cùng | 307 k | ≈ −3.0 (phẳng) | 8.0 (thỉnh thoảng 7) | 8.0 |
| **League self-play** `env.league_fraction=0.5` | 205 k | −2.6 → −1.5 | **8.0 → 5.5–6.3**, top-4 trong train tới 33 % | 8.0 |

Đọc số liệu:

* Tác tử học được phần hành vi có tín hiệu dày: mua, chi vàng, xếp **đầy bàn** (5.7 quân ở
  stage 3, 6.7 ở stage 4, trước khi sửa là 0), giữ đồ.
* Nó **chưa thắng được bot heuristic**: bot lên cấp theo lịch (cấp 6.8 ở stage 4 so với 5.8)
  và mua theo tộc/hệ, nên tác tử thua mọi giao tranh; khi chỉ đấu bot, thứ hạng là hằng số
  (8) và không còn tín hiệu kết quả để học tiếp.
* League self-play tạo ra tín hiệu tương đối (đấu với bản sao của chính nó) và thứ hạng khi
  train tăng rõ, nhưng sau 200 vòng chưa chuyển hóa thành thắng bot.
* Muốn có tác tử mạnh cần: huấn luyện dài hơn nhiều (hàng triệu bước), surrogate giai đoạn 2
  với trận Riot thật, và lịch học tăng dần (curriculum). Đây là giới hạn của mô phỏng + PPO
  từ con số 0, không phải của pipeline.

Lệnh chạy với league:

```bash
./py scripts/train_ppo.py --config configs/default.yaml --set env.league_fraction=0.5
```

## Giới hạn đã biết

* **Surrogate không phải bộ mô phỏng combat thật**: nó học tương quan giữa bàn cờ và kết quả
  từ dữ liệu trận + anchor tổng hợp (Effective HP × Effective DPS). Vị trí đứng trong dữ liệu
  thật chỉ là phỏng đoán theo tầm đánh.
* **Augment**: dữ liệu CommunityDragon không gắn nhãn bậc (Silver/Gold/Prismatic) đọc được
  bằng máy; bậc được suy từ hậu tố tên (`I/II/III`, `Crown`, `Heart`), mặc định Gold.
  Nhiều biến số của tộc/hệ/lõi bị băm (`{hex}`) nên không quy về chỉ số được (bonus = 0).
* **Mô phỏng Micro-TFT** lược bỏ: vòng đi chợ (carousel), PvE, trang bị artifact/radiant/hỗ
  trợ (không có `composition`), hiệu ứng đặc biệt của từng trang bị/lõi ngoài chỉ số.
* **Bot heuristic khá mạnh** so với tác tử mới khởi tạo; chưa có curriculum làm yếu dần đối thủ.
* Ghế league chọn lõi bằng bot `tempo` (chính sách snapshot chỉ quyết định hành động thường).

## Cấu trúc thư mục

```
src/tft_rl/
├── config.py / constants.py
├── data_pipeline/   cdragon_scraper, riot_crawler, patch_schema, feature_extractor, dataset
├── models/          layers, surrogate, tft_net
├── sim/             entities, bots, masking, micro_tft_env, vec_env
└── training/        surrogate_trainer, ppo_trainer, evaluator
```
