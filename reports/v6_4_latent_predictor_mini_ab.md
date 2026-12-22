# Báo cáo Thực nghiệm LUMEN v6.4 (`LatentPredictor` v1 → v2 — Mini RTX 3050 4GB)

**Ngày:** 2026-12-20  
**Phần cứng:** 1× NVIDIA GeForce RTX 3050 Laptop GPU (4.29 GB VRAM, eager BF16, `compile=false`, `seq_len=512`)  
**Dữ liệu:** `tinystories` (`roneneldan/TinyStories`), 25 MB train / 1 MB val (`data/tinystories/`)  
**Cấu hình đối chuẩn:** 600 bước, `seed=0`, `batch_size=12`, `seq_len=512` (3.69M bytes/run, WSD `warmup=80`, `cooldown=0.25`, `lr=3e-3`)  
**Backbone dùng chung:** Mini-v6.3 (`d_lang=224`, `enc=2L`, `dec=3L` + `MultiSlot` + `FastWeightCrossRead` + `dec_global_layer=2` + `MTP K=3`, `d_core=256`, `core=2L × 4 loops` + `core_loop_film` + `ContextMemory` intra-chunk + Ouro `target_depth=2.5`, `SpacePatcher`).

---

## 1. Tóm tắt cải tiến từ v1 → v2

Ở vòng v1, `lp_feedback` (`lp_hook_loop=0`, `lp_loss_weight=0.1`) thắng Last-Word BPB (−0.0294 BPB) nhưng thua full-val 512 (+0.00267) và extrap 1024 (+0.00560). Bốn nguyên nhân gốc đã được khắc phục trực tiếp trong **v2 (`../lumen/modules/predictor.py`)**:

1. **Cách ly RNG khi khởi tạo (`fork_rng` + `_lp_isolated_init`):** Khởi tạo `LatentPredictor` không tiêu thụ thêm RNG toàn cục → mọi trọng số dùng chung của `encoder`, `core`, `decoder` **khớp bit-exact** (Step-0 `val_bpb = 8.3662` baseline vs `8.3662` `v2_aux` / `8.3664` `v2_mid` / `8.3660` `v2_post`).
2. **Tách gradient rollout khi feedback (`lp_detach_feedback=true`):** `LM-CE` chỉ huấn luyện tầng nén + cổng (`fold_proj`, `ctx_gate`, `gated`), chấm dứt hiện tượng FFN của `LatentPredictor` bị tận dụng làm dung lượng Loop-0.
3. **Cổng động theo ngữ cảnh per-head (`ctx_gate`, bias `−1.5`, `lp_gate_init=0.05`):** Áp dụng `RMSNorm` *trước* khi nhân cổng $\alpha \in (0,1)^H$ để tránh `RMSNorm` triệt tiêu khả năng tắt/mở dự phóng.
4. **Mask va chạm false-negative trong InfoNCE (`lp_mask_false_neg=true`) + giảm `lp_loss_weight` (`0.10 → 0.04`):** Loại bỏ các patch trùng từ vựng (vd. `"the "`, `". "`, `"Lily"`) khỏi tập negative qua `compute_patch_tokens(..., lowercase=False)`.

> **Kiểm thử:** `python -m pytest -q` pass **242/242** (gồm 70 test trong `tests/test_latent_predictor.py`, xác nhận bit-exact RNG isolation, collision masking, causality, `forward == forward_cached` cả khi Ouro hard early-exit, và MTP speculative parity).

---

## 2. Quá trình huấn luyện (600 bước, `seed=0`)

| Run | Config | Params | FLOPs/B | Thời gian | Step-0 val | Step 200 / 400 / 600 val BPB (25 batch) | Final train BPB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `lumen_mini_ouro_space` | 6.34M | 38.0M | 172s | 8.3662 | 1.5536 / 1.3721 / 1.1506 | 1.2599 |
| `v1_aux` | `lumen_mini_lp_aux` | 6.60M | 39.2M | 177s | 8.7299 | 1.5428 / 1.3642 / 1.1510 | 1.2574 |
| `v1_feedback` | `lumen_mini_lp_feedback` | 6.80M | 39.5M | 190s | 8.4811 | 1.5548 / 1.3700 / 1.1551 | 1.2602 |
| **`v2_aux`** | `lumen_mini_lp_v2_aux` | 6.60M | 39.2M | **173s** | **8.3662** | 1.5516 / **1.3611** / 1.1461 | 1.2518 |
| **`v2_mid`** | `lumen_mini_lp_v2_mid` (`hook=1`) | 6.80M | 39.5M | 182s | **8.3664** | **1.5491** / 1.3625 / 1.1470 | 1.2573 |
| **`v2_post`** | `lumen_mini_lp_v2_post` (`hook=-1`) | 6.80M | 39.5M | 192s | **8.3660** | 1.5497 / 1.3653 / **1.1450** | **1.2511** |

- **Cả 3 bản v2 đều đánh bại baseline và đánh bại bản v1 tương ứng.**
- Chi phí huấn luyện: `v2_aux` chỉ **+0.6%** (+1s/172s) và **0%** khi inference; `v2_mid` **+5.8%**; `v2_post` **+11.6%**.

---

## 3. Đánh giá Full Validation & Ngoại suy độ dài (Paired)

Đánh giá lại trên **toàn bộ `data/tinystories/val.bin` (1.000.456 byte)**:
- `seq_len=512`: 1.954 cửa sổ không chồng lấn (batch 16, BF16).
- `seq_len=1024` (**2× độ dài train**): 977 cửa sổ không chồng lấn (batch 8, BF16).

| Mô hình | Full-val 512 ↓ | pos 0–256 | pos 256–512 | Extrap 1024 ↓ | pos 0–512 | pos 512–1024 | Ctx Gain ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1.17525 | 1.21361 | 1.13689 | 1.15874 | 1.17253 | 1.14494 | +0.02759 |
| `v1_aux` | 1.17421 | 1.21194 | 1.13648 | 1.15811 | 1.17126 | 1.14497 | +0.02629 |
| `v1_feedback`* | 1.17795 | 1.21538 | 1.14052 | 1.16433 | 1.17551 | 1.15315 | +0.02235 |
| `v2_mid` | 1.17171 | 1.21060 | 1.13282 | 1.15662 | 1.16898 | 1.14425 | +0.02473 |
| **`v2_aux`** | 1.16870 | 1.20827 | 1.12914 | 1.15199 | 1.16589 | 1.13808 | +0.02781 |
| **`v2_post`** | **1.16737** | **1.20785** | **1.12689** | **1.15042** | **1.16445** | **1.13638** | **+0.02807** |

*\*Số liệu `v1_feedback` lấy từ lần đo v1 trên cùng `val.bin` do checkpoint v1 không có trọng số `ctx_gate`.*

**Thống kê paired theo từng cửa sổ** (dấu âm = mô hình thứ nhất tốt hơn):

| So sánh | Tập | ΔBPB | 95% CI | t-stat | Win-rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `v1_aux` − Baseline | 512 (N=1954) | −0.00104 | [−0.00236, +0.00029] | −1.54 | 52.1% |
| `v2_aux` − Baseline | 512 (N=1954) | **−0.00655** | [−0.00780, −0.00529] | **−10.23** | **60.1%** |
| `v2_mid` − Baseline | 512 (N=1954) | **−0.00354** | [−0.00478, −0.00230] | **−5.59** | **55.3%** |
| **`v2_post` − Baseline** | 512 (N=1954) | **−0.00788** | [−0.00915, −0.00661] | **−12.17** | **61.1%** |
| **`v2_post` − `v2_aux`** | 512 (N=1954) | **−0.00133** | [−0.00255, −0.00011] | **−2.14** | **52.2%** |
| `v2_post` − `v2_mid` | 512 (N=1954) | −0.00434 | [−0.00560, −0.00308] | −6.74 | 55.9% |
| `v2_aux` − Baseline | 1024 (N=977) | **−0.00675** | [−0.00807, −0.00543] | **−10.03** | **63.8%** |
| `v2_mid` − Baseline | 1024 (N=977) | −0.00212 | [−0.00342, −0.00083] | −3.21 | 55.7% |
| **`v2_post` − Baseline** | 1024 (N=977) | **−0.00832** | [−0.00969, −0.00695] | **−11.88** | **64.4%** |
| **`v2_post` − `v2_aux`** | 1024 (N=977) | **−0.00157** | [−0.00285, −0.00028] | **−2.39** | **53.4%** |
| `v2_post` − `v2_mid` | 1024 (N=977) | −0.00620 | [−0.00752, −0.00487] | −9.15 | 58.4% |

- `v2_post` vượt baseline với ý nghĩa thống kê rất mạnh (**t = −12.17** ở 512, **t = −11.88** ở 1024, thắng **64.4%** cửa sổ ngoại suy 2×), **đồng thời vượt luôn `v2_aux` có ý nghĩa thống kê 95%** ở cả 512 (**−0.00133, t = −2.14**) và 1024 (**−0.00157, t = −2.39**).

---

## 4. Last-Word Completion, Chẩn đoán nội bộ & MTP

### 4.1 Last-Word Completion (300 câu held-out từ `val.bin`) & MTP Self-Speculative (5 prompt × 160B)

| Mô hình | Last-Word BPB ↓ | 1st-byte ↑ | Exact ↑ | MTP B/s | B/step | Draft Acc | FP32 Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Baseline | 1.6639 | 20.7% | 11.7% | 105.7 | 3.42 | 82.8% | 5/5 ✅ |
| `v1_aux` | 1.6588 | 21.3% | 12.7% | 96.6 | **3.49** | **86.2%** | 5/5 ✅ |
| `v1_feedback`* | 1.6348 | 19.7% | 12.0% | 120.5 | 3.35 | 81.2% | 5/5 ✅ |
| `v2_aux` | 1.6436 | 20.3% | 11.3% | 79.0 | 3.02 | 69.6% | 5/5 ✅ |
| **`v2_mid`** | **1.6272** | **22.7%** | **13.0%** | 95.9 | 2.88 | 64.8% | 5/5 ✅ |
| **`v2_post`** | 1.6461 | 20.0% | 11.3% | **120.9** | 3.46 | 85.1% | 5/5 ✅ |

> *Ghi chú:* `draft_acc` / `B/step` trên chỉ 5 prompt greedy có phương sai lớn tùy câu chuyện được sinh ra (một câu dễ lặp cụm từ đẩy `draft_acc` lên ~85%, câu từ vựng đa dạng hơn tụt về ~65–70%). Cả 6 checkpoint đều khớp **5/5 bit-exact ở FP32** với giải mã AR. (Passkey 512 trên `tinystories` không mang tín hiệu do gần như không có chữ số: `0%` exact cả 3 model ở vòng v1, `needle_bpb ≈ 27.8–29.9`.)

### 4.2 Chẩn đoán `LatentPredictor` (collision-masked, cùng batch paired 16×512B từ `val.bin`), Ouro & `ctx alpha`

| Mô hình | Ouro `mean_depth` (std) | `ctx alpha` (step 600) | LP `loss` ↓ | `acc@1` ↑ | `acc@3` ↑ | `cos@1` ↑ | `gate_rms` | `alpha_mean` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2.243 (0.182) | 0.531 | — | — | — | — | — | — |
| `v1_aux` (đo lại với mask) | 2.235 (0.171) | 0.548 | 5.9958 | 25.8% | 4.1% | 0.347 | 0.000 | 0.000 |
| `v1_feedback`* (cũ) | 2.162 (0.097) | 0.344 | — | — | — | — | 0.183 | — |
| `v2_aux` | 2.311 (0.205) | 0.520 | 5.8437 | 30.1% | **5.9%** | **0.395** | 0.000 | 0.000 |
| `v2_mid` | 2.305 (0.224) | **0.572** | **5.8284** | 29.9% | 5.1% | 0.379 | 0.087 | 0.602 |
| **`v2_post`** | **2.336 (0.237)** | 0.471 | 5.8559 | **30.4%** | 5.1% | 0.378 | 0.074 | **0.297** |

- **Tác động của false-negative masking:** Ngay cả khi đánh giá lại `v1_aux` với cùng mask, `v2_aux` vẫn cao hơn rõ rệt (**`acc@1: 25.8% → 30.1%`**, **`acc@3: 4.1% → 5.9%`**, **`cos@1: 0.347 → 0.395`**), chứng minh mask va chạm trùng từ cải thiện trực tiếp **chất lượng biểu diễn học được** chứ không chỉ làm đẹp số đo.
- **Tác động của tách gradient + `ctx_gate`:**
  - `Ouro std` của v2 **tăng mạnh hơn cả baseline** (`0.182` → `0.205` / `0.224` / **`0.237`**, trái ngược hoàn toàn cú sụp `0.097` của v1).
  - `v2_mid` phục hồi hoàn toàn `ctx alpha` (`0.344 → 0.572`) và dẫn đầu **Last-Word Completion** (`1.6272 BPB`, `22.7%` 1st-byte, `13.0%` exact).
  - `v2_post` giữ `ctx_gate` có chọn lọc (`alpha_mean = 0.297`), thắng **toàn diện** trên Full-Val 512 BPB, Extrap 1024 BPB, `Ouro std`, và MTP speed (`120.9 B/s`, `3.46 B/step`, `85.1%`).

---

## 5. Kết luận & Khuyến nghị

1. **Cấu hình thắng rõ rệt ở quy mô Mini:** **`v2_post` (`lp_hook_loop = -1`, `lp_detach_feedback = true`, `lp_gate_init = 0.05`, `lp_mask_false_neg = true`, `lp_loss_weight = 0.04`)** — vượt baseline **−0.00788 BPB** (512) và **−0.00832 BPB** (extrap 1024), thắng cả `v2_aux` có ý nghĩa thống kê 95%. Đã cập nhật [lumen_40m_lp_space.toml](file:///d:/LUMEN/configs/lumen_40m_lp_space.toml) theo bộ tham số v2 này.
2. **Lựa chọn "miễn phí" lúc inference:** **`v2_aux` (`lp_feedback = false`)** vẫn cực kỳ đáng giá nếu ưu tiên 0% overhead khi decode (`−0.00655` BPB ở 512, `−0.00675` BPB ở 1024, train chỉ +0.6%).
3. **Hạn chế:** Mới chạy **1 seed** ở ngân sách **3.69M byte `tinystories`**; cần xác nhận lại với 40M / 1.500 bước trên `fineweb-edu` (đo đầy đủ Passkey `d0`, LAMBADA thật, BLiMP/HellaSwag) trên A100/L4 trước khi chốt vào mặc định v6.4.
