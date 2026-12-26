# Báo cáo Thực nghiệm A/B/C: NTP Thuần vs Hybrid EMA-JEPA vs JEPA-First (LUMEN 20M, NVIDIA L4)

**Ngày:** 2026-12-26  
**Phần cứng:** 1× NVIDIA L4 24GB (BF16, `torch.compile`, `batch_size=32`, `seq_len=2048`)  
**Dữ liệu:** `fineweb-edu` (500 MB train / 4 MB val)  
**Backbone dùng chung:** `d_lang=384` (2 Enc + 3 Dec), `d_core=512` (2 Core × `active_loops=3`), `SpacePatcher`, `bypass_*=true`, `lr=3e-3` (WSD).

---

## 1. Bảng so sánh trực tiếp 3 nhánh

| Nhánh | Config | Tốc độ steady-state | Peak VRAM | Bước (JEPA + NTP) | Tổng dữ liệu | Tổng thời gian | Val BPB (40 batch) | Đánh giá vs Control |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Control (Stage 1A NTP)** | `lumen_20m_chat_1a_pretrain.toml` | `185 kB/s` (`0.354 s/step`) | 13.46 GB | 0 + 1.500 | 98.3 MB | **698s** | **1.4772** | **Thắng cả 2 tiêu chí (dữ liệu & thời gian)** |
| Control @ 500 bước | *(cùng run)* | `185 kB/s` | 13.46 GB | 0 + 500 | 32.8 MB | 329s | 1.6653 | Mốc tham chiếu 500 bước |
| Control @ 1.000 bước | *(cùng run)* | `185 kB/s` | 13.46 GB | 0 + 1.000 | 65.6 MB | 512s | **1.5410** | Mốc tham chiếu 1.000 bước |
| **Hướng A (Hybrid EMA-JEPA)** | `lumen_20m_jepa_a_hybrid.toml` | `157 kB/s` (`0.418 s/step`) | 14.87 GB | 1.500 (chung) | 98.3 MB | 813s | 1.4834 (paired `1.4911`) | +0.0062 BPB, chậm hơn 16.6% |
| **Hướng B1 (Pure JEPA, tắt Decoder)** | `lumen_20m_jepa_b1_pretrain.toml` | **`280 kB/s`** (`0.234 s/step`) | **9.08 GB** | 1.000 + 0 | 65.5 MB | **355s** | `jepa_loss 1.9122` (`acc@1 76.6%`) | **Nhanh hơn 1.51×**, giảm **33% VRAM** |
| **Hướng B1+B2 @ 500 NTP** *(cùng dữ liệu 98.3 MB)* | `lumen_20m_jepa_b2_decode.toml` | B1 `280` → B2 `150 kB/s` | 9.08 → 14.99 GB | 1.000 + 500 | 98.3 MB | 604s | 1.6950 | Thua Control@1500 **+0.218 BPB** (thua cả Control@500 `1.6653`) |
| **Hướng B1+B2 @ 1.000 NTP** *(cùng thời gian ~13.8m)* | `lumen_20m_jepa_b2_decode.toml` | B1 `280` → B2 `150 kB/s` | 9.08 → 14.99 GB | 1.000 + 1.000 | 131.1 MB | 829s | 1.5580 (paired `1.5599`) | Thua Control@1000 `1.5410` (**+0.017 BPB**), thua Control@1500 `1.4772` (**+0.081 BPB**) |

---

## 2. Phân tích nguyên nhân

1. **Tại sao Hướng B (JEPA-First không Decoder) chạy nhanh hơn 1.51× nhưng thua khi gắn Decoder:**
   - Khi bỏ `ByteDecoder` ở B1, throughput tăng lên **`280 kB/s`**, VRAM giảm còn **`9.08 GB`**, và nhánh JEPA học dự đoán concept rất nhanh (`jepa_val_loss: 5.99 → 1.91`, `acc@1: 0.4% → 76.6%`, `acc@4: 32.4%`).
   - Tuy nhiên, ngay khi bật `ByteDecoder` ở B2, `lp_loss` bật ngược từ **`1.91 → 3.73`** (`acc@1` tụt từ `76.6% → 59.7%`). Điều này cho thấy biểu diễn mà JEPA thuần tự hội tụ cùng EMA Target Encoder tối ưu cho tính mượt ngữ cảnh cục bộ nhưng **không bảo toàn đủ chi tiết byte/từ vựng/cú pháp** mà `ByteDecoder` cần — khiến gradient Cross-Entropy phải xây lại biểu diễn của `Encoder + Core` gần như từ đầu.
2. **Tại sao Hướng A (`EMA-JEPA`, `lp_loss_weight=0.08`) thua nhẹ Control (`+0.0062 BPB`), khác với `LatentPredictor v2_post` (`raw` target, `lp_loss_weight=0.04`) ở v6.4:**
   - Target EMA của `ByteEncoder` (có local attention 256 byte) cộng trọng số cao (`0.08`) kéo gradient của `ByteEncoder` sang mục tiêu tự nhất quán EMA (tốn thêm ~16.6% thời gian chạy EMA Encoder) và làm mờ nhẹ tín hiệu byte-level.
   - Ngược lại, `LatentPredictor v2_post` dùng `lp_target_mode="raw"` (target hoàn toàn context-free, 0 chi phí EMA Encoder) với trọng số nhẹ `lp_loss_weight=0.04` từng thắng baseline `−0.0079 BPB` trong `reports/v6_4_latent_predictor_mini_ab.md`.

---

## 3. Kết luận thực tế cho LUMEN Chatbot

- **Không nên dùng JEPA-First bỏ Decoder** để pretrain chatbot sinh chữ: tốc độ tăng 1.51× ở pha JEPA không chuyển hóa thành chất lượng giải mã tốt hơn ở cùng lượng dữ liệu hay cùng thời gian.
- **Lựa chọn tối ưu nhất đã kiểm chứng trên L4:**
  - Giữ **Stage 1A NTP thuần + tắt toàn bộ lõi phụ + `active_loops = 3`** (`185 kB/s`, đạt `1.4772 BPB` ở 1.500 bước).
  - Nếu muốn thêm tín hiệu dự phóng concept để cải thiện hiệu quả dữ liệu mà gần như không tốn thêm thời gian, dùng **`LatentPredictor v2_post` (`lp_target_mode = "raw"`, `lp_infonce_mode = "sample"`, `lp_loss_weight = 0.04`)** ở Stage 1B thay vì EMA-JEPA trọng số lớn.
