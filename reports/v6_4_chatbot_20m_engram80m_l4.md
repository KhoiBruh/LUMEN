# Báo cáo Thực nghiệm Pipeline Chatbot 4 Giai đoạn: LUMEN 20M Active + 80M Engram (NVIDIA L4 24GB)

**Ngày:** 2026-12-26  
**Phần cứng:** 1× NVIDIA L4 24GB (BF16, TF32 matmul+cuDNN, `torch.compile`, `PrefetchSampler` + `_PinnedRing`)  
**Kiến trúc:** `20.88M` active (`d_lang=384`, 2 Enc + 3 Dec, `d_core=512`, 2 Core × 6 Ouro loops, `ContextMemory`, `FastWeightCrossRead`, `MTP K=5`) + `79.92M` sparse Engram (`80.45M` tổng, `2.50M` hàng × `head_dim=32`) = **`100.80M` tổng tham số** (`145.5M FLOPs/byte`).

---

## 1. Thiết kế phân giai đoạn (Tắt lõi thừa + Nạp tri thức tĩnh nhanh)

| Giai đoạn | Config | Chiến lược đóng băng / tắt lõi | Trainable | Peak VRAM | Tốc độ (L4) | Thời gian | Dữ liệu & Bước | Val BPB cuối |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **1A** Base Pretrain | `configs/lumen_20m_chat_1a_pretrain.toml` | `bypass_static_memory`, `bypass_context_memory`, `bypass_fast_mem`, `bypass_router`, `mtp=0`, `active_loops=3` | 18.60M | 13.46 GB | ~164 kB/s (steady 188) | 30m 40s | FineWeb-Edu 4.500 bước (295 MB) | **1.3656** |
| **1B** Core Align | `configs/lumen_20m_chat_1b_align.toml` | Mở đủ 6 loop + ContextMem + FastMem + Ouro + MTP; vẫn **tắt Engram 80M** | 20.35M | 15.61 GB | ~70 kB/s (steady 81) | 39m 10s | FW 75% + Wiki 25%, 2.500 bước (164 MB) | **1.2815** |
| **2K** Fast Knowledge-Fill | `configs/lumen_20m_chat_2_kfill.toml` | `kfill_with_head`: **đóng băng 100% Encoder + 6 loop Core** trong `torch.no_grad()`, tắt MTP & Ouro aux | 80.55M | **9.52 GB** | ~154 kB/s (steady 178) | 32m 21s | Wiki 60% + Cosmo 25% + FW 15%, 4.500 bước (295 MB) | **1.2319** |
| **2B** Simple-Wiki KFill | `configs/lumen_20m_chat_2b_kfill_wiki.toml` | Giữ `kfill_with_head` bơm toàn bộ Simple English Wikipedia vào bảng Engram 80M | 80.55M | **9.52 GB** | ~158 kB/s (steady 178) | 21m 23s | Simple-Wiki 75% + Wiki 25%, 3.000 bước (197 MB) | **1.2179** |
| **3B** Multi-Turn SFT | `configs/lumen_20m_chat_3b_sft.toml` | `sft_freeze_pkm`: **đóng băng bảng Engram 80M + key**, train 20.62M active + gate/value (assistant-only mask) | 20.62M | 15.79 GB | ~79 kB/s | 27m 55s | OpenHermes 45% + SysChats 25% + UltraChat 20% + Everyday 10%, 2.000 bước (131 MB) | **0.9197** |
| **3C** Clean Polish SFT | `configs/lumen_20m_chat_3c_polish.toml` | `sft_freeze_pkm`: lọc bỏ câu rập khuôn `"As an AI..."`, thêm Dolly-15k người viết + system prompt LUMEN | 20.62M | 15.79 GB | ~72 kB/s | 9m 21s | Dolly-15k + Everyday×3 + Filtered OpenHermes, 600 bước (39 MB) | **0.8511** |

Tổng thời gian toàn pipeline (kể cả vòng tinh chỉnh 2B + 3C): **~2 giờ 40 phút** trên 1 GPU NVIDIA L4.

---

## 2. Kết quả đối chứng `lumen.chat_eval` theo từng giai đoạn

| Mốc | Active / Static | Raw Fact BPB ↓ | Raw Exact ↑ | Chat Fact BPB ↓ | Chat Mem BPB ↓ (Gain ↑) | Mem Exact ↑ | Decode B/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1b_base** | 20.9M / 80.5M | 1.930 | 10.0% | 1.960 | 0.405 (+2.030) | 66.7% | 62.9 |
| **2_kfill** | 20.9M / 80.5M | 1.839 | 10.0% | 1.912 | 0.371 (+1.919) | 66.7% | 69.3 |
| **2b_kfill** | 20.9M / 80.5M | 1.756 | 15.0% | 1.851 | 0.347 (+2.002) | 66.7% | 73.0 |
| **3b_sft** | 20.9M / 80.5M | 1.500 | **20.0%** | 1.508 | 0.106 (+2.272) | **100.0%** | 70.2 |
| **3c_polish** | 20.9M / 80.5M | **1.445** | 15.0% | **1.453** | **0.090 (+2.299)** | **100.0%** | **74.6** |

- **MTP Self-Speculative Decoding (`3c_polish`, `K=5`):** đạt **`75.5 B/s`** eager trên L4, **`3.49 B/step`**, tỷ lệ chấp nhận nháp **`51.1%`**.

---

## 3. Nhận xét & Bài học thực nghiệm

1. **Tắt lõi thừa & nạp tri thức tĩnh nhanh hoạt động vượt kỳ vọng:**
   - Stage 1A đạt **~188 kB/s** (nhanh hơn bản 40M đầy đủ >4×), đưa lõi 20M tới `1.2815 BPB` sau Stage 1B (tiệm cận bản 50M).
   - Stage 2 + 2B (`kfill_with_head`) chạy **~178 kB/s** chỉ với **9.52 GB VRAM** (nhanh gấp 2.2× train toàn mô hình), giảm **`−0.174` Raw Fact BPB** và **`−0.056` Val BPB** hoàn toàn bằng cách bơm tri thức vào bảng 80M Engram trong khi lõi chính đóng băng 100%.
   - Stage 3 (`sft_freeze_pkm`) không gây quên tri thức mà còn khai thác tốt hơn bảng Engram đã đóng băng (`Raw Fact BPB: 1.930 → 1.445`, `Chat Fact BPB: 1.960 → 1.453`) và nâng **trí nhớ hội thoại đa lượt lên 100.0% (6/6)**.
2. **Giới hạn thực nghiệm của lõi chính 20M:**
   - Lõi 20M đủ để tạo phản hồi trôi chảy, chào hỏi chuẩn (`"Hello! How can I help you today?"`, dừng đúng `EOT`), nhớ thông tin người dùng đa lượt (`"My name is Alex and I live in Seattle."`) và đạt tốc độ sinh nhanh.
   - Tuy nhiên, ở ngưỡng **20M active**, mô hình vẫn còn ảo giác tri thức ở câu hỏi mở (trả lời đúng một số sự kiện như `Jupiter`, `Shakespeare`, `carbon dioxide`, `Leonardo da Vinci` nhưng còn sai ở nhiều câu hỏi thủ đô/khoa học khác) và đôi khi lặp ý hoặc lệch chủ đề khi hội thoại dài.
   - **Hướng tiếp theo:** Giữ nguyên pipeline 4 giai đoạn đã chứng minh hiệu quả này (`1A bypass → 1B align → 2K frozen-core Knowledge-Fill → 3S frozen-table SFT`) và nâng lõi chính lên **40M–80M active** (kết hợp bảng Engram 80M–160M) để nâng trần suy luận và độ tin cậy tri thức cho chatbot thực thụ.

---

## 4. Cách chạy chat thử trực tiếp

```bash
python -m lumen.chat configs/lumen_20m_chat_3c_polish.toml runs/lumen_20m_chat_3c_polish/model.safetensors --temperature 0.4 --rep-penalty 1.2
```
