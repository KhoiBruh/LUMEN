# Báo cáo Thực nghiệm Gói 1: LUMEN 50M Core-Heavy + 80M Engram + Anchored SemanticPredictor (NVIDIA L4 24GB)

**Ngày:** 2026-12-26  
**Phần cứng:** 1× NVIDIA L4 24GB (BF16, TF32 matmul+cuDNN, `torch.compile`, `PrefetchSampler` + `_PinnedRing`)  
**Kiến trúc:** `50.93M` active Core-Heavy (`d_lang=384` gọn nhẹ 2 Enc + 3 Dec; **`d_core=768`, 4 tầng × 6 vòng lặp = 24 tầng suy luận hiệu dụng**; `ContextMemory`, `FastWeightCrossRead`, `Ouro Router`, `MTP K=5`, `SemanticPredictor` 0% chi phí inference) + `79.92M` sparse Engram (`80.72M` tổng) = **`130.85M` tổng tham số** (`383.8M FLOPs/byte`).

---

## 1. Tiến trình 4 giai đoạn thực tế trên L4 (Tổng: 3 giờ 57 phút)

| Giai đoạn | Config | Đóng băng / Tắt lõi | Trainable | Peak VRAM | Tốc độ (L4) | Thời gian | Dữ liệu & Bước | Kết quả cuối |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **1A** Base Pretrain | `configs/lumen_50m_chat_1a_pretrain.toml` | Tắt Engram, ContextMem, FastMem, Ouro, MTP, Semantic + `active_loops=3` | 46.86M | 10.85 GB | ~99.6 kB/s (steady 104) | 65m 57s | FineWeb-Edu 6.000 bước (393 MB) | `val_bpb = 1.2953` |
| **1B** Align + Semantic | `configs/lumen_50m_chat_1b_align.toml` | Mở đủ 6 loop (24 tầng) + ContextMem + FastMem + Ouro + MTP + **`SemanticPredictor` (`w=0.02`)**; vẫn tắt Engram | 50.13M | 12.23 GB | ~45.4 kB/s (steady 52) | 72m 09s | FineWeb-Edu + BGE-128B 3.000 bước (197 MB) | **`val_bpb = 1.2268`** · `sem_acc@1 = 22.5%` · `sem_cos = 0.536` |
| **2K** Fast Knowledge-Fill | `configs/lumen_50m_chat_2_kfill.toml` | `kfill_with_head`: **đóng băng 100% Encoder + 24 tầng Core** trong `torch.no_grad()` | 80.82M | **10.05 GB** | ~107.2 kB/s (steady 111) | 51m 13s | Simple-Wiki 50% + Wiki 35% + Cosmo 15%, 5.000 bước (328 MB) | **`val_bpb = 1.2028`** (−0.0702 BPB!) · `engram gate_rms = 0.808` |
| **3S** Clean SFT | `configs/lumen_50m_chat_3_sft.toml` | `sft_freeze_pkm`: **đóng băng bảng Engram 80M + key**, train 50.53M active + gate/value + MTP | 50.53M | 12.37 GB | ~46.0 kB/s (steady 54) | 47m 24s | 77.409 hội thoại sạch (Dolly + Everyday + filtered OpenHermes & SysChats), 2.000 bước (131 MB) | **`val_bpb = 0.8583`** · `train_bpb = 0.7962` |

---

## 2. Đối chứng trực tiếp 50M vs 20M (`lumen.chat_eval`)

| Mô hình | Active / Static | Raw Fact BPB ↓ | Raw Exact (eval / greedy) ↑ | Chat Fact BPB ↓ | Chat Mem BPB ↓ (Gain ↑) | Mem Exact ↑ | Decode B/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **20m_final** (`3c_polish`) | 20.9M / 80.5M | 1.443 | 15.0% / 15.0% | 1.454 | 0.089 (+2.304) | 100.0% | 60.5 |
| **50m_1b_base** | 50.9M / 80.7M | 1.536 | 25.0% | 1.597 | 0.366 (+1.992) | 83.3% | 62.4 |
| **50m_2_kfill** | 50.9M / 80.7M | 1.493 | 20.0% | 1.596 | 0.354 (+1.914) | 83.3% | 62.9 |
| **50m_3_sft** | **50.9M / 80.7M** | **1.235** | **25.0% / 30.0% (6/20)** | **1.121** | **0.084 (+2.442)** | **100.0%** | 59.7 |

- **MTP Self-Speculative Decoding (`50m_3_sft`, `K=5`):** đạt **`4.07 B/step`**, tỷ lệ chấp nhận nháp **`62.8%`** (`60.6 B/s` eager trên L4).
- **6/20 sự kiện đúng tuyệt đối ở greedy completion:** `Paris`, `Jupiter`, `Shakespeare`, `Einstein`, `carbon dioxide`, `Leonardo da Vinci` (gấp đôi bản 20M là 3/20; câu đổ bộ Mặt Trăng cũng đoán sát `1967` vs `1969`).

---

## 3. Nhận xét & Đánh giá thẳng thắn

1. **Bước nhảy rất rõ khi nâng lõi lên 50M Core-Heavy + `SemanticPredictor` (`w=0.02`):**
   - Stage 1B đạt **`val_bpb = 1.2268`** (vượt mốc `1.2624` của `lumen_50m_v6_mtp` trong repo tới **−0.0356 BPB**), trong khi `SemanticPredictor` đạt **`acc@1 = 22.5%`**, **`cos = 0.536`** mà không ảnh hưởng tới byte BPB.
   - Stage 2 Knowledge-Fill đóng băng lõi đạt bước nhảy mạnh nhất từ trước đến nay: **`−0.0702 BPB`** (`1.2730 → 1.2028`) chỉ trong 51 phút với **10.05 GB VRAM**.
   - So với bản 20M tốt nhất (`20m_final`), bản 50M vượt trội toàn diện: **Raw Fact BPB giảm −0.208 (`1.443 → 1.235`)**, **Chat Fact BPB giảm −0.333 (`1.454 → 1.121`)**, **Greedy Factual Exact tăng gấp đôi (`15% → 30%`)**, và **Chat Memory Gain tăng lên `+2.442` (`100% exact`)**.
2. **Hạn chế còn lại khi hội thoại mở ở mức 50M:**
   - Ở các câu chào và câu hỏi ngắn (`temp=0.4`), mô hình phản hồi gọn và dừng `EOT` chuẩn (`"Hello! How can I help you today?"`), nhưng trong hội thoại dài nhiều lượt vẫn dễ bị lặp câu (khi `rep_penalty=1.15–1.2` chưa đủ mạnh ở mức byte) hoặc nhiễm giọng bài tập toán/code từ `openhermes` ở `temperature=0.7`.
   - Tổng thời gian trọn bộ 4 giai đoạn chỉ **3 giờ 57 phút** trên 1 GPU L4, khẳng định hướng kiến trúc **Core-Heavy + tắt lõi phụ Stage 1A + Knowledge-Fill đóng băng lõi + SemanticPredictor nhẹ** scale lên rất hiệu quả.

---

## 4. Lệnh chạy chat trực tiếp

```bash
python -m lumen.chat configs/lumen_50m_chat_3_sft.toml runs/lumen_50m_chat_3_sft/model.safetensors --temperature 0.4 --rep-penalty 1.2
```
