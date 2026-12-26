# Báo cáo Thực nghiệm: LUMEN 55M Hybrid Reasoning (Ouro + LatentPredictor + `<think>`) + Selective Continual Learning (NVIDIA L4)

**Ngày:** 2026-12-26  
**Kiến trúc:** `55.08M` active (`50.93M` Core-Heavy 24 tầng hiệu dụng + **`4.15M` `LatentPredictor v2` `lp_feedback=true`** gắn sạch bằng `init_strict=false`) + `80.72M` Engram tĩnh = **`135.00M` tổng tham số**.  
**Điểm mới:** Huấn luyện tiếp tục có chọn lọc theo ngưỡng bất ngờ (**Surprisal-Gated Selective Loss**: giảm 95% gradient trên byte đã thuộc `BPB < floor`) + dữ liệu đọc hiểu gắn ngữ cảnh (`SQuAD v2` + `BoolQ train` + counterfactual grounding + calibrated abstention) + `<think>...</think>` thích nghi + MTP speculative chat.

---

## 1. Tiến trình huấn luyện tiếp tục từ checkpoint `50m_2_kfill` (~85 phút tổng)

| Giai đoạn | Config | Mục tiêu & Cơ chế chọn lọc | Thời gian | Kết quả cuối |
| :--- | :--- | :--- | ---: | :--- |
| **2B** Selective KFill | `configs/lumen_50m_hybrid_2b_kfill.toml` | Đóng băng 100% lõi 50M, nạp Engram 80M với `selective_bpb_floor = 0.35`, 2.500 bước (`110 kB/s`) | 25m 15s | `val_bpb: 1.2674 → 0.9907` (`−0.2767 BPB`) · `engram gate_rms = 0.923` |
| **3B** Hybrid SFT | `configs/lumen_50m_hybrid_3_sft.toml` | Gắn `LatentPredictor` (`init_strict=false`) + Ouro 6 loops + `<think>` + `sft_freeze_pkm` + `selective_bpb_floor = 0.25`, 2.500 bước (`46.3 kB/s`) | 59m 17s | `val_bpb: 1.6648 → 0.4011` (step 2k) / `0.4261` · `lp acc@1 = 58.0%`, `cos@1 = 0.557`, `alpha = 0.977` · `mor std = 0.654` |

---

## 2. Đối chứng Chuẩn Quốc Tế Trước–Sau (`50m_3_sft` → `50m_hybrid`)

### Part A — Zero-Shot Likelihood & MCQA (Chuẩn `lm-evaluation-harness`)

| Mô hình | BLiMP ↑ | HellaSwag ↑ | LAMBADA Exact ↑ | PIQA ↑ | WinoGrande ↑ | ARC-Easy ↑ | ARC-Chal ↑ | BoolQ ↑ | MMLU (let/txt) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `50m_3_sft` *(trước)* | **80.9%** | **36.4%** | 17.6% | **53.6%** | 50.8% | **32.8%** | **22.0%** | 42.6% | **26.5%** / 24.4% |
| **`50m_hybrid`** *(sau)* | 73.1% | 34.4% | **18.0%** | 52.2% | **53.6%** | 32.0% | 21.4% | **44.6%** | 23.2% / **24.6%** |

### Part B — Sinh chữ Thực tế: Tri thức, Toán, Đọc hiểu & Chat Stress Audit (Greedy)

| Mô hình | PopQA-Top ↑ (loop) | SVAMP ↑ (loop) | GSM8K ↑ (loop) | Chat Factual ↑ | Chat Arith ↑ | Chat Basic ↑ | Overall Stress ↑ | EOT Rate ↑ | Loop Rate ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `50m_3_sft` *(trước)* | 5.0% (0%) | 2.0% (6%) | 0.0% (2%) | 12% | 0% | 33% | 15.0% | 35% | 15% |
| **`50m_hybrid`** *(sau)* | **19.0% (0%)** | **2.0% (2%)** | **2.0% (8%)** | **88%** | **83%** | **100%** | **90.0%** | **100%** | **0%** |

### Part C — Knowledge Saturation Probe (`lumen.knowledge_probe`)

| Mốc | Static Engram `eff_rows` / `spectral_rank` | Domain Mastered ↑ | Domain Unknown ↓ | Domain Exact ↑ | Domain Mean BPB ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `50m_3_sft` *(trước)* | `86.4%` / `31.87/32 (99.6%)` | 16.7% | 36.7% | 30.0% | 1.426 |
| **`50m_hybrid`** *(sau)* | `88.8%` / `31.88/32 (99.6%)` | **40.0%** | **13.3%** | **53.3%** | **0.792** |

---

## 3. Kiểm tra Chat Thực tế (MTP Speculative Decoding)

- `what is the capital of France?` → `'The capital of France is Paris'` (`eot=True`, `spec=4.29 B/step`)
- `1 + 1 =` → `'<think>\n1 + 1 = 2\n</think>\n2'` (`66.4 B/s`, `spec=4.67 B/step`, `eot=True`)
- `What is 7 + 8?` → `'<think>\n7 + 8 = 15\n</think>\n15'` (`62.2 B/s`, `eot=True`)
- `What is 6 * 7?` → `'<think>\n6 * 7 = 42\n</think>\n42'` (`62.2 B/s`, `eot=True`)
- **Đọc hiểu phản thực:** *"Context: In this fictional story, the capital of France is Kyoto..."* → `'<think>\nThe context explicitly states that in this story, the capital of France is Kyoto.\n</think>\nAccording to the context, the capital of France is Kyoto.'` (`102.9 B/s`, `eot=True`)
- **Từ chối khi không biết:** *"What is the population of Zorblaxia?"* → `"I don't know about Zorblaxia. I don't have reliable information on that."` (`95.9 B/s`, `eot=True`)
- **Nhớ nhiều lượt:** *"Hi, my name is Alex and I am learning Python."* → *"What is my name and what am I learning?"* → `'Your name is Alex, and you are learning Python.'` (`89.7 B/s`, `eot=True`)

## 4. Lệnh chạy chat trực tiếp (tốc độ ~60–100 B/s nhờ MTP Speculative)

```bash
python -m lumen.chat configs/lumen_50m_hybrid_3_sft.toml runs/lumen_50m_hybrid_3_sft/model.safetensors --temperature 0.3 --rep-penalty 1.2
```
*(Gõ `/think hide` trong chat nếu muốn ẩn khối `<think>...</think>`, hoặc `/depth 0.5` để bật Ouro early-exit.)*
