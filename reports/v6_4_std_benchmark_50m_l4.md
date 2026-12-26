# Đánh giá Chuẩn Quốc Tế: LUMEN 50M+80M vs 20M+80M & Các Mốc Công Nghiệp

**Ngày:** 2026-12-26  
**Bộ đánh giá:** `lumen/eval_suite.py` (13 benchmark theo giao thức `lm-evaluation-harness` + kiểm tra sinh chữ thực tế)  
**Dữ liệu chi tiết:** `runs/std_eval_50m/report.md` và `runs/std_eval_50m/results.json`

## 1. Bảng điểm Zero-Shot Chuẩn Quốc Tế (Likelihood / MCQA)

| Mô hình | Active / Static | BLiMP ↑ (50%) | HellaSwag ↑ (25%) | LAMBADA ↑ (BPB ↓) | PIQA ↑ (50%) | WinoGrande ↑ (50%) | ARC-Easy ↑ (25%) | ARC-Chal ↑ (25%) | BoolQ ↑ (50%) | MMLU ↑ (25% let / txt) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Random Chance* | — | *50.0%* | *25.0%* | *0.0%* | *50.0%* | *50.0%* | *25.0%* | *25.0%* | *50.0%* | *25.0%* |
| *GPT-2 Small (124M, ~40 GB)* | 124M | ~79% | ~31.1% | ~32.6% | ~62.9% | ~51.6% | ~43.8% | ~22.7% | ~48.7% | ~25.0% |
| *Pythia-70M (70M, 300B tok)* | 70M | ~72% | ~27.3% | ~18.7% | ~59.8% | ~52.9% | ~37.4% | ~21.1% | ~55.0% | ~25.0% |
| *SmolLM2-135M (135M, 2T tok)* | 135M | ~83% | ~42.1% | ~43.5% | ~68.4% | ~52.8% | ~60.1% | ~29.8% | ~60.8% | ~28.5% |
| **20m_final** (`chat`) | 20.9M / 80.5M | 79.1% | **38.2%** | 17.4% (1.27) | 53.8% | **52.2%** | 31.6% | 19.4% | 38.4% | 23.9% / 24.7% |
| **50m_2_kfill** (`raw`) | 50.9M / 80.7M | 76.9% | 35.4% | 17.0% (1.24) | **55.4%** | 52.0% | **34.2%** | 19.4% | 40.4% | 25.4% / **25.4%** |
| **50m_3_sft** (`chat`) | 50.9M / 80.7M | **80.9%** | 36.4% | **17.6% (1.19)** | 53.6% | 50.8% | 32.8% | **22.0%** | **42.6%** | **26.5%** / 24.4% |

## 2. Bảng điểm Sinh chữ Thực tế: Tri thức, Toán & Chat Stress Audit (Greedy)

| Mô hình | PopQA-Top ↑ (loop) | SVAMP ↑ (loop) | GSM8K ↑ (loop) | Chat Factual ↑ | Chat Arith ↑ | Chat Basic ↑ | Overall Stress ↑ | EOT Rate ↑ | Loop Rate ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **20m_final** | 2.0% (1%) | 2.0% (10%) | 2.0% (10%) | 0% | 0% | 67% | **20.0%** | 55% | 15% |
| **50m_2_kfill** | 2.0% (0%) | 0.0% (12%) | 0.0% (12%) | 0% | 0% | 50% | **15.0%** | 60% | 10% |
| **50m_3_sft** | **5.0% (0%)** | **2.0% (6%)** | 0.0% (2%) | **12%** | 0% | 33% | **15.0%** | 35% | 15% |

## 3. Kết luận chẩn đoán thẳng thắn

1. **Về kiến trúc & ngôn ngữ nền (rất mạnh so với lượng dữ liệu <1 GB):**
   - Chỉ với ~0.9 GB dữ liệu (~0.23B token tương đương), `50m_3_sft` đạt **BLiMP 80.9%** và **HellaSwag 36.4%** — **vượt cả GPT-2 Small (124M, 40 GB) và Pythia-70M (300B token)**, LAMBADA đạt **17.6%** (tiệm cận Pythia-70M `18.7%`). Điều này chứng minh kiến trúc **Core-Heavy 50M + Engram 80M + SemanticPredictor** học ngôn ngữ cực kỳ hiệu quả dữ liệu.
2. **Về năng lực Chatbot, Tri thức & Suy luận (yếu rõ rệt — đúng như cảm nhận khi chat thực tế):**
   - **Tri thức thực tế gần như chưa hội tụ:** `PopQA-Top` chỉ **5.0%**, `Chat Factual` chỉ **12%** (đúng 1/8 câu là `Jupiter`; thủ đô Mỹ/Nhật đều bị kéo về `"San Francisco"`, thủ đô Pháp ra `"St. Peter's Basilica"`), `ARC-Easy` mới **32.8%**, `BoolQ` **42.6%** (dưới 50%), `MMLU` **26.5%** (ngang đoán mò 25%).
   - **Toán & suy luận gần bằng 0%:** `SVAMP` **2.0%**, `GSM8K` **0.0%**, `Chat Arith` **0%** — nguyên nhân trực tiếp là chưa có dữ liệu số học cơ bản + suy luận từng bước `<think>` và bị nhiễm giọng bài giải đại học từ `OpenHermes` (`"To find the value of the function f(x) = x^2 + ..."`).
   - **Chất lượng SFT bị nhiễu:** `50m_3_sft` chỉ đạt `EOT = 35%` và `Chat Basic = 33%` (thậm chí kém bản `20m_final` đã polish là `67%`), hỏi `"My name is Alex. What is my name?"` bịa sang tiểu sử `"Mary is a man who is a famous actor..."`.
