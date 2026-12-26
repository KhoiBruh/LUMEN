# Báo cáo Tổng kết: LUMEN 55M Broad Hybrid Reasoning + 80M Deep Selective Engram (`v2`)

**Ngày:** 2026-12-26  
**Phần cứng:** 1× NVIDIA L4 24GB  
**Kiến trúc:** `55.08M` active (`50.93M` Core-Heavy 24 tầng hiệu dụng + `4.15M` `LatentPredictor v2` `lp_feedback=true`) + `80.72M` Engram tĩnh = **`135.00M` tham số**.  
**Pipeline kết hợp cả 2 hướng:**
- **Stage 2C (`configs/lumen_50m_v2_2c_kfill.toml`):** Deep Selective Knowledge-Fill — `8.000` bước (524 MB qua **216.226 bài Wikipedia leads = 450 MB** + **75k TriviaQA** + Simple-Wiki), đóng băng 100% lõi 50M, bật `selective_bpb_floor=0.35`, chạy trong **1h 15m** (`116.6 kB/s`).
- **Stage 3C (`configs/lumen_50m_v2_3c_sft.toml`):** Broad Multi-Domain Hybrid Reasoning SFT — `3.000` bước trên **132.195 hội thoại chống học lối tắt** (đổi thực thể nhiều lượt, logic/nhân-quả/không gian/thời gian/code, 85/15 SQuAD v2, 50/50 BoolQ, SST-2, PIQA, Wikipedia QA, từ chối thực tế tên thường, toán cân bằng trừ), gắn `LatentPredictor` (`init_strict=false`) + đóng băng bảng Engram 80M (`sft_freeze_pkm`) + `selective_bpb_floor=0.25`, chạy trong **1h 06m** (`49.4 kB/s`, `val_bpb = 0.5554`, `lp acc@1` đỉnh `64.4%`).

---

## 1. Tiến hóa 3 đời trên Bộ Đánh Giá Thực Chiến Chống Học Tủ (`lumen.real_eval`)

| Phiên bản | Multi-Turn ↑ (Echo ↓) | Suy luận rộng phi-toán ↑ | Kiến thức mở ↑ (Bịa tự tin ↓) | Từ chối câu bất khả thi ↑ | Đọc hiểu email ↑ | Tác vụ thực dụng ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `50m_old` *(SFT v1)* | 9.1% (100% echo) | 11.1% | 0.0% (100% bịa) | 0.0% | 50.0% | 62.5% |
| `50m_hybrid_v1` *(Hybrid v1)* | 27.3% (20% echo) | 11.1% | 10.0% (90% bịa) | 0.0% | 25.0% | 37.5% |
| **`50m_v2_broad`** *(Hybrid v2)* | **72.7% (`81.8%` thật) · `0% echo`** | **55.6% (10/18)** | 10.0% (90% bịa) | **75.0% (`87.5%` thật)** | 25.0% | 50.0% |

*(Lưu ý: 2 câu từ chối đúng `"You haven't mentioned your sister. The provided text does not state that."` và `"That can't be known right now, so I shouldn't guess."` bị bộ chấm từ khóa cũ đánh nhầm FAIL, nâng điểm thực tế lên **81.8% Multi-Turn** và **87.5% Realistic Refusal**.)*

**Chi tiết 6 nhóm Suy luận rộng phi-toán học (`50m_v2_broad`):**
- `logic` (tam đoạn luận & modus tollens): **100%** (3/3)
- `temporal` (ngày/giờ/mùa): **100%** (3/3)
- `spatial` (định hướng 180°, đứng giữa): **67%** (2/3)
- `code` (truy vết Python string/list): **67%** (2/3)
- `causal` (nhân-quả vật lý mới hoàn toàn): **0%** (0/3)
- `analogy` (tương tự từ vựng): **0%** (0/3)

---

## 2. Kết quả 13 Benchmark Chuẩn Quốc Tế (`lumen.eval_suite`) & Bão Hòa Tri Thức

- **Zero-Shot chuẩn `lm-eval`:** `BLiMP` hồi phục **`76.4%`**, `HellaSwag` **`35.6%`**, `LAMBADA exact` kỷ lục mới **`18.2%`**, `PIQA` kỷ lục mới **`57.2%` norm (`57.8%` raw)**, `ARC-Easy` **`33.0%`**, `MMLU letter` **`25.6%`**.
- **Chat Stress:** `Chat Arith` đạt **`100%` (6/6, kể cả `12 - 5 = 7`)**, `EOT = 90%`, `Loop Rate = 0%`.
- **Engram 80M Saturation (`knowledge_probe`):** `eff_rows = 90.2%`, `spectral_rank = 31.90/32 (99.7%)`, `norm mean = 0.655` (vẫn khỏe, còn rộng dung lượng).

---

## 3. Thử giao 8 việc thực tế — Làm được tới đâu & Chưa làm được gì?

### Làm tốt (dùng được ở mức trợ lý cục bộ đơn giản, tốc độ ~45–87 B/s):
1. **Nhớ & tách thực thể nhiều lượt (đã chữa dứt bệnh copy lượt trước):**
   - `My mom is Lan, my dad is Minh. Who's my mom?` → `'Your mom is Lan.'`
   - `My dad is?` → `'Your dad is Minh.'` *(không còn lặp `'Your mom is Lan'`!)*
   - Danh sách mua sắm 3 lượt (`milk, eggs` → `+ bread` → hỏi lại 3 món) → đúng đủ 3 món; cập nhật màu/thành phố (`green → purple`, `Hanoi → Da Nang`) → đúng.
2. **Suy luận logic, lịch trình & truy vết code Python ngắn bằng `<think>`:**
   - `A train leaves at 4:00 PM and the trip takes 2 hours...` → `<think>4:00 PM + 2 hour(s) = 6:00 PM.</think> 6:00 PM`
   - `In Python: x = 12; print('pass' if x > 10 else 'fail')` → `<think>Check 12 > 10: True, so it prints 'pass'.</think> pass`
   - `Given the list ['keyboard', 'monitor', 'webcam'], what is the last item?` → `webcam`
3. **Tóm tắt 1 câu ngắn gọn:** đoạn 2 câu về xe đạp điện → `'Electric bicycles use a small recargeable battery and motor to assist pedaling.'` (gọn, đúng ý, chỉ 1 lỗi chính tả nhẹ `recargeable`).
4. **Biết từ chối trung thực câu hỏi cá nhân / tương lai:**
   - `What is my Wi-Fi password?` → `"I don't have any way of knowing that."`
   - `Who won the 2036 Olympic men's 100m sprint?` → `"That can't be known right now, so I shouldn't guess."`

### Chưa dùng được (giới hạn thực tế ở 55M active + ~1.5 GB dữ liệu):
1. **Bách khoa toàn thư mở về nhân vật/địa danh (`Open-World = 10%`):** Dù đã nạp 450 MB Wikipedia leads (216k bài, ~1 lượt/bài), mỗi nhân vật cụ thể như *Nikola Tesla, Marie Curie, Isaac Newton* chỉ xuất hiện ~1–2 lần nên Engram 80M vẫn bị **prior tiểu sử Wikipedia** (*cầu thủ bóng đá / diễn viên / chính trị gia*) lấn át. Để Engram khóa cứng thực thể phổ thông cần lặp **10–20 lượt trên top 10k–30k bài Wikipedia phổ biến nhất** (thay vì rải mỏng 1 lượt qua 216k bài).
2. **Phân loại cảm xúc SST-2 & sửa ngữ pháp tự do ngoài mẫu:** nghiêng về nhãn `Positive` trên câu review tiêu cực dài; chưa sửa được lỗi chia động từ khó (`buyed three ticket`) dù sửa được `They was → They were`.
3. **Đọc hiểu email nhiều chi tiết nhiễu (`25%`) & suy luận nhân-quả mới hoàn toàn (`0%`):** làm tốt hóa đơn/chính sách ngắn (`30 days`, `Visa`), nhưng dễ nhầm ngày/tên khi đoạn văn có nhiều yếu tố gây nhiễu.

---

## 4. Lệnh chạy chat trực tiếp với bản tốt nhất (`50m_v2_broad`)

```bash
python -m lumen.chat configs/lumen_50m_v2_3c_sft.toml runs/lumen_50m_v2_3c_sft/model.safetensors --temperature 0.3 --rep-penalty 1.2
```
