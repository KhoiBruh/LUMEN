# Báo cáo Thực nghiệm: Anchored Semantic-JEPA (Dự đoán Ngữ nghĩa BGE-small) vs EMA-JEPA vs NTP (LUMEN 20M, NVIDIA L4)

**Ngày:** 2026-12-26  
**Phần cứng:** 1× NVIDIA L4 24GB (BF16, `torch.compile`, `batch_size=32`, `seq_len=2048`)  
**Mỏ neo ngữ nghĩa:** `BAAI/bge-small-en-v1.5` (33M, 384 chiều, cosine paraphrase `"The capital of France is Paris."` vs `"France's capital city is Paris."` = `0.9844`), tính trước trên 1.048.576 đoạn 128 byte (134 MB `fineweb-edu`, mất 225s) + 31.586 đoạn val (7s).  
**Nhiệm vụ dự đoán ngữ nghĩa:** Từ trạng thái concept cuối đoạn `k` (byte `128*(k+1)-1`, hoàn toàn nhân quả), `LoopedCore + SemanticPredictor` dự đoán vector ngữ nghĩa BGE 384 chiều của **đoạn 128 byte kế tiếp `k+1`** (~25 từ / 1 câu) bằng InfoNCE trên 480 ứng viên trong batch + Cosine loss.

---

## 1. Bảng so sánh tổng hợp 5 nhánh trên L4

| Nhánh | Cơ chế huấn luyện | Tốc độ steady-state | Peak VRAM | Tổng thời gian | Val BPB ↓ (40 batch) | Raw Fact BPB ↓ | Fact Exact ↑ | Semantic Acc@1 ↑ (480 ứng viên) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Control (Stage 1A NTP)** | Dự đoán byte tiếp theo thuần (1.500 bước = 98.3 MB) | `185 kB/s` | 13.46 GB | **698s** | **1.4772** | — | — | — |
| **Arm A (Hybrid EMA-JEPA)** | NTP + EMA-JEPA cấp patch (1.500 bước = 98.3 MB) | `157 kB/s` | 14.87 GB | 813s | **1.4911** | **2.525** | **10.0%** | *(patch 32.0%)* |
| **Arm B1 → B2 (Pure EMA-JEPA → Decode)** | 1.000 bước EMA-JEPA bỏ Decoder + 1.000 bước NTP | `280` → `150 kB/s` | `9.08` → `14.99 GB` | 829s | 1.5599 | 2.762 | 5.0% | — |
| **Arm S1 (Anchored Semantic-JEPA Hybrid)** | NTP + dự đoán BGE 128B kế tiếp (`w=0.08`, 1.500 bước) | **`181 kB/s`** | **10.10 GB** | **678s** | 1.5255 | 2.569 | **10.0%** | **12.0%** (bước 1.000: **10.9%**) |
| **Arm S2a (Pure Semantic-JEPA, bỏ Decoder)** | CHỈ dự đoán BGE 128B kế tiếp (1.000 bước = 65.5 MB) | **`347 kB/s` (1.88×!)** | **5.55 GB** | **200s** | n/a | n/a | n/a | **4.9%** (thua S1 **2.2×**) |
| **Arm S2a → S2b (Pure Semantic → Decode)** | 1.000 bước Pure Semantic + 1.000 bước NTP (`w=0.02`, 131 MB) | `347` → `165 kB/s` | `5.55` → `10.10 GB` | **601s** | 1.5874 | 2.607 | 0.0% | **8.0%** (tăng từ 4.4% khi bật NTP) |

---

## 2. Phát hiện cốt lõi

1. **Nghịch lý mật độ tín hiệu — Dự đoán từng byte/từ (NTP) giúp mô hình học *ngay cả ngữ nghĩa* tốt hơn gấp 2.2× so với học ngữ nghĩa thuần!**
   - Ở **S2a** (1.000 bước chỉ tối ưu dự đoán vector ngữ nghĩa thật BGE-small): chạy cực nhanh **`347 kB/s`** (gần gấp đôi Control) và chỉ tốn **5.55 GB VRAM**, nhưng `sem_acc@1` chỉ đạt **`4.9%`** (`sem_loss = 5.0888`).
   - Ở **S1** (cũng tại bước 1.000, có thêm NTP): `sem_acc@1` đạt **`10.9%`** (`sem_loss = 4.5036`) — **gấp 2.2× S2a** trên chính bài toán dự đoán ngữ nghĩa!
   - Ở **S2b**, ngay khi bật lại `ByteDecoder` + NTP trên checkpoint S2a, `sem_acc@1` bật từ `4.4% → 8.0%`.
   - **Giải thích:** Một chuỗi 2.048 byte có **2.048 tín hiệu giám sát dày đặc** từ NTP, nhưng chỉ có **15 đoạn 128 byte** (thưa hơn **136 lần**) ở mức ngữ nghĩa câu. Không có NTP, `ByteEncoder` khởi tạo ngẫu nhiên rất khó học cách đọc mặt chữ/từ vựng/ngữ pháp chỉ từ 15 vector câu.
2. **Chất lượng sinh chữ & tri thức sự kiện:**
   - **Arm S2a → S2b** (601s, 131 MB) đạt `val_bpb = 1.5874`, `raw_fact_bpb = 2.607`, `exact = 0%` — vẫn kém hơn Control@1000 (`1.5410`, chỉ 512s, 65.6 MB) và Control@1500 (`1.4772`, 698s, 98.3 MB).
   - **Arm S1** (678s, 98.3 MB, `w=0.08`) không bị chậm đi nhờ precompute (`181 kB/s`, 10.1 GB VRAM) nhưng trọng số `0.08` kéo nhẹ `val_bpb` lên `1.5255` (và `raw_fact_bpb = 2.569`, `exact = 10%`), chưa vượt được NTP thuần ở quy mô 20M.

---

## 3. Kết luận

- **Bỏ NTP để chỉ dự đoán ngữ nghĩa (dù dùng mỏ neo ngữ nghĩa thật BGE-small)** giúp pha đầu nhanh gần **2× (`347 kB/s`, 5.55 GB VRAM)**, nhưng **không làm mô hình thông minh hơn hay hội tụ nhanh hơn khi ghép Decoder** — thậm chí học chính ngữ nghĩa còn chậm hơn gấp **2.2×** so với có NTP đi kèm.
- **Lý do mô hình 20M cảm giác "đần" không phải do NTP sai**, mà do: (i) quy mô lõi suy luận 20M còn nhỏ, và (ii) thiếu giai đoạn hậu huấn luyện suy luận có kiểm chứng (Reasoning SFT / RL).
- **Nếu muốn dùng tín hiệu ngữ nghĩa hỗ trợ NTP mà không phản tác dụng:** chỉ dùng **trọng số rất nhỏ** (`sem_weight ≈ 0.01–0.02`, hoặc `LatentPredictor v2_post` `raw` `0.04`) **sau khi** lõi đã biết đọc ngôn ngữ bằng NTP, thay vì thay thế NTP.
