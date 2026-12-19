# Báo cáo Thực nghiệm LUMEN v6.3 (Engram Static Memory 40M)

**Ngày:** 2026-12-19  
**Phần cứng:** 1× NVIDIA L4 23GB (BF16, `torch.compile`, `seq_len=2048`)  
**Dữ liệu:** `fineweb-edu` (`sample-10BT`), 500MB train / 5MB val tải qua `lumen.data.prepare`  
**Cấu hình đối chuẩn:** 1.500 bước, `seed=0`, effective batch 32, 98.3M bytes/run  
**Mục tiêu:** so sánh Engram với PKM và baseline Ouro trong cùng slot static memory (post-core).

---

## 1. Thiết lập thực nghiệm

Ba run dùng chung model config của `lumen_40m_engram_space.toml`, `lumen_40m_pkm_v1_fix.toml` và `lumen_40m_ouro_space.toml`; chỉ khác module static memory. Trên L4 23GB, batch 32 bị OOM ở nhánh train (đặc biệt khi có Engram + 6 loop + Ouro aux + MTP), nên cả ba run dùng:

- `batch_size = 16`, `grad_accum = 2` → effective batch 32, đúng 65.536 bytes/step.
- `eval_batches = 80` (80 × 16 = 1.280 sequence, tương đương 40 × 32).
- `data_dir = "/tmp/opencode/klm_data"`; checkpoint/lưu lượng log trên Google Drive.

Đây chỉ là thay đổi vi-batch để vừa VRAM; số token mỗi optimizer step và tổng số byte huấn luyện không đổi so với config gốc.

| Run | Active / Total | Static | FLOPs/B | Thời gian | Final train BPB | Final val BPB (80 batch) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Engram** (`lumen_40m_engram_space`) | 40.17M / 56.19M | 16.32M | 282.7M | 43m35s | **1.4332** | **1.4385** |
| **PKM** (`lumen_40m_pkm_v1_fix`) | 39.97M / 56.23M | 16.36M | 283.3M | 40m00s | 1.4430 | 1.4460 |
| **Ouro baseline** (`lumen_40m_ouro_space`) | 39.87M / 39.87M | 0 | 282.3M | 41m42s | 1.4419 | 1.4456 |

Thời gian gồm compile + eval tại các bước 0/500/1000/1500; steady-state từ bước 500→1500 gần như tương đương (Engram ~1.48 s/step, baseline ~1.47 s/step, PKM ~1.53 s/step).

## 2. Đường cong validation

| Step | Engram | PKM | Ouro baseline |
| ---: | ---: | ---: | ---: |
| 0 | 8.8338 | 8.5308 | 8.6811 |
| 500 | **1.6221** | 1.6370 | 1.6403 |
| 1000 | **1.5016** | 1.5114 | 1.5108 |
| 1500 | **1.4385** | 1.4460 | 1.4456 |

Engram dẫn trước ở cả ba mốc eval; khoảng cách thu hẹp dần từ ~0.018 BPB (500) xuống ~0.007 BPB (1500). PKM gần như trùng baseline ở 1000/1500.

## 3. Đánh giá full validation set (paired)

Để giảm nhiễu eval, tôi đánh giá lại ba checkpoint trên **toàn bộ 5MB val** bằng 2.442 cửa sổ 2.048 byte không chồng lấn (5.001.216 byte), cùng thứ tự cho cả ba model, batch 32, BF16. Kết quả BPB:

| Model | Full-val BPB ↓ | CE | So với baseline | So với PKM |
| :--- | ---: | ---: | ---: | ---: |
| **Engram** | **1.435970** | **0.995338** | **−0.007086** | **−0.007587** |
| PKM | 1.443557 | 1.000597 | +0.000500 | — |
| Ouro baseline | 1.443056 | 1.000250 | — | — |

So sánh paired theo từng cửa sổ (dấu âm = model thứ nhất tốt hơn):

- Engram − baseline: **−0.00709 BPB**, 95% CI [−0.00775, −0.00642], t = −20.9; Engram thắng 66.7% cửa sổ.
- Engram − PKM: **−0.00759 BPB**, 95% CI [−0.00825, −0.00693], t = −22.6; Engram thắng 66.8% cửa sổ.
- PKM − baseline: +0.00050 BPB, 95% CI [−0.00008, +0.00108], t = +1.68; không có khác biệt rõ ràng.

## 4. Nhận xét

1. **Engram có tín hiệu cải thiện nhất quán ở quy mô 40M / 98MB token:** nó dẫn baseline và PKM ở mọi checkpoint, và khoảng cách còn giữ sau khi đánh giá trên toàn bộ val set. Mức cải thiện tuyệt đối nhỏ (~0.5% BPB) nhưng ổn định trên 2.442 cửa sổ đánh giá.
2. **PKM không cải thiện so với baseline trong thiết lập này.** Điều này có thể do PKM cần nhiều bước/ngân sách hơn, hoặc do `pkm_query_noise=0.05` + balance loss chưa được tối ưu cho 1.500 bước.
3. **Chi phí:** bảng Engram 16.32M tham số sparse; steady-state gần baseline, nhưng thời gian tổng của run Engram cao hơn do compile/eval đầu vào (43m35s vs 41m42s baseline). Trong log, `hit_frac` của bảng Engram ~8.8–9.0%, `gate_rms` tăng từ 0.10 lên 0.458; gate nội bộ (`alpha_mean`) giảm từ ~0.75 xuống ~0.475, cho thấy mô hình thực sự học cách sử dụng memory thay vì bỏ qua nó.
4. **Hạn chế:** chỉ chạy **một seed**; chênh lệch 0.007 BPB nhỏ hơn nhiều so với phương sai giữa các seed có thể có. CI paired ở trên chỉ phản ánh nhiễu đánh giá trên cùng checkpoint, không phản ánh phương sai huấn luyện. Ngoài ra, do static memory được khởi tạo trước decoder, RNG khởi tạo các trọng số dùng chung giữa ba kiến trúc không hoàn toàn giống nhau; cần thêm seed hoặc khởi tạo chung để kết luận chắc chắn.
5. **Đề xuất:** nếu tiếp tục, chạy thêm 2 seed cho Engram và baseline (hoặc init từ cùng checkpoint rồi mới cắm static memory), và thử ablation `engram_max_ngram_size`, `engram_heads`, `engram_vocab_size` ở 1.500–3.000 bước trước khi chốt.

## 5. Artifact

- Checkpoint + log + config: `/content/drive/MyDrive/KLM_Workspace/runs/lumen_40m_engram_space`, `.../lumen_40m_pkm_v1_fix`, `.../lumen_40m_ouro_space`.
- Log huấn luyện đầy đủ: `/tmp/opencode/klm_runs/logs/*.log`.
- Script đánh giá full-val: `/tmp/opencode/klm_runs/eval_fullval.py`; CE từng cửa sổ: `/tmp/opencode/klm_runs/fullval_ce.json`.
- Cấu hình chạy L4 (micro-batch 16 × 2): `/tmp/opencode/klm_runs/configs/*.toml`.
- Script chấm passkey: `/tmp/opencode/klm_runs/eval_passkey.py`, ablation bypass: `/tmp/opencode/klm_runs/eval_passkey_bypass.py`; kết quả: `/tmp/opencode/klm_runs/passkey_results.json`, `/tmp/opencode/klm_runs/passkey_bypass_results.json` (log: `/tmp/opencode/klm_runs/logs/passkey*.log`).

---

## 6. Chấm truy xuất dữ liệu (Passkey / Needle-in-a-Haystack)

Cùng ba checkpoint ở trên, dùng probe chuẩn của repo (`lumen.benchmark._make_passkey_trials`, seed 777): chèn chuỗi `The secret passkey is XXXX.` (mã 4 chữ số ngẫu nhiên 1000–9999) vào filler ở độ sâu 15%/50%/85%, sau đó hỏi `What is the secret passkey? The secret passkey is `. **96 trial mỗi độ dài** (32/độ sâu), dùng chung trial cho cả ba model (paired). Mỗi trial chấm: (i) teacher-forced needle/control BPB + memory gain, (ii) độ chính xác từng chữ số `d0–d3` + exact 4 chữ số, (iii) sinh greedy tự hồi quy 4 chữ số (exact). Độ dài 512/1024/2048 dùng đúng cấu hình như huấn luyện; 4096 chấm cả capped (như cấu hình, `entropy_max_concepts=512` — phần đuôi bị gộp thành concept cuối) lẫn uncapped (bỏ cap, ngoại suy kiến trúc vì train chỉ 2048).

| Độ dài | Model | Needle BPB ↓ | Control BPB | Gain | TF exact | Greedy exact | TF d0 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | **Ouro baseline** | **2.843** | 6.479 | **+3.636** | **6.2%** (6/96) | **6.2%** | **26.0%** |
| 512 | Engram | 3.598 | 6.905 | +3.307 | 1.0% (1/96) | 1.0% | 10.4% |
| 512 | PKM | 3.969 | 6.959 | +2.990 | 0.0% | 0.0% | 0.0% |
| 1024 | **Ouro baseline** | **3.147** | 6.436 | **+3.289** | 1.0% | 1.0% | 3.1% |
| 1024 | Engram | 3.716 | 6.810 | +3.094 | 1.0% | 1.0% | 2.1% |
| 1024 | PKM | 3.774 | 6.967 | +3.192 | 0.0% | 0.0% | 0.0% |
| 2048 | **Ouro baseline** | **4.128** | 6.445 | **+2.316** | 1.0% | 1.0% | 7.3% |
| 2048 | Engram | 4.833 | 6.847 | +2.014 | 0.0% | 0.0% | 1.0% |
| 2048 | PKM | 4.872 | 6.952 | +2.080 | 0.0% | 0.0% | 0.0% |
| 4096 capped | Ouro / Engram / PKM | 6.468 / 6.636 / 6.651 | ~7.1–7.3 | +0.62 / +0.64 / +0.68 | 1.0% / 0% / 0% | như TF | ≤1.0% |
| 4096 uncapped | **Ouro** / Engram / PKM | **5.388** / 5.914 / 6.121 | 6.506 / 6.866 / 6.948 | **+1.118** / +0.952 / +0.827 | 0% cả ba | 0% cả ba | 0% cả ba |

**So sánh paired trên từng trial** (needle code BPB, gộp 512–2048, N=288):

- Engram − Ouro: **+0.676 BPB** (95% CI [+0.628, +0.724], t = +27.4) — Engram kém hơn baseline ở 94.4% trial.
- Engram − PKM: **−0.156 BPB** (95% CI [−0.212, −0.101], t = −5.5) — Engram tốt hơn PKM.
- PKM − Ouro: **+0.832 BPB** (95% CI [+0.766, +0.898], t = +24.7).
- Exact gộp 512–2048 (TF = greedy): baseline 8/288 (2.78%), Engram 2/288 (0.69%), PKM 0/288.

**Phân tích:**

1. **Thứ hạng truy xuất ngược với thứ hạng FineWeb BPB:** baseline (không static memory) retrieve tốt nhất, Engram ở giữa, PKM kém nhất — trong khi Engram thắng BPB. Ở ngân sách 1.500 bước này, static memory có vẻ đánh đổi khả năng sao chép trong ngữ cảnh lấy nén n-gram đã học.
2. **Nút thắt `d0`:** ở 512, TF accuracy theo chữ số: baseline `[26.0, 45.8, 46.9, 30.2]%`, Engram `[10.4, 59.4, 49.0, 8.3]%`, PKM `[0.0, 66.7, 40.6, 16.7]%`. Các biến thể static không thua ở `d1/d2` (cho trước chữ số trước, mạch nối tiếp vẫn chạy), nhưng suy sụp ở `d0` — chữ số đầu tiên ngay sau cụm phổ biến `is ` cần mạch truy xuất 2-hop. Hệ quả: greedy exact ≈ 0 vì sai `d0` là lệch cả chuỗi (PKM `d0=0%` → greedy mọi vị trí 0%).
3. **Khoảng cách truy xuất và độ dài chi phối:** độ sâu chèn càng nông (needle càng xa câu hỏi) càng tệ (ở 2048: needle BPB ~5.8–6.4 ở depth 0.15 so với ~2.7–3.4 ở depth 0.85); độ dài tăng dần phá vỡ truy xuất ở mọi model. Ở 4096, bỏ cap (`uncapped`) tốt hơn capped cho cả ba model (Engram 6.64 → 5.91), nhưng vẫn là ngoại suy ngoài vùng train.
4. **Ablation bypass lúc chấm:** tắt static memory khi inference (`core.bypass_pkm=True`) chỉ cải thiện needle BPB 0.03–0.10 BPB (Engram: −0.027/−0.053/−0.083 ở 512/1024/2048; PKM tương tự), vẫn cách baseline ~0.6–0.9 BPB. Vậy phần lớn khoảng cách đến từ **quá trình huấn luyện** (gradient cạnh tranh/chuyển hướng tối ưu khi có static memory, hoặc phương sai seed/init), không phải nhiễu lúc đọc.
5. **Lưu ý về control BPB:** control ~6.4–7.0 BPB cao hơn hẳn mức uniform trên 10 chữ số (3.32 BPB) vì model tự tin đoán sai mã ngẫu nhiên — memory gain do đó bị phóng đại; **needle BPB tuyệt đối** mới là chỉ số so sánh chính.
6. **Mức tuyệt đối còn thấp ở cả ba model** (exact ≤ 6.2%): đây là checkpoint 1.500 bước trên văn xuôi thuần, chưa có dữ liệu copy/passkey chuyên biệt; đối chiếu báo cáo v6.1 (5.000 bước, 50M) cũng ghi nhận `d0` là điểm nghẽn. Kết luận ở đây là *thứ hạng tương đối* giữa ba kiến trúc trong cùng điều kiện, không phải năng lực truy xuất trần.

**Tổng hợp cả hai mặt trận:** Engram cải thiện nén FineWeb (−0.007 BPB so với cả PKM và baseline, Mục 3) nhưng làm suy yếu truy xuất needle so với baseline (+0.68 BPB), đồng thời vẫn tốt hơn PKM ở cả hai mặt trận (−0.008 BPB và −0.16 BPB truy xuất). Muốn chốt kiến trúc static memory cần thêm seed, huấn luyện dài hơn, và cân nhắc cơ chế chỉ mở gate static memory khi bằng chứng trong ngữ cảnh yếu (hoặc huấn luyện bổ sung dữ liệu copy) để không đánh đổi mạch induction.
