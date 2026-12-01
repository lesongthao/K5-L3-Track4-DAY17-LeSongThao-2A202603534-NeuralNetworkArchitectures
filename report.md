# Báo cáo Day 17 · Neural Network Architectures

**Học viên:** Lê Sông Thao (`2A202603534`) · **Thiết bị:** CPU (`PyTorch 2.15.0+cpu`) · **Dữ liệu:** MNIST (`n_train = 55,000`, `epochs = 2`, 3 seed `0, 1, 2`)

---

## 1. So sánh MLP và CNN (3 seed) — vai trò của việc dùng chung kernel

| Model | Config | Params | `val_acc` (%) | `val_shift4` (%) | `test_acc` (%) | `shift4_acc` (%) | `p95_ms` (ms) | `train_s` (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.23 ± 0.41 | 27.96 ± 1.01 | 95.83 ± 0.34 | 29.14 ± 1.05 | 0.115 ± 0.060 | 3.80 ± 0.70 |
| `cnn` | `w8-flatten` | 9,098 | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 62.82 ± 1.45 | 2.006 ± 1.107 | 42.73 ± 2.84 |

- **Số tham số và độ chính xác:** CNN chỉ dùng **9,098 tham số** (ít hơn MLP **5.59 lần** so với 50,890), nhưng đạt `val_acc = 98.09 ± 0.12%` và `test_acc = 98.47 ± 0.11%` — vượt MLP tới **+2.86 điểm %** trên `val` và **+2.64 điểm %** trên `test`, đồng thời có độ lệch chuẩn giữa các seed nhỏ hơn hơn 3 lần (`0.12%` vs `0.41%`).
- **Vai trò của dùng chung kernel (*weight sharing*):** Trong `conv2d` (`F.unfold` + nhân ma trận), cùng một bộ lọc 3×3 được áp lên mọi vị trí cục bộ của ảnh 28×28 thay vì cấp trọng số riêng cho từng pixel như MLP. Nhờ đó, một đặc trưng học được (nét ngang, nét cong, góc nhọn) được tái sử dụng trên toàn ảnh, giúp giảm mạnh tham số, chống overfitting và tạo tính bất biến dịch chuyển cục bộ tốt hơn hẳn MLP (`val_shift4` 60.33% vs 27.96%). Tuy nhiên, CNN gốc vẫn dùng đầu phân loại `flatten` nên khi dịch 4 pixel (`shift4`), độ chính xác vẫn tụt sâu xuống 60.33% (val) và 62.82% (test).

---

## 2. Shuffle test (`--permute`, seed 0) — ảnh hưởng của vị trí tương đối giữa các pixel

| Model | Config | Ảnh gốc `val_acc` (%) | Xáo pixel `val_acc` (%) | Chênh lệch `val` | Ảnh gốc `test_acc` (%) | Xáo pixel `test_acc` (%) | Chênh lệch `test` |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 94.82 | 95.28 | +0.46 | 95.52 | 95.86 | +0.34 |
| `cnn` | `w8-flatten` | 98.18 | 94.56 | **−3.62** | 98.48 | 94.92 | **−3.56** |

- **MLP gần như miễn nhiễm với phép xáo pixel:** Vì `RawMLP` duỗi ảnh thành vector phẳng 784 phần tử và kết nối đầy đủ mọi pixel tới lớp ẩn, nó hoàn toàn không giả định hai pixel cạnh nhau có liên hệ. Khi áp cùng một hoán vị cố định lên toàn bộ train/val/test, bài toán đối với MLP tương đương về mặt hình học (chỉ đổi thứ tự cột của ma trận trọng số `W1`), nên `val_acc` thậm chí không giảm (`94.82% → 95.28%`, nằm trong biên độ nhiễu khởi tạo).
- **CNN suy giảm mạnh (−3.62 điểm % trên `val`, −3.56 điểm % trên `test`) và rơi xuống thấp hơn cả MLP:** Kernel 3×3 của CNN dựa trực tiếp vào giả định cấu trúc không gian 2D (*spatial locality*): các pixel lân cận tạo nên cạnh và nét chữ. Khi pixel bị xáo trộn ngẫu nhiên, một ô 3×3 gom 9 pixel không còn liên quan nhau, phá vỡ hoàn toàn thiên kiến quy nạp của tích chập.

---

## 3. Bước 3 — Bảng thí nghiệm ở seed 0 và phân tích đánh đổi kiến trúc

Mốc chuẩn CNN gốc ở seed 0: `val_acc = 98.18%`, `val_shift4 = 61.40%`. Ngưỡng lọc theo Rubric: giữ các cấu hình có **`val_acc ≥ 97.68%`** (giảm tối đa 0.5 điểm % so với CNN gốc), sau đó chọn cấu hình có **`val_shift4` cao nhất**.

| Model | Config | Loại thử nghiệm | Params | `val_acc` (%) | Đạt ngưỡng? | `val_shift4` (%) | `p95_ms` (ms) | `train_s` (s) |
|---|---|---|---:|---:|:---:|---:|---:|---:|
| `cnn` | `w8-flatten` | Baseline (gốc) | 9,098 | 98.18 | Mốc | 61.40 | 3.284 | 40.4 |
| `cnn` | `w8-flatten-bn` | Riêng lẻ 1 (BatchNorm) | 9,146 | 98.16 | Đạt | 64.16 | 0.429 | 22.7 |
| `cnn` | `w8-flatten-aug2` | Riêng lẻ 2 (Augment ±2px) | 9,098 | 98.02 | Đạt | 90.94 | 0.585 | 23.1 |
| `cnn` | `w8-gap` | Riêng lẻ 3 (Head GAP) | 1,418 | 66.14 | Loại | 64.86 | 0.640 | 24.4 |
| `lstm` | `default` | Riêng lẻ 4 (Recurrence) | 24,714 | 96.98 | Loại | 49.82 | 0.783 | 13.2 |
| `cnn_attn` | `default` | Riêng lẻ 5 (CNN+Attention) | 15,306 | 97.82 | Đạt | 86.80 | 1.296 | 35.0 |
| `vit` | `default` | Riêng lẻ 6 (Transformer) | 19,594 | 93.42 | Loại | 55.46 | 1.890 | 31.2 |
| `cnn` | `w8-flatten-bn-aug2` | Ghép (BN + Augment) | 9,146 | 97.86 | Đạt | 89.70 | 0.576 | 23.8 |
| **`cnn_attn`** | **`default-aug2`** | **Ghép (CNN+Attn + Augment)** | **15,306** | **97.76** | **Đạt** | **95.40** | **0.674** | **37.2** |

- **So sánh kiến trúc khác với CNN gốc và sự đánh đổi:**
  - **`cnn_attn` (`default`, 15,306 tham số):** Dùng conv stem trích xuất bản đồ 7×7 rồi chạy 1 block self-attention trên 49 vị trí và tổng hợp toàn cục. Dù chưa có augmentation, `cnn_attn` đã đẩy `val_shift4` từ `61.40%` lên **`86.80%`** (+25.40 điểm %) nhờ cơ chế chú ý toàn cục không bị neo cứng vào toạ độ `flatten`, chỉ đánh đổi −0.36 điểm % `val_acc` (`97.82%`) và tăng 1.68× tham số so với CNN gốc.
  - **`lstm` (`default`, 24,714 tham số):** Huấn luyện nhanh nhất trong các kiến trúc tuần tự (`13.2s`), nhưng đọc từng hàng 28 pixel nên nhạy với dịch ngang (`val_shift4 = 49.82%`) và `val_acc = 96.98%` thấp hơn CNN gốc.
  - **`vit` (`default`, 19,594 tham số):** Chia ảnh thành 49 patch 4×4 nhưng thiếu thiên kiến quy nạp cục bộ nên chỉ đạt `val_acc = 93.42%` trong 2 epoch và độ trễ cao nhất (`p95_ms = 1.890 ms`).
  - **`cnn w8-gap` (1,418 tham số):** Gần như bất biến dịch (`val_acc = 66.14%` vs `val_shift4 = 64.86%`), nhưng với chỉ 16 kênh đầu ra và loại bỏ hoàn toàn thông tin vị trí tương đối, mạng khó phân biệt các chữ số đối xứng hoặc khác vị trí vòng tròn (như 6 và 9).

---

## 4. Cấu hình đã chọn, kết quả qua 3 seed và rủi ro thực tế

- **Cấu hình chọn:** Model **`cnn_attn`**, config **`default-aug2`** (`python train.py --model cnn_attn --augment 2`).
- **Lý do chọn (theo tập `val` ở seed 0):** Sau khi đo riêng `cnn_attn` (`val_shift4 = 86.80%`) và `augment 2` (`90.94%`), lượt ghép `cnn_attn default-aug2` vẫn giữ `val_acc = 97.76%` (đạt ngưỡng `≥ 97.68%`) và đạt **`val_shift4 = 95.40%`** — cao nhất trong toàn bộ các cấu hình thử nghiệm, vượt cả `cnn w8-flatten-aug2` (`90.94%`) tới +4.46 điểm %.

| Model & Config (3 seed) | Params | `val_acc` (%) | `val_shift4` (%) | `test_acc` (%) | `shift2_acc` (%) | `shift4_acc` (%) | `p95_ms` (ms) | `train_s` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn w8-flatten` (gốc) | 9,098 | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 95.29 ± 0.66 | 62.82 ± 1.45 | 2.006 ± 1.107 | 42.73 ± 2.84 |
| **`cnn_attn default-aug2`** | **15,306** | **97.57 ± 0.19** | **95.37 ± 0.09** | **98.00 ± 0.15** | **97.64 ± 0.13** | **96.05 ± 0.32** | **1.199 ± 0.504** | **37.27 ± 0.21** |

- **Đánh giá qua 3 seed:** Trên tập `test`, `cnn_attn default-aug2` chỉ đánh đổi nhẹ `−0.47 điểm %` trên ảnh căn giữa (`98.00%` vs `98.47%`), nhưng tăng mạnh **`+2.35 điểm %`** ở dịch 2px (`97.64%` vs `95.29%`) và tăng vượt trội **`+33.23 điểm %`** ở dịch 4px (`96.05 ± 0.32%` vs `62.82 ± 1.45%`), đồng thời có phương sai cực thấp (`±0.09%` trên `val_shift4`) và thời gian huấn luyện thậm chí nhanh hơn CNN gốc viết tay bằng `unfold` (`37.27s` vs `42.73s`).
- **Rủi ro khi triển khai thực tế:**
  1. Mô hình mới chỉ được tăng cường bằng dịch chuyển tịnh tiến (`±2px`) trên ảnh nền đen chuẩn hoá MNIST; ngoài thực tế (camera quét hoá đơn, biển số, biểu mẫu viết tay), chữ số còn gặp **xoay góc, co giãn kích thước, thay đổi ánh sáng/tương phản và nhiễu nền** — các biến dạng này chưa có trong tập huấn luyện nên độ chính xác có thể giảm mạnh.
  2. Do không dùng mã hoá vị trí tuyệt đối cứng ở đầu ra, các cặp chữ số đối xứng hình học hoặc dễ bị đảo (như `6` vs `9`) có nguy cơ nhầm lẫn cao hơn khi kết hợp với góc nghiêng lớn.

---

## 5. Bonus · Diffusion (`TinyUNet`, 349,633 tham số, 3 epochs, 55,000 ảnh)

Quá trình huấn luyện trên CPU mất `792.0s` (`loss` giảm từ `0.1323` ở epoch 1 → `0.0422` ở epoch 2 → `0.0364` ở epoch 3). Số đo sinh 64 ảnh bằng `ddim_eta1` từ `diffusion.csv`:

| Số lần gọi mạng | Ảnh mẫu | Thời gian sinh 64 ảnh (`seconds_for_64`) | Độ trễ mỗi lần gọi (`ms_per_call`) | Tốc độ so với 200 bước | Nhận xét chất lượng ảnh |
|---:|---|---:|---:|---:|---|
| 200 | `samples_200.png` | 15.07 s | 75.3 ms | 1.0× | Nền đen sạch, nét chữ sắc gọn, phân biệt rõ nhiều chữ số (`1, 4, 3, 6, 9, 0, 7, 2`) |
| 20 | `samples_20.png` | 1.59 s | 79.4 ms | **9.5×** | Nền vẫn sạch, hình dáng chữ số rõ ràng gần tương đương 200 bước — điểm cân bằng tốt nhất |
| 5 | `samples_5.png` | 0.42 s | 83.5 ms | **35.9×** | Nền còn nhiễu hạt mờ, nhiều nét chữ nhòe/đứt đoạn và méo hình do bước nhảy quá lớn |

- **Kết luận về độ trễ và chất lượng:** Thời gian sinh ảnh tỉ lệ tuyến tính chặt chẽ với số lần gọi mạng (`0.42s → 1.59s → 15.07s`, mỗi lần gọi U-Net tốn ổn định `~75–84 ms` trên CPU). Dùng DDIM 20 bước giảm thời gian suy luận gần 10 lần mà vẫn giữ được chất lượng hình ảnh rất gần với 200 bước; ngược lại giảm xuống 5 bước làm sai số rời rạc hoá tăng mạnh khiến chữ số bị mờ và vỡ nét.
