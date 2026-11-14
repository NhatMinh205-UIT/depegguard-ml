# SUMMARY — Split ablation (post-hoc)

> SPLIT_ABLATION — post-hoc, không phải kết quả chính; không dùng chọn lại mô hình (SPEC §15)

Tạo lúc 2026-11-09T10:56:34.841377+00:00 · script sha256 `fdb7057035fec75d…` · n_boot=1000

## ⚠ KẾT QUẢ KHÔNG HỢP LỆ — có cổng hỏng, không báo cáo các số bên dưới

## 1. Cổng hợp lệ

| Ô | Cổng | Trạng thái | Đạt |
|---|---|---|---|
| R_n1_1pct_down_24h | G1 tái tạo run1 M0_dir_down | REPRODUCED | ✔ |
| R_n1_1pct_down_24h | G1 tái tạo run1 M2 | REPRODUCED | ✔ |
| R_n1_1pct_down_24h | G2 điều khiển M0_dir (5coin) | CONTROL_VIOLATED (độ lệch 7.32e-06) | ✘ |
| R_n1_1pct_down_24h | G2 điều khiển M0_dir (all) | CONTROL_VIOLATED (độ lệch 2.06e-05) | ✘ |
| R_n1_1pct_down_6h | G1 tái tạo run1 M0_dir_down | REPRODUCED | ✔ |
| R_n1_1pct_down_6h | G1 tái tạo run1 M2 | REPRODUCED | ✔ |
| R_n1_1pct_down_6h | G2 điều khiển M0_dir (5coin) | CONTROL_VIOLATED (độ lệch 3.96e-04) | ✘ |
| R_n1_1pct_down_6h | G2 điều khiển M0_dir (all) | CONTROL_VIOLATED (độ lệch 1.89e-04) | ✘ |
| toàn bộ | G3 hash code train_v2 không đổi | True | ✔ |

## 2. Cơ chế: tỷ lệ hàng dương của test có CÙNG sự kiện trong train

| Ô | loeo | block | random |
|---|---|---|---|
| R_n1_1pct_down_24h | 0.000 | 0.000 | 0.996 |
| R_n1_1pct_down_6h | 0.000 | 0.000 | 0.943 |

## 3. Kết quả trên tập chấm điểm chung U (so sánh được giữa các cách chia)

### R_n1_1pct_down 24h (chính)

**Phạm vi coin: all**  _(có LUSD/FRAX — artifact thành phần, S8)_

| Mô hình | Chia | hàng dương | cụm dương | tỷ lệ dương | PR-AUC [CI95] | lift | recall hàng@FPR1% | F1@FPR1% | lead trung vị (h) | power |
|---|---|---|---|---|---|---|---|---|---|---|
| M0_dir_down | loeo | 244 | 8 | 0.026 | 0.424 [0.151; 0.797] | 16.396 | 0.570 | 0.482 | 19.000 | OK |
| M0_dir_down | block | 244 | 8 | 0.026 | 0.424 [0.151; 0.797] | 16.396 | 0.656 | 0.387 | 22.000 | OK |
| M0_dir_down | random | 244 | 8 | 0.026 | 0.424 [0.151; 0.797] | 16.397 | 0.561 | 0.477 | 19.000 | OK |
| M2 | loeo | 244 | 8 | 0.026 | 0.423 [0.153; 0.765] | 16.395 | 0.693 | 0.381 | 22.000 | OK |
| M2 | block | 244 | 8 | 0.026 | 0.466 [0.155; 0.750] | 18.040 | 0.701 | 0.393 | 22.000 | OK |
| M2 | random | 244 | 8 | 0.026 | 0.992 [0.977; 0.999] | 38.408 | 1.000 | 0.477 | 24.000 | OK |

**Phạm vi coin: 5coin**  _(bỏ LUSD, FRAX)_

| Mô hình | Chia | hàng dương | cụm dương | tỷ lệ dương | PR-AUC [CI95] | lift | recall hàng@FPR1% | F1@FPR1% | lead trung vị (h) | power |
|---|---|---|---|---|---|---|---|---|---|---|
| M0_dir_down | loeo | 144 | 4 | 0.015 | 0.195 [0.022; 0.426] | 12.587 | 0.444 | 0.321 | 14.000 | INSUFFICIENT_POWER |
| M0_dir_down | block | 144 | 4 | 0.015 | 0.195 [0.022; 0.426] | 12.587 | 0.507 | 0.230 | 18.000 | INSUFFICIENT_POWER |
| M0_dir_down | random | 144 | 4 | 0.015 | 0.195 [0.022; 0.426] | 12.587 | 0.424 | 0.308 | 15.000 | INSUFFICIENT_POWER |
| M2 | loeo | 144 | 4 | 0.015 | 0.067 [0.004; 0.310] | 4.351 | 0.479 | 0.210 | 17.000 | INSUFFICIENT_POWER |
| M2 | block | 144 | 4 | 0.015 | 0.263 [0.006; 0.580] | 17.042 | 0.493 | 0.221 | 17.000 | INSUFFICIENT_POWER |
| M2 | random | 144 | 4 | 0.015 | 0.991 [0.981; 0.996] | 64.097 | 1.000 | 0.356 | 24.000 | INSUFFICIENT_POWER |

### R_n1_1pct_down 6h (chính)

**Phạm vi coin: all**  _(có LUSD/FRAX — artifact thành phần, S8)_

| Mô hình | Chia | hàng dương | cụm dương | tỷ lệ dương | PR-AUC [CI95] | lift | recall hàng@FPR1% | F1@FPR1% | lead trung vị (h) | power |
|---|---|---|---|---|---|---|---|---|---|---|
| M0_dir_down | loeo | 70 | 8 | 0.007 | 0.341 [0.196; 0.778] | 46.256 | 0.743 | 0.266 | 5.000 | OK |
| M0_dir_down | block | 70 | 8 | 0.007 | 0.341 [0.196; 0.778] | 46.256 | 0.786 | 0.172 | 5.000 | OK |
| M0_dir_down | random | 70 | 8 | 0.007 | 0.341 [0.196; 0.778] | 46.281 | 0.743 | 0.266 | 5.000 | OK |
| M2 | loeo | 70 | 8 | 0.007 | 0.386 [0.276; 0.553] | 52.467 | 0.843 | 0.181 | 6.000 | OK |
| M2 | block | 70 | 8 | 0.007 | 0.352 [0.174; 0.607] | 47.767 | 0.771 | 0.150 | 6.000 | OK |
| M2 | random | 70 | 8 | 0.007 | 0.918 [0.863; 0.959] | 124.602 | 1.000 | 0.212 | 14.000 | OK |

**Phạm vi coin: 5coin**  _(bỏ LUSD, FRAX)_

| Mô hình | Chia | hàng dương | cụm dương | tỷ lệ dương | PR-AUC [CI95] | lift | recall hàng@FPR1% | F1@FPR1% | lead trung vị (h) | power |
|---|---|---|---|---|---|---|---|---|---|---|
| M0_dir_down | loeo | 36 | 4 | 0.004 | 0.194 [0.054; 0.488] | 50.375 | 0.694 | 0.173 | 14.000 | INSUFFICIENT_POWER |
| M0_dir_down | block | 36 | 4 | 0.004 | 0.194 [0.054; 0.488] | 50.375 | 0.722 | 0.098 | 18.000 | INSUFFICIENT_POWER |
| M0_dir_down | random | 36 | 4 | 0.004 | 0.195 [0.054; 0.488] | 50.478 | 0.694 | 0.174 | 15.000 | INSUFFICIENT_POWER |
| M2 | loeo | 36 | 4 | 0.004 | 0.218 [0.056; 0.427] | 56.569 | 0.694 | 0.106 | 17.000 | INSUFFICIENT_POWER |
| M2 | block | 36 | 4 | 0.004 | 0.133 [0.025; 0.452] | 34.570 | 0.639 | 0.087 | 13.000 | INSUFFICIENT_POWER |
| M2 | random | 36 | 4 | 0.004 | 0.859 [0.814; 0.904] | 222.862 | 1.000 | 0.149 | 21.500 | INSUFFICIENT_POWER |

## 4. Phán quyết theo quy tắc đã đăng ký (PLAN §4) — M2, random so với LOEO

**Phạm vi all**

| Ô | PR-AUC random | PR-AUC LOEO | Phán quyết | power |
|---|---|---|---|---|
| R_n1_1pct_down 24h | 0.992 | 0.423 | CLEAR | OK |
| R_n1_1pct_down 6h | 0.918 | 0.386 | CLEAR | OK |

→ Kết luận chung phạm vi **all**: **SUPPORTED**

**Phạm vi 5coin**

| Ô | PR-AUC random | PR-AUC LOEO | Phán quyết | power |
|---|---|---|---|---|
| R_n1_1pct_down 24h | 0.991 | 0.067 | CLEAR | INSUFFICIENT_POWER |
| R_n1_1pct_down 6h | 0.859 | 0.218 | CLEAR | INSUFFICIENT_POWER |

→ Kết luận chung phạm vi **5coin**: **SUPPORTED** (chỉ để tham khảo, không dùng lật kết luận)

## 5. Lưu ý đọc kết quả

- Đây là phân tích post-hoc; không dùng để chọn mô hình. Không nói "tốt hơn bài báo".
- Random-vs-LOEO lẫn khác biệt cỡ tập train. `block` không bắt buộc nằm giữa hai mức còn lại.
- Phạm vi `all` chứa artifact thành phần LUSD/FRAX; phạm vi `5coin` thường INSUFFICIENT_POWER.
- Số của Lee et al. không tái tạo được từ đây: nhãn của họ là ngưỡng vi mô (23–26% dương), dữ liệu hằng ngày.
