# Cảnh báo giả / tháng / coin — walk-forward (θ khóa trên validation, FPR danh nghĩa 1%)

HẬU KIỂM MỞ RỘNG SAU ĐÓNG BĂNG (Post-freeze Exploratory / Sensitivity Check) — run1 giữ nguyên là kết quả chính; không dùng để chọn lại mô hình (SPEC §15)

Định nghĩa: hàng-giờ cảnh báo trên hàng NỀN (ngoài vùng sự kiện ±7 ngày, nhãn 0) chia cho số tháng-coin có θ (730,5 giờ/tháng). Bảng 1 đếm hàng-giờ; bảng 2 đếm ĐỢT (chuỗi giờ liên tiếp = 1 đợt); bảng 3 là FPR thực đo được (nominal = 1%). Số tháng-coin nhỏ ở LUSD/FRAX (vài chục giờ nền) nên `[all]` kém ổn định hơn `[5coin]`; kết luận chính đọc ở `[5coin]`.

## 1. Hàng-giờ cảnh báo giả / tháng / coin

| Ô | Phạm vi | M0 | M0_dir | M2 |
|---|---|---|---|---|
| R_n1_1pct_down_1h | [5coin] | 16.74 | 30.50 | 10.86 |
| R_n1_1pct_down_1h | [all] | 19.34 | 31.04 | 13.03 |
| R_n1_1pct_down_24h | [5coin] | 19.74 | 32.63 | 19.22 |
| R_n1_1pct_down_24h | [all] | 19.85 | 32.62 | 19.32 |
| R_n1_1pct_down_6h | [5coin] | 19.33 | 32.20 | 27.33 |
| R_n1_1pct_down_6h | [all] | 20.00 | 32.22 | 28.10 |
| R_n1_1pct_up_1h | [5coin] | 17.07 | 19.85 | 12.50 |
| R_n1_1pct_up_1h | [all] | 18.03 | 20.07 | 13.52 |
| R_n1_1pct_up_24h | [5coin] | 19.71 | 21.92 | 19.02 |
| R_n1_1pct_up_24h | [all] | 19.70 | 21.92 | 19.04 |
| R_n1_1pct_up_6h | [5coin] | 19.44 | 21.41 | 11.72 |
| R_n1_1pct_up_6h | [all] | 19.51 | 21.40 | 11.71 |

## 2. Đợt cảnh báo giả / tháng / coin

| Ô | Phạm vi | M0 | M0_dir | M2 |
|---|---|---|---|---|
| R_n1_1pct_down_1h | [5coin] | 3.23 | 4.28 | 4.99 |
| R_n1_1pct_down_1h | [all] | 4.44 | 4.72 | 6.07 |
| R_n1_1pct_down_24h | [5coin] | 3.51 | 4.44 | 3.84 |
| R_n1_1pct_down_24h | [all] | 3.53 | 4.44 | 3.85 |
| R_n1_1pct_down_6h | [5coin] | 3.51 | 4.51 | 4.10 |
| R_n1_1pct_down_6h | [all] | 3.58 | 4.53 | 4.18 |
| R_n1_1pct_up_1h | [5coin] | 4.00 | 3.40 | 6.36 |
| R_n1_1pct_up_1h | [all] | 4.64 | 3.62 | 7.15 |
| R_n1_1pct_up_24h | [5coin] | 4.19 | 3.24 | 4.39 |
| R_n1_1pct_up_24h | [all] | 4.19 | 3.24 | 4.39 |
| R_n1_1pct_up_6h | [5coin] | 4.16 | 3.36 | 5.26 |
| R_n1_1pct_up_6h | [all] | 4.17 | 3.36 | 5.26 |

## 3. FPR thực đo được trên toàn bộ hàng nhãn 0 của walk-forward (nominal 1%; phạm vi `all`)

| Ô | M0 | M0_dir | M2 |
|---|---|---|---|
| R_n1_1pct_down_1h | 2.59% | 4.65% | 1.86% |
| R_n1_1pct_down_24h | 2.88% | 4.77% | 2.81% |
| R_n1_1pct_down_6h | 2.94% | 4.76% | 4.19% |
| R_n1_1pct_up_1h | 2.56% | 2.94% | 2.07% |
| R_n1_1pct_up_24h | 3.01% | 3.14% | 2.31% |
| R_n1_1pct_up_6h | 2.98% | 3.08% | 1.88% |
