# Độ nhạy ngưỡng nhãn — kết quả

Nhãn: THRESHOLD_SENSITIVITY (SPEC §2). Phạm vi CHÍNH = 5coin (bỏ LUSD, FRAX; artifact thành phần S8). Phạm vi `all` chỉ tham khảo.
Mọi ô được liệt kê, không chọn ô đẹp nhất. `powered` = ≥30 hàng dương và ≥5 cụm dương; ô không đủ lực KHÔNG được diễn giải.

## Phạm vi 5coin

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 6 | 66 | 8 | 0.0054 | 0.097 | 0.599 | 0.562 [0.490,0.685] | 0.465 [0.375,0.628] | 0.142 | có | CONTRIBUTES |
| 3pct | up | 6 | 48 | 5 | 0.0039 | 0.002 | 0.543 | 0.548 [0.408,0.627] | 0.546 [0.407,0.623] | 0.179 | có | CONTRIBUTES |

## Phạm vi all

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 6 | 84 | 9 | 0.0046 | 0.080 | 0.539 | 0.465 [0.423,0.523] | 0.385 [0.325,0.465] | 0.133 | có | CONTRIBUTES |
| 3pct | up | 6 | 84 | 9 | 0.0046 | 0.002 | 0.490 | 0.438 [0.315,0.526] | 0.436 [0.313,0.523] | 0.133 | có | CONTRIBUTES |

## Phân loại theo quy tắc đặt trước (5coin, ô 0.5% và 3%)

- Số ô: 2; đủ lực: 2
- Đếm kết luận (ô đủ lực): {'CONTRIBUTES': 2}
- **ĐỔI: ở mọi ô đủ lực M2 hơn luật — kết luận chính KHÔNG bền theo ngưỡng**

Lưu ý: 12 ô chạy song song ⇒ nếu có 1–2 ô 'CONTRIBUTES' trên nền phần lớn ô không có, đó có thể là nhiễu đa so sánh; không khẳng định.
