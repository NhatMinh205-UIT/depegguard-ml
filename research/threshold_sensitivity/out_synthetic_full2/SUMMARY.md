# Độ nhạy ngưỡng nhãn — kết quả

Nhãn: THRESHOLD_SENSITIVITY (SPEC §2). Phạm vi CHÍNH = 5coin (bỏ LUSD, FRAX; artifact thành phần S8). Phạm vi `all` chỉ tham khảo.
Mọi ô được liệt kê, không chọn ô đẹp nhất. `powered` = ≥30 hàng dương và ≥5 cụm dương; ô không đủ lực KHÔNG được diễn giải.

## Phạm vi 5coin

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 24 | 264 | 8 | 0.0215 | 0.084 | 0.307 | 0.324 [0.283,0.381] | 0.239 [0.191,0.319] | 0.142 | có | CONTRIBUTES |

## Phạm vi all

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 24 | 336 | 9 | 0.0182 | 0.074 | 0.298 | 0.301 [0.247,0.349] | 0.227 [0.190,0.264] | 0.133 | có | CONTRIBUTES |

## Phân loại theo quy tắc đặt trước (5coin, ô 0.5% và 3%)

- Số ô: 1; đủ lực: 1
- Đếm kết luận (ô đủ lực): {'CONTRIBUTES': 1}
- **ĐỔI: ở mọi ô đủ lực M2 hơn luật — kết luận chính KHÔNG bền theo ngưỡng**

Lưu ý: 12 ô chạy song song ⇒ nếu có 1–2 ô 'CONTRIBUTES' trên nền phần lớn ô không có, đó có thể là nhiễu đa so sánh; không khẳng định.
