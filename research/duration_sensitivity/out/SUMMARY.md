# Độ nhạy ngưỡng nhãn — kết quả

Nhãn: THRESHOLD_SENSITIVITY (SPEC §2). Phạm vi CHÍNH = 5coin (bỏ LUSD, FRAX; artifact thành phần S8). Phạm vi `all` chỉ tham khảo.
Mọi ô được liệt kê, không chọn ô đẹp nhất. `powered` = ≥30 hàng dương và ≥5 cụm dương; ô không đủ lực KHÔNG được diễn giải.

## Phạm vi 5coin

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 6 | 54 | 6 | 0.0025 | 0.173 | 0.009 | 0.176 [0.032,0.387] | 0.003 [-0.337,0.112] | 0.163 | có | NO_EVIDENCE |
| 0.5pct | down | 24 | 216 | 6 | 0.0098 | 0.122 | 0.019 | 0.068 [0.023,0.149] | -0.054 [-0.190,-0.007] | 0.163 | có | INSUFFICIENT_POWER |
| 0.5pct | up | 6 | 60 | 6 | 0.0006 | 0.070 | 0.040 | 0.122 [0.021,0.290] | 0.052 [-0.019,0.184] | 0.163 | có | INSUFFICIENT_POWER |
| 0.5pct | up | 24 | 223 | 6 | 0.0024 | 0.087 | 0.013 | 0.057 [0.007,0.143] | -0.031 [-0.076,0.056] | 0.163 | có | INSUFFICIENT_POWER |

## Phạm vi all

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 6 | 133 | 14 | 0.0060 | 0.429 | 0.208 | 0.366 [0.203,0.739] | -0.062 [-0.302,0.183] | 0.107 | có | NO_EVIDENCE |
| 0.5pct | down | 24 | 443 | 17 | 0.0199 | 0.438 | 0.430 | 0.572 [0.274,0.828] | 0.134 [0.004,0.224] | 0.097 | có | CONTRIBUTES |
| 0.5pct | up | 6 | 213 | 49 | 0.0023 | 0.736 | 0.726 | 0.793 [0.632,0.935] | 0.057 [0.014,0.100] | 0.057 | có | INSUFFICIENT_POWER |
| 0.5pct | up | 24 | 866 | 75 | 0.0094 | 0.802 | 0.730 | 0.792 [0.615,0.949] | -0.010 [-0.073,0.069] | 0.046 | có | INSUFFICIENT_POWER |

## Phân loại theo quy tắc đặt trước (5coin, ô 0.5% và 3%)

- Số ô: 4; đủ lực: 4
- Đếm kết luận (ô đủ lực): {'INSUFFICIENT_POWER': 3, 'NO_EVIDENCE': 1}
- **BỀN: ở mọi ô đủ lực, M2 không hơn luật M0_dir có ý nghĩa (kết luận chính không đổi khi dịch ngưỡng)**

Lưu ý: 12 ô chạy song song ⇒ nếu có 1–2 ô 'CONTRIBUTES' trên nền phần lớn ô không có, đó có thể là nhiễu đa so sánh; không khẳng định.
