# Độ nhạy ngưỡng nhãn — kết quả

Nhãn: THRESHOLD_SENSITIVITY (SPEC §2). Phạm vi CHÍNH = 5coin (bỏ LUSD, FRAX; artifact thành phần S8). Phạm vi `all` chỉ tham khảo.
Mọi ô được liệt kê, không chọn ô đẹp nhất. `powered` = ≥30 hàng dương và ≥5 cụm dương; ô không đủ lực KHÔNG được diễn giải.

## Phạm vi 5coin

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 1 | 12 | 8 | 0.0003 | 0.394 | 0.234 | 0.143 [0.056,0.365] | -0.252 [-0.621,0.038] | 0.142 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 0.5pct | down | 6 | 67 | 8 | 0.0016 | 0.204 | 0.044 | 0.141 [0.020,0.301] | -0.063 [-0.264,0.043] | 0.142 | có | NO_EVIDENCE |
| 0.5pct | down | 24 | 275 | 8 | 0.0067 | 0.093 | 0.007 | 0.042 [0.010,0.105] | -0.052 [-0.149,0.003] | 0.142 | có | INSUFFICIENT_POWER |
| 1pct | down | 1 | 6 | 4 | 0.0006 | 0.314 | 0.280 | 0.153 [0.065,0.753] | -0.161 [-0.337,0.085] | 0.200 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 1pct | down | 6 | 36 | 4 | 0.0039 | 0.194 | 0.013 | 0.218 [0.056,0.427] | 0.024 [-0.125,0.082] | 0.200 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 1pct | down | 24 | 144 | 4 | 0.0155 | 0.195 | 0.035 | 0.067 [0.004,0.310] | -0.127 [-0.350,0.024] | 0.200 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 3pct | down | 1 | 5 | 3 | 0.0011 | 0.308 | 0.110 | 0.171 [0.001,0.360] | -0.138 [-0.662,0.001] | 0.231 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 3pct | down | 6 | 30 | 3 | 0.0064 | 0.179 | 0.025 | 0.176 [0.006,0.396] | -0.003 [-0.168,0.012] | 0.231 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 3pct | down | 24 | 120 | 3 | 0.0259 | 0.152 | 0.050 | 0.167 [0.013,0.288] | 0.014 [-0.197,0.039] | 0.231 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 0.5pct | up | 1 | 13 | 7 | 0.0001 | 0.042 | 0.006 | 0.015 [0.005,0.037] | -0.027 [-0.088,0.003] | 0.151 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 0.5pct | up | 6 | 81 | 7 | 0.0009 | 0.084 | 0.017 | 0.032 [0.010,0.055] | -0.051 [-0.148,0.003] | 0.151 | có | NO_EVIDENCE |
| 0.5pct | up | 24 | 300 | 7 | 0.0033 | 0.138 | 0.009 | 0.048 [0.011,0.099] | -0.091 [-0.161,0.003] | 0.151 | có | NO_EVIDENCE |
| 1pct | up | 1 | 3 | 3 | 0.0000 | 0.054 | 0.006 | 0.002 [0.000,0.018] | -0.052 [-0.333,0.001] | 0.231 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 1pct | up | 6 | 18 | 3 | 0.0003 | 0.019 | 0.000 | 0.007 [0.000,0.019] | -0.012 [-0.076,0.011] | 0.231 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 1pct | up | 24 | 71 | 3 | 0.0010 | 0.010 | 0.002 | 0.002 [0.000,0.006] | -0.009 [-0.046,-0.001] | 0.231 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| nan | nan | 1 | — | — | — | — | — | — [—,—] | — [—,—] | — | có | nan |
| nan | nan | 6 | — | — | — | — | — | — [—,—] | — [—,—] | — | có | nan |
| nan | nan | 24 | — | — | — | — | — | — [—,—] | — [—,—] | — | có | nan |

## Phạm vi all

| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5pct | down | 1 | 29 | 15 | 0.0007 | 0.265 | 0.145 | 0.121 [0.085,0.224] | -0.144 [-0.350,0.008] | 0.103 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 0.5pct | down | 6 | 149 | 18 | 0.0036 | 0.353 | 0.297 | 0.454 [0.287,0.617] | 0.101 [-0.074,0.221] | 0.094 | có | WEAK_EVIDENCE |
| 0.5pct | down | 24 | 505 | 25 | 0.0123 | 0.293 | 0.413 | 0.522 [0.302,0.725] | 0.229 [0.114,0.314] | 0.080 | có | CONTRIBUTES |
| 1pct | down | 1 | 14 | 8 | 0.0014 | 0.256 | 0.162 | 0.114 [0.054,0.191] | -0.142 [-0.300,-0.056] | 0.142 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 1pct | down | 6 | 70 | 8 | 0.0074 | 0.341 | 0.088 | 0.386 [0.276,0.553] | 0.046 [-0.283,0.191] | 0.142 | có | INSUFFICIENT_POWER |
| 1pct | down | 24 | 244 | 8 | 0.0258 | 0.424 | 0.190 | 0.423 [0.153,0.765] | -0.000 [-0.224,0.172] | 0.142 | có | INSUFFICIENT_POWER |
| 3pct | down | 1 | 7 | 4 | 0.0014 | 0.261 | 0.094 | 0.124 [0.005,0.290] | -0.137 [-0.435,-0.103] | 0.200 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 3pct | down | 6 | 40 | 4 | 0.0084 | 0.194 | 0.098 | 0.138 [0.036,0.614] | -0.056 [-0.264,0.076] | 0.200 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 3pct | down | 24 | 134 | 4 | 0.0285 | 0.181 | 0.073 | 0.165 [0.029,0.259] | -0.016 [-0.400,0.043] | 0.200 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 0.5pct | up | 1 | 23 | 13 | 0.0002 | 0.070 | 0.040 | 0.073 [0.016,0.207] | 0.003 [-0.070,0.076] | 0.111 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 0.5pct | up | 6 | 114 | 19 | 0.0012 | 0.119 | 0.164 | 0.249 [0.111,0.513] | 0.130 [-0.010,0.342] | 0.092 | có | WEAK_EVIDENCE |
| 0.5pct | up | 24 | 426 | 25 | 0.0047 | 0.206 | 0.262 | 0.364 [0.210,0.659] | 0.158 [-0.001,0.404] | 0.080 | có | WEAK_EVIDENCE |
| 1pct | up | 1 | 15 | 10 | 0.0002 | 0.112 | 0.052 | 0.056 [0.016,0.180] | -0.056 [-0.197,0.058] | 0.127 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 1pct | up | 6 | 60 | 15 | 0.0009 | 0.318 | 0.422 | 0.352 [0.187,0.624] | 0.035 [-0.221,0.227] | 0.103 | có | INSUFFICIENT_POWER |
| 1pct | up | 24 | 254 | 25 | 0.0036 | 0.501 | 0.609 | 0.641 [0.385,0.922] | 0.140 [0.030,0.215] | 0.080 | có | CONTRIBUTES |
| 3pct | up | 1 | 21 | 11 | 0.0007 | 0.143 | 0.059 | 0.056 [0.028,0.106] | -0.087 [-0.208,-0.013] | 0.121 | KHÔNG | INSUFFICIENT_POWER (không diễn giải) |
| 3pct | up | 6 | 73 | 17 | 0.0024 | 0.496 | 0.635 | 0.481 [0.277,0.897] | -0.015 [-0.203,0.300] | 0.097 | có | NO_EVIDENCE |
| 3pct | up | 24 | 225 | 19 | 0.0076 | 0.864 | 0.792 | 0.827 [0.613,1.000] | -0.037 [-0.267,0.220] | 0.092 | có | NO_EVIDENCE |

## Phân loại theo quy tắc đặt trước (5coin, ô 0.5% và 3%)

- Số ô: 12; đủ lực: 4
- Đếm kết luận (ô đủ lực): {'NO_EVIDENCE': 3, 'INSUFFICIENT_POWER': 1}
- **BỀN: ở mọi ô đủ lực, M2 không hơn luật M0_dir có ý nghĩa (kết luận chính không đổi khi dịch ngưỡng)**

Lưu ý: 12 ô chạy song song ⇒ nếu có 1–2 ô 'CONTRIBUTES' trên nền phần lớn ô không có, đó có thể là nhiễu đa so sánh; không khẳng định.
