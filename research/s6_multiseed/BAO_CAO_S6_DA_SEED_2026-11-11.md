# Báo cáo R1: S6 đa seed — GraphSAGE/GAT so với baseline độc lập M5x — 2026-11-11 (bổ sung ô up 12/11)

Nhãn: **post-hoc**; quy tắc viết trước khi chạy: `plan_s6_multiseed_2026-11-11`. Script: `research/s6_multiseed/` (run + score); kết quả `research/s6_multiseed/out_score/` (ô down) và `out_score_up/` (ô up). Run1 vẫn là kết quả chính. Người làm: Claude (tự rà soát, chưa độc lập); Minh chạy trên PC của run1.

## 0. Kết luận ngắn (cập nhật: bốn ô down và up)
1. **Kiểm tái lập đạt ở cả bốn ô**: seed gốc (k = 0) của M5a, M5b, M5x khớp OOF run1 với max|Δscore| = 0 (ô down: cả seed+1, seed+2 của M5a khớp `s6_ust_edges`; ô up: chỉ có đối chứng seed+0 so với run1, 6/6 đạt). Huấn luyện tất định trên PC này.
2. **Chạy một seed là không đủ tin ở phạm vi `all`**: PR-AUC của M5a dao động 0,207–0,312 giữa 6 seed ở down 24h (R = 0,106), 0,072–0,201 ở down 6h (R = 0,129), 0,617–0,658 ở up 24h (R = 0,041), 0,214–0,300 ở up 6h (R = 0,086).
3. **Đồ thị không hơn baseline độc lập M5x, ở cả hai chiều.** Ở `all` (4 ô đủ lực): M5a − M5x trung bình −0,085 (down 24h), −0,045 (down 6h), −0,005 (up 24h), −0,080 (up 6h); **0 verdict CONTRIBUTES trong 24 lần so sánh (4 ô × 6 seed)**; cả bốn ô phân loại ỔN ĐỊNH_KHÔNG_ÍCH. M5b − M5x: −0,215, −0,146, −0,487, −0,255; ỔN ĐỊNH_CÓ_HẠI ở 3/4 ô (down 24h, up 24h, up 6h), NHẠY_SEED ở down 6h (mọi điểm ước lượng âm).
4. **Ở 5coin (phạm vi chính) cả 24 phép so sánh (12 down, 12 up) đều KHÔNG_ĐỦ_LỰC.** Không kết luận được. Ô up còn yếu hơn: chỉ 71 hàng dương (up 24h) và 18 (up 6h), tỷ lệ dương 0,10% và 0,026%; PR-AUC của cả ba mô hình ≈ 0,001–0,002 (cỡ tỷ lệ dương, không đo được kỹ năng).
5. **Terra → USDT, ô down 24h, FPR 1%**: M5a không bắt hàng dương nào của USDT ở cả 6 seed (0/24); M5b bắt 10–17/24; M5x 15–17/24; M2 16/24; M0_dir 14/24. (Chỉ ô down; Terra không áp dụng cho ô up.)
6. **Tác động lên H3.4 (GNN tĩnh)**: "không có bằng chứng đồ thị giúp" **chắc hơn và phủ cả hai chiều** (6 seed, 4 ô đủ lực ở `all`, khoảng ồn kèm theo). T-GNN (dynamic) vẫn không làm được.

## 1. Kiểm tái lập (cổng PLAN §4)
| Ô | Kiểm | max\|Δscore\| | Kết quả |
|---|---|---|---|
| down 24h, down 6h | M5a, M5b, M5x seed+0 vs run1 | 0,0 | đạt |
| down 24h, down 6h | M5a seed+1, seed+2 vs `s6_ust_edges/M5a_orig_seed{1,2}` | 0,0 | đạt |
| up 24h, up 6h (12/11) | M5a, M5b, M5x seed+0 vs run1 | 0,0 (6/6) | đạt |
M5x **có** phụ thuộc seed (không phải hằng) nhưng ít: R = 0,030 (down 24h), 0,027 (down 6h), 0,013 (up 24h), 0,033 (up 6h) ở `all`.
Ghi chú: lần chạy thử ở môi trường khác (Linux CPU) của phiên làm việc không tái lập được; kết quả ở đó đã loại, chỉ số dưới đây chạy trên PC của run1. Ô up chạy ≈ 8,3 giờ (train) rồi chấm.

## 2. PR-AUC theo seed, phạm vi `all` (7 coin; có artifact LUSD/FRAX)
| Ô | Mô hình | Trung bình | SD | min – max | R | run1 (hạng/6) |
|---|---|---|---|---|---|---|
| down 24h | M5a | 0,265 | 0,043 | 0,207 – 0,312 | 0,106 | 0,312 (1) |
| down 24h | M5b | 0,135 | 0,036 | 0,107 – 0,204 | 0,097 | 0,108 (5) |
| down 24h | M5x | 0,350 | 0,011 | 0,336 – 0,366 | 0,030 | 0,351 (3) |
| down 6h | M5a | 0,153 | 0,054 | 0,072 – 0,201 | 0,129 | 0,107 (5) |
| down 6h | M5b | 0,052 | 0,021 | 0,034 – 0,092 | 0,057 | 0,055 (2) |
| down 6h | M5x | 0,198 | 0,011 | 0,186 – 0,213 | 0,027 | 0,187 (5) |
| up 24h | M5a | 0,644 | 0,016 | 0,617 – 0,658 | 0,041 | 0,647 (4) |
| up 24h | M5b | 0,162 | 0,031 | 0,139 – 0,223 | 0,085 | 0,155 (3) |
| up 24h | M5x | 0,649 | 0,005 | 0,645 – 0,658 | 0,013 | 0,658 (1) |
| up 6h | M5a | 0,250 | 0,030 | 0,214 – 0,300 | 0,086 | 0,236 (5) |
| up 6h | M5b | 0,074 | 0,014 | 0,060 – 0,096 | 0,036 | 0,096 (1) |
| up 6h | M5x | 0,329 | 0,012 | 0,314 – 0,348 | 0,033 | 0,348 (1) |
Phạm vi 5coin (KHÔNG_ĐỦ_LỰC): down: M5a 0,018 (24h) và 0,041 (6h); M5b 0,019 và 0,007; M5x 0,040 và 0,036. Up: cả ba mô hình 0,000–0,002 ở cả hai ô. Chi tiết trong `prauc_by_seed.csv` (`out_score`, `out_score_up`).
**Artifact ở ô up (kiểm trực tiếp trên OOF):** LUSD chỉ có 219 hàng nhưng 183 hàng dương (84%) trong tổng 254 ở up 24h; ở up 6h 42/60 hàng dương là LUSD (125 hàng). PR-AUC `all` ≈ 0,65 ở up 24h chủ yếu phản ánh LUSD. Ở 5coin: 71 hàng dương up 24h (DAI 24, USDT 24, USDe 23) và 18 up 6h (DAI 6, USDT 6, USDe 6), tỷ lệ dương 0,10% và 0,026% trên ≈ 70.000 hàng.
Đặc điểm cần nhớ: seed của run1 chọn M5x tốt nhất (hạng 1/6) ở up 24h và up 6h, nên hiệu M5a − M5x của run1 một seed (−0,011 và −0,112) lớn hơn hiệu trung bình 6 seed (−0,005 và −0,080) ở up 6h; số 6 seed là ước lượng tốt hơn.

## 3. So sánh ghép đôi cùng seed với M5x (n_boot 1000)
| Ô | Phạm vi | So sánh | Δ trung bình [min; max] | Verdict theo seed (CONTRIBUTES / NEGATIVE) | Đủ lực | Phân loại (quy tắc đặt trước) |
|---|---|---|---|---|---|---|
| down 24h | all | M5a vs M5x | −0,085 [−0,159; −0,032] | 0 / 1 | có | ỔN ĐỊNH_KHÔNG_ÍCH |
| down 24h | all | M5b vs M5x | −0,215 [−0,249; −0,145] | 0 / 6 | có | ỔN ĐỊNH_CÓ_HẠI |
| down 6h | all | M5a vs M5x | −0,045 [−0,133; +0,015] | 0 / 0 | có | ỔN ĐỊNH_KHÔNG_ÍCH |
| down 6h | all | M5b vs M5x | −0,146 [−0,172; −0,113] | 0 / 3 | có | NHẠY_SEED (mọi điểm ước lượng âm) |
| up 24h | all | M5a vs M5x | −0,005 [−0,030; +0,013] | 0 / 0 | có | ỔN ĐỊNH_KHÔNG_ÍCH (≈ bằng nhau) |
| up 24h | all | M5b vs M5x | −0,487 [−0,506; −0,425] | 0 / 6 | có | ỔN ĐỊNH_CÓ_HẠI |
| up 6h | all | M5a vs M5x | −0,080 [−0,112; −0,025] | 0 / 1 | có | ỔN ĐỊNH_KHÔNG_ÍCH (cỡ khoảng ồn 0,086) |
| up 6h | all | M5b vs M5x | −0,255 [−0,267; −0,236] | 0 / 6 | có | ỔN ĐỊNH_CÓ_HẠI |
| mọi ô down và up | 5coin, 4conn | 24 so sánh | M5a −0,022…+0,009; M5b −0,031…−0,000 | 0 / 0 | không | KHÔNG_ĐỦ_LỰC |
Tham khảo (ô down, không thuộc quy tắc chính), `all`: M5a vs M2: −0,159 (24h), −0,234 (6h); M5b vs M2: −0,289, −0,334; không seed nào CONTRIBUTES. Ở 5coin M5a/M5b vs M0_dir (down): −0,15…−0,19, không đủ lực.
Ở up 24h, M5a ≈ M5x (−0,005, khoảng 0,043 rộng hơn mức chênh): đồ thị không hơn và cũng không kém; ở up 6h, M5a thấp hơn M5x 0,080, cỡ khoảng ồn: không tách được với ồn.

## 4. Terra → USDT (ô down 24h, FPR 1%, fold loeo_c24; mô tả, 1 sự kiện)
| Mô hình | Hàng dương bắt được (24 hàng) qua seed | Lead đầu tiên (giờ) |
|---|---|---|
| M5a | 0 ở mọi seed | không có |
| M5b | 10–17 | 15–18 |
| M5x (không láng giềng) | 15–17 | 17 |
| M2 (run1) | 16 | 17 |
| M0_dir (run1) | 14 | 14 |
Đọc: mô hình đồ thị duy nhất bắt được USDT là M5b (GAT), nhưng M5x (không dùng láng giềng) và M0_dir (chỉ giá của USDT) bắt được tương đương, nên không chứng minh tín hiệu truyền qua đồ thị. UST bị cô lập trong đồ thị run1 (0 cạnh).

## 5. Được nói / không được nói
**Được nói:** "Trên 6 seed và cả hai chiều (down, up), GraphSAGE không hơn baseline không dùng láng giềng ở 4 ô đủ lực (`all`; 0/24 so sánh CONTRIBUTES); GAT kém hơn rõ ở 3/4 ô. Kết quả một-seed của run1 nằm trong dao động giữa seed, nên mọi so sánh GNN một seed phải kèm khoảng ồn." "Ở 5coin không đủ lực (24/24 so sánh) để kết luận." "M5a không bắt được USDT ở Terra ở cả 6 seed."
**Không được nói:** "đồ thị không bao giờ giúp" (chỉ: không có bằng chứng ở cấu hình đã đăng ký, đồ thị tĩnh, 8 cụm down); dùng số `all` làm bằng chứng chính (artifact LUSD/FRAX, đặc biệt ô up do LUSD chiếm 72% hàng dương up 24h); "M5b hiểu lan truyền" từ việc bắt USDT ở Terra; dùng số seed tốt nhất. Dynamic GNN (T-GNN) không được kiểm.

## 6. Hạn chế
- Seed chỉ đổi khởi tạo và thứ tự dữ liệu huấn luyện, không đổi fold hay dữ liệu: khoảng ồn là ồn huấn luyện, không phải ồn do mẫu (vẫn 8 cụm ở `all`, 4 cụm ở 5coin down; ô up 5coin chỉ 3 coin có hàng dương).
- 6 seed đủ ước lượng khoảng ồn thô, chưa đủ ước lượng phân phối.
- Phân loại "ỔN ĐỊNH_KHÔNG_ÍCH" dùng điều kiện |Δ trung bình| < khoảng ồn: nghĩa là không tách được với ồn chứ không phải "bằng nhau" (trừ up 24h, nơi chênh lệch thật sự ≈ 0).
- Một verdict của pipeline (M5a vs M5x down 24h, seed 1: d_lo −0,366, d_hi −0,001) bị gán INSUFFICIENT_POWER do quy tắc MDE của pipeline; giữ nguyên nhãn pipeline, không sửa.
- Ô up: phạm vi 5coin không đo được (tỷ lệ dương quá thấp); kết luận ô up chỉ dựa vào `all`, vốn bị LUSD chi phối.
