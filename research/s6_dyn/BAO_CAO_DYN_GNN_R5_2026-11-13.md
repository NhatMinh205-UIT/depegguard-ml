# BÁO CÁO R5 — GNN tĩnh có trọng số cạnh theo thời gian (M5a_dyn, M5b_dyn) — giai đoạn 1 (ô down) và giai đoạn 2 (ô up)
Ngày: 2026-11-13. Nhãn: **S6_DYN — post-hoc, THĂM DÒ; run1 (seed 20261103, hash `faa404cf…`) vẫn là kết quả chính.**
Kế hoạch đăng ký trước: `plan_dyn_gnn_r5_2026-11-13` (viết trước khi có mã và trước mọi lần huấn luyện). Mã: `research\s6_dyn\` (ngoài `train_v2/`).
Phạm vi: 4 ô (down 24h, down 6h, up 24h, up 6h) × 6 seed × 2 mô hình = 48 lần huấn luyện. Giai đoạn 1 chấm 13/11 12:29, giai đoạn 2 chấm 13/11 21:36. Ô 1h không chạy.

## 0. Kết luận một đoạn
Trọng số cạnh đổi theo giờ (pool 3pool, tỷ trọng USDC trong collateral DAI) **không tạo khác biệt phân biệt được với biến thiên seed**. Ở tám ô đủ lực (`all`: down/up × 24h/6h × GraphSAGE/GAT), chênh lệch PR-AUC giữa bản động và bản trọng số cố định cùng seed (trung bình 6 seed) nằm trong −0,022 … +0,020, trong khi khoảng ồn seed R là 0,041 … 0,129; 0/8 ô có CONTRIBUTES ở bất kỳ seed nào, 0/8 có NEGATIVE. Ở 5coin và 4conn không đủ lực: 16/16 so sánh là KHÔNG_ĐỦ_LỰC. Bản động cũng không hơn baseline không láng giềng M5x ở `all` ngoài khoảng ồn (xem §6; ô gần nhất là up 24h M5a_dyn, Δ +0,005, khoảng −0,011 … +0,026). Một điểm cần nói thẳng: ở up 6h cả hai mô hình có Δ ≈ +0,020 (M5b_dyn dương ở 6/6 seed, M5a_dyn ở 5/6), nhưng khoảng tin cậy theo cụm vẫn chứa 0 và Δ < R; seed dùng chung dữ liệu nên 6/6 dấu dương không phải 6 bằng chứng độc lập. Đây là kết quả âm ở bản tối thiểu; T-GNN/TGN đầy đủ không được làm.
Cả ba dự đoán đặt trước đều đúng (§5).

## 1. Cổng tái lập (bắt buộc trước khi chấm) — ĐẠT, chạy 13/11 10:07
| Cổng | Kết quả |
|---|---|
| G1: w ≡ 1 tái lập OOF run1 từng hàng | 4/4 đạt, max\|Δscore\| = 0,0 (down 24h: 9446 hàng; down 6h: 9505 hàng; M5a và M5b) |
| G2: bản động chạy hai lần cùng seed giống hệt | 2/2 đạt, max\|Δ\| = 0,0 (down 6h, M5a_dyn và M5b_dyn) |
| G3: hash `train_v2/` | `faa404cf…` không đổi |
| G4: nhân quả | kiểm cấu trúc trong mã (mọi hàng dùng tính w đúng giờ t); KHÔNG phải kiểm độc lập tính as-of của XY |
Kiểm thêm (13/11): bản động khác bản tĩnh ở mọi điểm (down 6h seed 0, M5a_dyn: Spearman 0,938, max\|Δ\| 0,66; M5b_dyn: 0,908, 0,68) → mã không "vô tác dụng".
Chạy giai đoạn 1: 24 lần, 148–174 giây mỗi lần (M5a ≈ 150 s, M5b ≈ 171 s), tổng ≈ 1,1 giờ. Giai đoạn 2: 24 lần, 1084–1304 giây mỗi lần (M5a ≈ 1120 s, M5b ≈ 1280 s), tổng ≈ 8,0 giờ (cao hơn ước 5–6 giờ trong plan). Cổng chạy một lần ở ô down; ô up dùng cùng mã (plan §10.4).

## 2. Thiết kế đã dùng (nhắc lại, không đổi sau khi thấy số)
Topology = đồ thị run1 (UST cô lập). Chỉ đổi trọng số `shared_pool` giữa DAI/USDC/USDT theo |`B_curve_imbal_3pool`| và cạnh USDC→DAI theo `C_maker_usdc_share`: w = clip(x_t / trung vị train, 0,25; 4); x thiếu → w = 1. GraphSAGE: trung bình láng giềng có trọng số; GAT: log(w) cộng vào logit attention. Siêu tham số, 8 epoch, XY, feature, fold, seed như run1. Đối chứng M5a/M5b/M5x: OOF R1 cùng seed (không train lại); M2, M0_dir từ run1.

## 3. PR-AUC theo seed — ô đủ lực (`all`; số cụm dương: 8 ở hai ô down, 25 ở up 24h, 15 ở up 6h)
Trung bình ± sd qua 6 seed (khoảng ồn R = max − min trong ngoặc).
| Ô | M5a_dyn | M5a | M5b_dyn | M5b | M5x |
|---|---|---|---|---|---|
| down 24h, `all` | 0,247 ± 0,031 (R 0,088) | 0,265 ± 0,043 (0,106) | 0,113 ± 0,017 (0,046) | 0,135 ± 0,036 (0,097) | 0,350 ± 0,011 (0,030) |
| down 6h, `all` | 0,166 ± 0,049 (0,127) | 0,153 ± 0,054 (0,129) | 0,043 ± 0,011 (0,028) | 0,052 ± 0,021 (0,057) | 0,198 ± 0,011 (0,027) |
| up 24h, `all` (254 hàng dương) | 0,654 ± 0,012 (R 0,027) | 0,644 ± 0,016 (0,041) | 0,163 ± 0,043 (0,110) | 0,162 ± 0,031 (0,085) | 0,649 ± 0,005 (0,013) |
| up 6h, `all` (60 hàng dương) | 0,270 ± 0,029 (R 0,090) | 0,250 ± 0,030 (0,086) | 0,094 ± 0,019 (0,051) | 0,074 ± 0,014 (0,036) | 0,329 ± 0,012 (0,033) |
Ô không đủ lực (chỉ để báo số, không kết luận): 5coin up 24h (71 hàng dương) và 6h (18 hàng dương) — mọi mô hình ≈ 0,000–0,002, tức quanh mức nền, M5x cao nhất ở 0,002; 5coin down 24h — M5a_dyn 0,029, M5a 0,018, M5b_dyn 0,016, M5b 0,019, M5x 0,040 (144 hàng dương, 4 cụm); 5coin down 6h — 0,036 / 0,041 / 0,014 / 0,007 / 0,036 (36 hàng, 4 cụm). Bản 4conn tương tự, cũng 4 cụm.

## 4. So sánh chính — bản động vs bản trọng số cố định, cùng seed (`compare_oof`, bootstrap theo cụm, n_boot = 1000)
| Ô / phạm vi | So sánh | Δ trung bình | Δ min … max (6 seed) | CONTRIBUTES | NEGATIVE | R ồn | Phân loại |
|---|---|---|---|---|---|---|---|
| down 24h `all` | M5a_dyn − M5a | −0,018 | −0,116 … +0,069 | 0/6 | 0/6 | 0,106 | ỔN ĐỊNH_KHÔNG_ÍCH |
| down 24h `all` | M5b_dyn − M5b | −0,022 | −0,093 … +0,008 | 0/6 | 0/6 | 0,097 | ỔN ĐỊNH_KHÔNG_ÍCH |
| down 6h `all` | M5a_dyn − M5a | +0,013 | −0,020 … +0,031 | 0/6 | 0/6 | 0,129 | ỔN ĐỊNH_KHÔNG_ÍCH |
| down 6h `all` | M5b_dyn − M5b | −0,009 | −0,034 … +0,018 | 0/6 | 0/6 | 0,057 | ỔN ĐỊNH_KHÔNG_ÍCH |
| up 24h `all` | M5a_dyn − M5a | +0,010 | −0,009 … +0,051 | 0/6 | 0/6 | 0,041 | ỔN ĐỊNH_KHÔNG_ÍCH |
| up 24h `all` | M5b_dyn − M5b | +0,002 | −0,010 … +0,027 | 0/6 | 0/6 | 0,110 | ỔN ĐỊNH_KHÔNG_ÍCH |
| up 6h `all` | M5a_dyn − M5a | +0,020 | −0,006 … +0,060 | 0/6 | 0/6 | 0,090 | ỔN ĐỊNH_KHÔNG_ÍCH |
| up 6h `all` | M5b_dyn − M5b | +0,020 | +0,006 … +0,060 | 0/6 | 0/6 | 0,051 | ỔN ĐỊNH_KHÔNG_ÍCH |
| 5coin và 4conn, cả bốn ô (16 hàng) | — | −0,006 … +0,012 (down); ≈ 0,000 (up) | — | 0 | 0 | — | KHÔNG_ĐỦ_LỰC (16/16) |
**Cách đọc đúng nhãn "KHÔNG_ÍCH":** quy tắc R5 gán nhãn này khi 0 seed CONTRIBUTES và |Δ| < R. Nó có nghĩa "không phân biệt được với nhiễu seed", KHÔNG phải "chứng minh trọng số động vô ích". Với R = 0,06–0,13, một hiệu ứng thật cỡ vài phần trăm PR-AUC không thể bị loại.

## 5. Ba dự đoán đặt trước (plan §5) — kiểm lại
1. "5coin KHÔNG_ĐỦ_LỰC": ĐÚNG. 16/16 so sánh ở 5coin và 4conn (giai đoạn 1: 8/8, 4 cụm dương < 5; giai đoạn 2: 8/8, powered = False).
2. "Ở `all`, dyn − static nằm trong khoảng ồn": ĐÚNG, 8/8 theo quy tắc |Δ trung bình| < R (§4). Lưu ý nhỏ: ở up 6h cả hai mô hình có Δ ≈ +0,020 cùng dấu dương, nhưng vẫn dưới R và CI chứa 0.
3. "`C_maker_usdc_share` đổi chậm nên w_col gần hằng trước onset": ĐÚNG. Trước Terra w_col 1,294–1,323; trước SVB 1,300–1,356 (§7).

## 6. So sánh phụ (tham khảo, `all`; BẢNG NÀY CHỈ CÓ Ô DOWN) — bản động vs baseline
| Ô | So với M5x | So với M2 | So với M0_dir |
|---|---|---|---|
| down 24h, M5a_dyn | Δ −0,103 (1/6 NEGATIVE) | Δ −0,177 (4/6 NEGATIVE) | Δ −0,177 (3/6) |
| down 24h, M5b_dyn | Δ −0,237 (6/6) | Δ −0,311 (6/6) | Δ −0,311 (6/6) |
| down 6h, M5a_dyn | Δ −0,032 (0/6) | Δ −0,221 (6/6) | Δ −0,175 (3/6) |
| down 6h, M5b_dyn | Δ −0,155 (4/6) | Δ −0,343 (6/6) | Δ −0,298 (6/6) |
Không bản động nào CONTRIBUTES ở bất kỳ so sánh phụ nào (0/72 phép so sánh theo seed). M5a tĩnh ở R1 cũng không hơn M5x (0/24 CONTRIBUTES, bốn ô đủ lực; `bao_cao_s6_da_seed_2026-11-11`); thêm trọng số động không đổi bức tranh đó. Ghi chú: ở down 24h, Δ so với M2 và M0_dir bằng nhau đến 3 chữ số vì hai baseline gần như trùng nhau về PR-AUC (average precision tính bằng sklearn trên OOF run1: 0,4235 và 0,4232; hai điểm số không giống nhau từng hàng — không phải lỗi mã). Ở 5coin các so sánh phụ đều không đủ lực. **Ô up** (`all`, 25 cụm dương ở 24h, 15 ở 6h; Δ trung bình, khoảng min…max qua 6 seed, số seed NEGATIVE; CONTRIBUTES = 0 ở mọi hàng):
| Ô | So với M5x | So với M2 | So với M0_dir |
|---|---|---|---|
| up 24h, M5a_dyn | +0,005 (−0,011 … +0,026), 0/6 | +0,013 (+0,002 … +0,029), 0/6 | +0,153 (+0,142 … +0,169), 0/6 |
| up 24h, M5b_dyn | −0,485, 6/6 | −0,478, 6/6 | −0,338, 6/6 |
| up 6h, M5a_dyn | −0,060 (−0,118 … −0,007), 1/6 | −0,083 (−0,123 … −0,033), 1/6 | −0,048 (−0,088 … +0,001), 0/6 |
| up 6h, M5b_dyn | −0,235, 6/6 | −0,258, 6/6 | −0,223, 6/6 |
Đọc: ở up 24h M5a_dyn ngang M5x (Δ +0,005, nhỏ hơn khoảng ồn của chính M5a_dyn là 0,027) và ngang M2 (Δ +0,013, dương ở 6/6 seed nhưng không seed nào CONTRIBUTES); bản tĩnh M5a ở R1 đã ngang M5x ở ô này (0,644 vs 0,649), nên điều đó không đến từ trọng số động. M5b_dyn kém xa mọi baseline, như M5b tĩnh. Ở up 6h cả hai bản động thấp hơn M5x. M5a_dyn hơn M0_dir ở up 24h (+0,153) là chênh lệch lớn, nhưng chưa so với M5a tĩnh trên cùng baseline nên không quy cho trọng số động.
Ghi chú về M5b_dyn − M5b ở up 6h: seed 2 và seed 5 có khoảng tin cậy dưới > 0 (+0,021 và +0,004) nhưng nhãn là INSUFFICIENT_POWER (không đạt MDE), không phải CONTRIBUTES; bốn seed còn lại NO_EVIDENCE.

## 7. Mô tả trọng số w quanh Terra và SVB (không dùng huấn luyện; trung vị toàn mẫu, hàng DAI)
| Cửa sổ | w_pool p50 (p05–p95) | w_col p50 (min–max) |
|---|---|---|
| Nền yên (ngoài ±7 ngày) | 0,999 (0,250–3,791) | 0,982 (0,250–3,216) |
| Terra −72h…−1h | 1,111 (0,404–1,654) | 1,305 (1,294–1,323) |
| Terra 0h…+72h | 3,612 (1,760–4,000) | 1,250 (1,188–1,294) |
| SVB −72h…−1h | 0,259 (0,250–0,766) | 1,306 (1,300–1,356) |
| SVB 0h…+72h | 1,951 (1,607–4,000) | 1,548 (1,356–2,238) |
Đọc: w_pool tăng sau onset (đồng thời, không dẫn trước); trước SVB nó nằm sát sàn 0,25. Ngay cả ở nền yên, 5% số giờ có w_pool ≥ 3,79 — một w_pool cao không đặc hiệu cho khủng hoảng. w_col gần hằng cho tới onset. Hai sự kiện, không kiểm định. Đây là mô tả, không phải kết luận nhân quả.

## 8. Mô tả phát hiện sự kiện (1 sự kiện mỗi loại; KHÔNG dùng làm bằng chứng; chỉ ô down — script không tính cho ô up)
Số hàng dương bắt được (trung bình qua 6 seed; khoảng min–max) và lead (= giờ từ cảnh báo đầu tiên tới onset, chỉ tính cảnh báo trước onset trong 24h; định nghĩa của `event_study.py`; ngưỡng cảnh báo theo cột `theta`):
| Sự kiện | M5a_dyn | M5a | M5b_dyn | M5b | M5x | M2 | M0_dir |
|---|---|---|---|---|---|---|---|
| Terra→USDT (24h, 24 hàng dương) | 0 / 24 | 0 / 24 | 13,3 (4–17) lead 6–18 | 15,3 (10–17) lead 15–18 | 16,2 (15–17) lead 17 | 16 lead 17 | 14 lead 14 |
| SVB, DAI (6h, 6 hàng) | 1,5 (0–4) lead 2–12 | 1,8 (0–4) lead 2–12 | 1,0 (0–4) lead 3–12 | 1,8 (0–4) lead 3–12 | 1,5 (1–2) lead 1–2 | 3 lead 3 | 3 lead 3 |
| SVB, USDC (6h, 6 hàng) | 2,5 (0–6) lead 3–10 | 2,7 (0–6) lead 3–10 | 0,8 (0–2) lead 1–10 | 1,3 (0–3) lead 1–10 | 2,2 (2–3) lead 3–4 | 4 lead 5 | 4 lead 4 |
Đọc: bản động không bắt sớm hơn bản tĩnh; ở Terra→USDT M5b_dyn dao động rộng hơn M5b (có seed chỉ bắt 4/24; lead nhỏ nhất 6 giờ so với 15 giờ), nhưng đây là một sự kiện nên không kết luận. M5a (cả tĩnh lẫn động) bắt 0/24 ở Terra→USDT — hành vi đã có từ R1, không do trọng số động. Lưu ý thiết kế: UST bị cô lập trong đồ thị run1 (0 cạnh), nên trọng số động KHÔNG thể mang tín hiệu UST→USDT; Terra→USDT ở đây không kiểm giả thuyết lan truyền UST.

## 9. Khai báo (giữ nguyên từ plan §7)
- Tôi đã xem hành vi hai chuỗi x quanh SVB/Terra ở P4b/P4c trước khi viết hàm trọng số; hàm trọng số là một lựa chọn tùy ý trong nhiều lựa chọn. Kết quả chỉ nói về hàm này.
- Phép thử nằm trên 6 seed, 8 ô đủ lực (`all`, hai chiều × hai horizon × hai mô hình), 8 cụm dương ở ô down và 25/15 ở ô up; 5coin không đủ lực.
- Không dùng tương quan trượt của độ lệch giá (lẫn đồng biến giá chung với lan truyền DeFi; SPEC §12.1 chỉ cấm làm cạnh duy nhất) và không dùng trọng số UST-3CRV theo giờ (pool B chưa vào XY, `availability_verified = false`, chỉ phủ 2021-12 → 2022-05, quy tắc pool thiết kế sau khi xem dữ liệu quanh Terra).
- G4 là kiểm cấu trúc, không phải kiểm độc lập tính as-of của XY.
- Giai đoạn 1 chạy trên PC của run1 (RTX 5050); VM của Claude không tái lập run1 (không có torch).

## 10. Được nói / không được nói
**Được nói:** "Ở bản tối thiểu (trọng số cạnh pool 3pool và tỷ trọng USDC trong collateral DAI), GNN tĩnh có trọng số cạnh theo thời gian không tạo khác biệt phân biệt được với biến thiên seed ở tám ô đủ lực (cả chiều down lẫn up) và không hơn baseline không láng giềng M5x; ở 5coin không đủ lực. T-GNN/TGN đầy đủ không làm."
**Không được nói:** "dynamic GNN không có ích" nói chung; "đã kiểm T-GNN/TGN"; "đã kiểm cạnh UST theo giờ"; dùng lead/phát hiện của một sự kiện làm bằng chứng; gọi nhãn KHÔNG_ÍCH là "chứng minh vô ích"; nói bản động "kém hơn" bản tĩnh (Δ trong khoảng ồn).

## 11. Tác động lên bảng điểm
H3.4: từ "KHÔNG KIỂM ĐƯỢC (dynamic GNN)" thành "**đã kiểm bản tối thiểu (GNN tĩnh có trọng số cạnh theo thời gian), CHƯA ỦNG HỘ**: không phân biệt được với nhiễu seed ở 8 ô đủ lực (down và up); 5coin KHÔNG ĐỦ LỰC; T-GNN/TGN đầy đủ không làm". Các hàng khác không đổi.

## 12. Việc còn lại
- Quy tắc dừng 18/11 không còn cần: cả hai giai đoạn đã xong và gate đạt.
Nguồn số: `research\s6_dyn\out_score\*.csv` (ô down), `out_score_up\*.csv` (ô up), `out\gate\gate_report.csv`; log chấm 13/11 12:29 và 21:36 do Minh gửi.
