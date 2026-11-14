# Báo cáo R3: SHAP và hoán vị của M2 ở ô down 6h — 2026-11-11

Nhãn: **post-hoc, giải thích mô hình; không dùng để chọn lại mô hình** (SPEC §15). Quy tắc đọc viết trước khi chạy: `plan_attention_m5b_2026-11-11` (mục PLAN R3). Script: `research/explain_s8/run_explain_down6h.py` (dùng nguyên `run_explain.run_cell` của S8, chỉ đổi ô, bỏ M1); kết quả `research/explain_s8/out_down6h/R_n1_1pct_down_6h/`. PC của run1, thời gian chạy ≈ 2 phút (fit 18 giây, hoán vị 98 giây; ô 24h mất 10.320 giây vì có M1). Claude tự rà soát (chưa độc lập).

## 0. Kết luận ngắn
1. **Tái lập đạt:** M2 huấn luyện lại khớp run1 ở cả 9.505 hàng test, max|Δ score| = 0,0, PR-AUC 0,3864 = 0,3864.
2. **Nhóm A (giá/vi cấu trúc) là nhóm mà hoán vị làm giảm PR-AUC nhiều nhất** (0,237 ± 0,029 gộp; dương ở cả hai fold), kế đó B (0,097 ± 0,039; dương ở cả hai fold). C, D, E_news ≈ 0; E_macro nằm trong nhiễu (0,027 ± 0,031).
3. **Trong A, tín hiệu là độ lệch giá của chính coin**, không phải spread, độ mất cân bằng hay chênh CEX–DEX: `A_dev_signed` (giảm 0,077), `A_dev_roll_signed_zscore_6h` (0,066), `A_dev_abs` (0,048); còn `A_spread` (0,0001), `A_cexdex_gap` (−0,001), `A_imb_vol_base_6h` (0,004), `A_imb_sflow_base_24h` (−0,011) ≈ 0 hoặc âm. Cùng hướng với kết luận ô 24h và với M2 ≈ M0_dir.
4. **Hai dấu hiệu "không phải tín hiệu" của ô 24h lặp lại ở 6h:** (a) `C_aave_supply_chg_24h` đứng đầu SHAP nhưng hoán vị gần 0 và đặc trưng này thiếu dữ liệu = nhận diện coin (mục 3); (b) E_macro có SHAP 25% mà hoán vị trong nhiễu = dấu thời kỳ.
5. **Giới hạn nặng:** chỉ 2 trong 8 fold có đủ hàng dương để đo hoán vị (Terra loeo_c24: 24 dương; SVB loeo_c26: 23 dương), mỗi fold 1 cụm. Ô 24h có 5 fold. Mọi nhận định về hoán vị dựa trên 2 sự kiện.
6. Tác động bảng điểm: **không đổi kết luận của H1.1, H1.2, H1.4**; thêm một bằng chứng mô tả cho mỗi hàng (đã cập nhật).

## 1. Thiết lập và kiểm tra
- Ô `R_n1_1pct_down_6h`: 199.441 hàng, 209 dương, 178 cột, 8 fold LOEO. TreeSHAP LightGBM (log-odds, trước Platt); hoán vị theo khối 24h, 10 lần lặp; chỉ M2 (bỏ M1).
- Fold: chỉ `loeo_c24` (24 dương, 1 cụm, fold đại diện) và `loeo_c26` (23 dương, 1 cụm) đạt trạng thái OK; 6 fold còn lại INSUFFICIENT_POS (1–6 dương mỗi fold). Vì vậy `n_folds_with_metric = 2`.
- PR-AUC gốc trong bảng hoán vị là 0,4401 (gộp 2 fold dùng được); khác với 0,3864 của run1 (gộp 8 fold). Không so với nhau.
- Hai cảnh báo của numpy không ảnh hưởng số liệu: chia cho độ lệch chuẩn 0 khi tính tương quan hạng cho đặc trưng hằng số (chỉ làm trống cột chiều tác động), và "Mean of empty slice" khi một đặc trưng không có giá trị hoán vị ở mọi fold.

## 2. Kết quả
**Tỷ trọng |SHAP| theo nhóm (M2, ô 6h; ô 24h để đối chiếu)**
| Nhóm | 6h mọi hàng | 6h hàng dương | 24h mọi hàng | 24h hàng dương |
|---|---|---|---|---|
| A | 25,4% | 42,8% | 20,0% | 28,0% |
| B | 37,6% | 31,7% | 29,6% | 33,4% |
| C | 9,1% | 10,6% | 15,6% | 20,7% |
| D | 1,3% | 0,8% | 2,9% | 1,2% |
| E_macro | 24,8% | 13,1% | 29,1% | 13,8% |
| E_news | 1,7% | 1,0% | 2,8% | 3,0% |
Ở hàng dương (hàng mô hình phải bắt), A chiếm tỷ trọng lớn nhất ở 6h (42,8%); `A_dev_signed` đứng đầu theo hàng dương ở cả hai ô (1,40 ở 6h; 1,08 ở 24h).

**Hoán vị theo nhóm (mức giảm PR-AUC, M2 ô 6h, hai fold: Terra, SVB)**
| Nhóm | giảm gộp (±sd) | fold Terra | fold SVB | Đọc theo quy tắc đặt trước |
|---|---|---|---|---|
| A | 0,237 ± 0,029 | 0,178 | 0,244 | quan trọng (dương cả hai fold) |
| B | 0,097 ± 0,039 | 0,114 | 0,027 | quan trọng, yếu hơn A (dương cả hai fold, lệch nhau nhiều) |
| C | −0,0003 ± 0,015 | 0,028 | 0,052 | không nhất quán: gộp ≈ 0, từng fold dương |
| D | −0,002 ± 0,001 | 0,002 | ≈ 0 | không có tác dụng |
| E_macro | 0,027 ± 0,031 | 0,047 | −0,003 | không nhất quán: dấu thời kỳ (SHAP 25%, hoán vị trong nhiễu) |
| E_news | −0,001 ± 0,002 | 0,0002 | −0,008 | không có tác dụng |
Giá trị theo fold của cột "fold SVB" suy ra từ trung bình và độ lệch giữa hai fold (khớp cột fold đại diện loeo_c24 trong `permutation.csv`); không có cột riêng trong tệp.
**Ô 24h (M2) để đối chiếu, 5 fold:** A 0,052 ± 0,033; B 0,012 ± 0,011; C 0,027 ± 0,012; D 0; E_macro −0,005 ± 0,021; E_news 0,006 ± 0,006. Không so độ lớn trực tiếp giữa hai ô (khác baseline 0,44 vs 0,53, khác số fold 2 vs 5); chỉ so thứ tự: A lớn nhất ở cả hai ô.

**Hoán vị từng đặc trưng (top theo SHAP, mức giảm gộp ± sd)**
`A_dev_signed` 0,077 ± 0,029; `A_dev_roll_signed_zscore_6h` 0,066 ± 0,024; `B_supply_net_change_1d` 0,060 ± 0,019; `A_dev_abs` 0,048 ± 0,029; `B_supply_chg_model_safe` 0,019 ± 0,044; `E_macro_btc_rv_1h` 0,013 ± 0,007; `C_aave_supply_chg_24h` 0,009 ± 0,008. Các đặc trưng còn lại trong danh sách (spread, CEX–DEX, imbalance, luồng swap/bán lớn) ≈ 0 hoặc âm (ví dụ `B_flow_large_sell_cnt_1h` −0,018, `A_imb_sflow_base_24h` −0,011: bỏ đặc trưng đó không làm hại, tức là nhiễu). Chỉ các đặc trưng trong top theo SHAP được hoán vị; không kiểm hết 178 cột.

## 3. Kiểm "thiếu dữ liệu = nhận diện coin" (tính trực tiếp từ XY, hàng đủ điều kiện nhãn)
`C_aave_supply_chg_24h` là đặc trưng số 1 theo |SHAP| ở cả hai ô. Tỷ lệ dương khi đặc trưng thiếu (NaN) so với khi có:
| Ô | NaN | Có giá trị |
|---|---|---|
| 6h | 0,449% (39.872 hàng) | 0,019% (159.569 hàng) |
| 24h | 2,22% (30.790 hàng) | 0,076% (157.221 hàng) |
FRAX, LUSD, UST thiếu 100% đặc trưng này và có 40 trong 209 hàng dương ở 6h; USDT thiếu 33%. Nghĩa là mô hình dùng "thiếu dữ liệu" để nhận ra coin có tỷ lệ dương cao, không phải dùng tín hiệu Aave. Hoán vị riêng đặc trưng này chỉ giảm 0,009 ± 0,008. Số 24h tính thô từ XY, cùng hướng với số đã báo ở S8 (2,14% vs 0,08%), không khớp từng chữ số vì cách lọc hàng khác.

## 4. Hàm ý cho các giả thuyết (không đổi kết luận)
- **H1.1 (vi cấu trúc):** thêm bằng chứng rằng nhóm A quan trọng chủ yếu qua độ lệch giá của chính coin; spread, CEX–DEX, mất cân bằng đơn lẻ ≈ 0. Vẫn **CHƯA ỦNG HỘ** (SHAP và hoán vị chỉ đo mô hình dùng gì, không đo đóng góp; kiểm đóng góp là LOGO 5coin).
- **H1.2 (on-chain/B):** nhóm B giảm 0,097 gộp ở 6h nhưng chỉ 0,012 ở 24h, và trong B chỉ `B_supply_net_change_1d` ổn; các đặc trưng luồng (swap, bán lớn) ≈ 0 hoặc âm. Phù hợp với việc B_flow bị chi phối bởi 1–2 sự kiện. Vẫn **CHƯA ỦNG HỘ**.
- **H1.4 (collateral/DeFi):** C có SHAP nhưng hoán vị gộp ≈ 0; đặc trưng trội là artifact nhận diện coin. Vẫn **CHƯA ỦNG HỘ**.

## 5. Được nói / không được nói
**Được nói:** "Ở ô down 6h, hoán vị làm giảm PR-AUC của M2 nhiều nhất khi bỏ nhóm A, kế đó B (2 sự kiện: Terra, SVB); trong A, tín hiệu nằm ở độ lệch giá của chính coin. SHAP của C_aave_supply_chg_24h phản ánh việc dữ liệu thiếu nhận ra coin; SHAP của E_macro là dấu thời kỳ."
**Không được nói:** "nhóm A đóng góp" (khẳng định đóng góp cần LOGO); "B là tín hiệu on-chain sớm" (B thay đổi giữa 6h và 24h, 2 sự kiện); so độ lớn giảm giữa 6h và 24h; "mô hình hiểu cơ chế depeg"; dùng SHAP làm bằng chứng nhân quả.

## 6. Giới hạn
2 fold có hoán vị (2 sự kiện), mỗi fold 1 cụm; 10 lần lặp, khối 24h; chỉ top đặc trưng theo SHAP được hoán vị; cột `coins_not_permutable_total = 50` có trong tệp nhưng chưa diễn giải; SHAP trên log-odds trước Platt; mọi số là của M2 (LightGBM), không áp dụng cho mô hình khác.
