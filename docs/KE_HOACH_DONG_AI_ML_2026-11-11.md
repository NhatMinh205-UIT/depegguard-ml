# KẾ HOẠCH ĐÓNG PHẦN AI/ML — cuối cùng, dựa trên những gì đã có
Ngày lập: 2026-11-11, 21:52 (giờ Minh). Hạn nộp ≈ 01/12/2026 (còn ≈ 20 ngày).
Người soạn: Claude (tự rà soát, chưa độc lập). Người dùng: Minh.
Tài liệu này thay `ke_hoach_chot_aiml_2026-11-11` phần "việc còn lại"; mọi quy ước (run1 đóng băng hash `faa404cf…`, LOEO cụm 72h, bootstrap theo cụm, MDE, không đổi quy tắc sau khi thấy số, phạm vi chính 5coin) không đổi.

## 0. Vị trí hiện tại — sau khi R1 và R2 xong
14 giả thuyết của thầy, trạng thái hôm nay theo `bang_diem_gia_thuyet_2026-11-11`:
- **ỦNG HỘ** (1): H2.5 (rò rỉ do chia dữ liệu).
- **ỦNG HỘ MỘT PHẦN** (1): H2.2 (M2 mạnh nhất trong các mô hình học; không hơn luật M0_dir ở 5coin).
- **CHƯA ỦNG HỘ, đã kiểm trên phạm vi chính 5coin** (7): H1.1, H1.2, H1.3, H1.4, H2.1, H2.3, H2.4, cộng phần tin tức của H1.5 và phần GNN tĩnh của H3.4.
- **KHÔNG KIỂM ĐƯỢC** (4 mảng): mạng xã hội (H1.5), TFT (H2.3), T-GNN/TGN đầy đủ (H3.4; bản tối thiểu "GNN tĩnh có trọng số cạnh theo thời gian" đã kiểm 13/11, xem V3b), liên-DEX/lending (H3.3). Mỗi mảng có lý do rõ: không có dữ liệu, không đăng ký mô hình, không có giá nhiều DEX theo giờ.
- **MÔ TẢ** (sau P4): H3.1 (có đồng onset nhưng không tách được hiệu ứng cạnh), H3.2, H3.3 (phần Curve 3pool).
Nghĩa là **14/14 giả thuyết đã có một kết luận hợp lệ** theo thang 5 mức. Không giả thuyết nào bị bỏ trống. R4 (attention) và R3 (SHAP down 6h) không mở thêm hàng trong bảng, chỉ bổ chứng cứ cho H3.4 và H1.1/H1.4.

Độ nhạy (dùng cho H2.2, nằm ngoài 14 giả thuyết): ngưỡng 0,5% BỀN (10/11); độ dài n = 2 giờ BỀN (11/11 R2); 3% không kiểm được; 4h không có nhãn.

## 1. Mục tiêu đóng
Tất cả 14 giả thuyết có: (a) 1 kết luận đúng thang; (b) 1 bảng/ô bằng chứng chính; (c) độ lực; (d) giới hạn. Mọi tuyên bố trong báo cáo cuối phải tra được về 1 ô cụ thể trong 1 báo cáo đã có. Không có số bịa ra ở bước viết.

## 2. Việc còn lại, theo thứ tự KHÔNG ĐƯỢC CẮT
Trục thời gian giả định: sau R4+R3 ≈ 12/11; T10 21–23/11; F 24/11; W 25–30/11; nộp ≈ 01/12. Ngày không ràng buộc; xong cái nào làm cái kế tiếp.

### V1 — R4: Attention M5b (Terra, SVB). **XONG 11/11 22:17** (v2 đạt cổng tái lập 0,0; báo cáo `bao_cao_attention_m5b_2026-11-11`; H3.4 không đổi).
- Lệnh: `python research\s6_attention\run_attention_m5b.py`. Khoảng 1–2 phút trên GPU PC.
- Claude kiểm cổng tái lập (Spearman ≥ 0,999999 với OOF run1), đọc bảng alpha sự kiện vs nền, viết `bao_cao_attention_m5b_2026-11-1X`.
- Cập nhật H3.4 trong bảng điểm: thêm 1 câu về attention (mô tả); không đổi kết luận "GNN tĩnh CHƯA ỦNG HỘ".

### V2 — R3: SHAP down 6h. **XONG 11/11 22:24** (tái lập M2 0,0; chạy ≈ 2 phút; báo cáo `bao_cao_explain_down6h_2026-11-11`; H1.1/H1.2/H1.4 không đổi).
- Lệnh: `python research\explain_s8\run_explain_down6h.py`. Chưa đo thời gian; không có M1 nên < 2,9 giờ.
- Claude kiểm cổng tái lập M2 của script, so với ô down 24h đã có: có lặp lại "dấu thời kỳ" (SHAP cao, permutation ≈ 0) và "thiếu dữ liệu = nhận diện coin" không. Viết `bao_cao_explain_down6h_2026-11-1X`.
- Cập nhật H1.1 và H1.4 trong bảng điểm: thêm 1 câu "ở ô 6h cũng thấy... / không thấy..."; không đổi kết luận.

### V3 — R1 ô up. **XONG 12/11 15:03** (6 seed, tái lập 6/6 đạt 0,0; chạy ≈ 8,3 giờ; báo cáo bổ sung vào `bao_cao_s6_da_seed_2026-11-11`: M5a − M5x không hơn ở cả bốn ô đủ lực, 0/24 CONTRIBUTES; H3.4 chắc hơn, phủ cả hai chiều). Chi tiết lúc lên kế hoạch: ĐÃ DUYỆT làm vì PC chạy 24/24.
- Lệnh: `python research\s6_multiseed\run_s6_multiseed.py --seeds 0,1,2,3,4,5 --cells R_n1_1pct_up_24h,R_n1_1pct_up_6h` (tên flag cần kiểm trong script; nếu khác, Claude đưa đúng lệnh khi bạn sẵn sàng). Ước ≈ 8–12 giờ máy (ô up chạy gấp 3–4 lần ô down).
- Claude kiểm cổng tái lập (seed 0 vs run1 OOF), chấm `compare_by_seed` và phân loại, viết bổ sung vào `bao_cao_s6_da_seed_2026-11-11` (không tạo báo cáo mới).
- Cập nhật H3.4 trong bảng điểm: mở rộng kết luận GNN tĩnh phủ cả chiều up. Chỉ đổi câu kết nếu kết quả ô up ngược với ô down (xác suất thấp).
- Thứ tự: làm **sau** R4. Trùng với R3 không được (R3 cần CPU nhiều, có thể chạy song song trên cùng PC nếu VRAM không đầy).

### V3-opt — P-opt (chỉ nếu còn ≥ 2 giờ máy): LOGO A_sub ở 2 ô down 5coin.
- Mục đích: cho H1.1 một câu kiểm thực nghiệm thay vì chỉ lập luận. Bỏ *subset* CEX–DEX + imbalance khỏi nhóm A; vẫn giữ `A_dev_signed`. So LOGO A vs LOGO A_sub trên down 6h và down 24h, 5coin.
- Nếu không làm được vì script LOGO hiện chỉ chấp nhận cả nhóm: ghi "đã lập luận, chưa kiểm thực nghiệm". Không cố hack script 2 ngày trước freeze.

### V3b — R5: GNN tĩnh có trọng số cạnh theo thời gian (M5a_dyn, M5b_dyn). **ĐÃ DUYỆT 13/11 09:19; mã xong; cổng G1–G4 ĐẠT 13/11 10:07; giai đoạn 1 (ô down) CHẤM XONG 13/11 12:29 — báo cáo `bao_cao_dyn_gnn_r5_2026-11-13`: ở 4 ô đủ lực không phân biệt được với nhiễu seed (0 CONTRIBUTES, 0 NEGATIVE), 5coin/4conn KHÔNG ĐỦ LỰC (8/8). Giai đoạn 2 (ô up) CHẤM XONG 13/11 21:36 (≈ 8,0 giờ máy): cùng kết luận, 4 ô `all` KHÔNG_ÍCH (Δ −0,022…+0,020 vs R 0,041…0,129), 5coin/4conn 16/16 KHÔNG ĐỦ LỰC; đúng 3 dự đoán đặt trước. XONG.**
- Kế hoạch đăng ký trước: `plan_dyn_gnn_r5_2026-11-13`. Topology = run1; chỉ đổi trọng số `shared_pool` 3pool (`B_curve_imbal_3pool`) và USDC→DAI (`C_maker_usdc_share`, dữ liệu ngày). Không dùng rolling correlation giá (lẫn đồng biến chung với lan truyền DeFi) và không dùng UST-3CRV theo giờ (chưa vào XY, `availability_verified=false`).
- Giai đoạn 1: down 24h/6h × 2 biến thể × 6 seed (≈ 1 giờ máy, ước từ log R1, chưa đo). Giai đoạn 2 (tùy chọn): up. Đối chứng M5a/M5b/M5x lấy từ R1 cùng seed. Cổng G1: w ≡ 1 phải tái lập OOF run1 (max|Δ| = 0).
- Quy tắc dừng: 18/11 chưa tái lập được thì bỏ, ghi "đã thử, không hoàn tất". Không làm trễ V4–V9.
- Kết quả giai đoạn 1: H3.4 từ "KHÔNG KIỂM ĐƯỢC (dynamic GNN)" thành "đã kiểm bản tối thiểu (GNN tĩnh có trọng số cạnh theo thời gian), CHƯA ỦNG HỘ: không phân biệt được với nhiễu seed ở 8 ô đủ lực (down và up); 5coin KHÔNG ĐỦ LỰC; T-GNN/TGN đầy đủ không làm". Không đổi kết luận khác. Giai đoạn 2 (up) cùng chiều → câu này phủ cả hai chiều: 8 ô đủ lực. Bảng so sánh phụ ô up đã đọc (13/11 21:45) và ghi vào báo cáo §6.

### V4 — P1 CHỐT bảng điểm 14 giả thuyết (nhiệm vụ Claude).
- Đã có nháp 2 với 14 hàng, phụ lục A (per_type) và B (detection rate + recall hàng).
- Việc còn: (i) ghép kết luận R4 (H3.4) và R3 (H1.1, H1.4) vào các hàng tương ứng, nguyên văn 1 câu; (ii) thêm cột "báo cáo nguồn" (tên tệp 11/11 cụ thể) để dễ tra chéo; (iii) rà lại từ "ủng hộ" trong bảng, không để câu nào mạnh hơn bằng chứng.
- Đầu ra: nháp 3 của `bang_diem_gia_thuyet_2026-11-11`, vào ngày R3/R4 đóng.

### V5 — Chuẩn bị gói cho T10 (Claude).
- Danh mục đưa cho phiên rà độc lập, gói lại trong 1 tệp `README_T10.md`:
  1. Bảng điểm 14 giả thuyết (nháp 3).
  2. Mỗi báo cáo 11/11 kèm tệp số: S6 đa seed, độ dài sự kiện, logo 5coin, M2 vs M0_dir, co chế lan truyền, SHAP, attention (nếu kịp).
  3. 3 câu hỏi cho rà soát: (a) có câu nào trong bảng điểm mạnh hơn số không; (b) có hàng nào "KHÔNG KIỂM ĐƯỢC" thực ra kiểm được bằng dữ liệu có sẵn không; (c) có ô bằng chứng nào chưa nêu giới hạn.
- Không gửi toàn bộ repo; chỉ gửi những gì cần để tra.

### V6 — T10: rà soát độc lập (Minh làm, Claude không tham gia).
- Mở phiên Claude mới, ngữ cảnh sạch, chỉ nạp `README_T10.md` và các tệp nó dẫn. Prompt vào: "Nhiệm vụ: tìm chỗ nói quá hoặc thiếu giới hạn trong bảng điểm sau. Không tin câu nào không có 1 ô số làm chứng; liệt kê các vi phạm, mức độ, cách sửa".
- Nhận lại danh sách sai sót, Minh chuyển cho Claude phiên này xử.

### V7 — Áp các sửa chữa sau T10 (Claude).
- Mỗi điểm T10 báo: hoặc sửa bảng điểm/báo cáo cho khớp bằng chứng, hoặc trả lời tại sao không sửa (kèm nguồn). Không "tranh cãi vòng" với T10.

### V8 — ĐÓNG BĂNG THÍ NGHIỆM (F) — 24/11 hoặc sớm hơn nếu xong.
- Sau F, không chạy thêm thí nghiệm nào. Mọi phát hiện mới chỉ ghi thành "giới hạn" / "hướng mở rộng" trong báo cáo.
- Đánh dấu bằng 1 commit nhỏ trong `depegguard-ml` (tag `freeze-ai-ml-2026-11-24`) cộng 1 dòng trong memory.

### V9 — W: viết báo cáo cuối và slide (Claude viết, Minh duyệt).
- Khung 8 chương như kế hoạch chốt. Nội dung lấy từ các báo cáo 11/11 đã có (14 tệp):
  Tổng hợp run1 (R-S07, R-PH), đính chính (dinh_chinh), S8/split/ngưỡng/logo, bảng lan truyền + event study, S6 đa seed, độ dài sự kiện, M2 vs M0_dir, lan truyền cơ chế, bảng điểm.
- Slide: 10–12 slide. 1 slide mỗi RQ, 1 cho ngữ cảnh dữ liệu, 1 cho H2.5 (kết quả nổi bật), 1 cho artifact LUSD/FRAX, 1 cho "dấu hiệu `all` biến mất ở 5coin", 1 cho hạn chế, 1 cho hướng mở rộng.
- Không cần có mô hình "đẹp" trên slide: trọng điểm là **phương pháp chặt và kết quả âm có giá trị**.

### V10 — Dọn dẹp (Minh làm, không khẩn).
- Thu hồi 2 khóa Alchemy đã lộ.
- Xóa: `D:\BlockChains\_claude_tmp_schema_v4_10.json`, `_claude_tmp_policy_v4_2.json`, `docs\BAO_CAO_POST_HOC_TRAIN_V2_2026-11-07.md` (giữ chỗ cũ), `research\threshold_sensitivity\out_synthetic*`, `research\s6_multiseed\_vm_smoke_test_NOT_FOR_USE`.
- Hỏi thầy 3 câu đã liệt kê trong kế hoạch chốt.
- Phối hợp khối Smart Contract: "hybrid M0_dir + M2" mới là giả thuyết thiết kế.

## 3. Đóng cứng các hướng — KHÔNG mở lại (cập nhật 22:00)
1. Phương án A (XY v4.11, thu thêm pool). Đã duyệt đóng.
2. TFT, T-GNN/TGN đầy đủ. Đã duyệt đóng. Lý do: ồn giữa seed của GNN tĩnh ≈ 0,1 PR-AUC, lớn hơn mọi hiệu ứng có thể đo với 8 cụm. **[13/11] Minh mở lại CHỈ bản nhẹ "GNN tĩnh có trọng số cạnh theo thời gian" (V3b/R5, `plan_dyn_gnn_r5_2026-11-13`), nháp chờ duyệt; không gọi là T-GNN.** Sổ lệnh L2: không làm (không có dữ liệu miễn phí cho Terra/SVB, cần XY v4.11 đã đóng).
3. Mạng xã hội. Không có pipeline thu, không có API. Khai báo là giới hạn.
4. **Ngưỡng 3%**. Lý do thống kê: tổng số cụm dương 5coin < 5 → không qua "đủ lực". Chạy vẫn ra KHÔNG_ĐỦ_LỰC, không có bằng chứng mới.

**R1 ô up** không còn nằm ở đây: đã chuyển lên V3 vì PC Minh chạy 24/24.

## 4. Luật chơi (không đổi)
- Mọi chạy mới đều ngoài `train_v2/` và có nhãn "post-hoc".
- Mỗi chạy mới qua cổng tái lập hoặc bị loại.
- Chỉ dùng từ "đóng góp / giúp" khi CONTRIBUTES ở ô đủ lực và vượt ồn.
- `all` chỉ là tham khảo; 5coin là phạm vi chính.
- Nêu đủ ô INSUFFICIENT_POWER; không chọn ô đẹp.

## 5. Được nói / không được nói (bản chốt, mở rộng)
**Được nói, kèm chỗ tra:**
1. Chia ngẫu nhiên khiến PR-AUC M2 nhảy ≈ 0,4 → 0,92–0,99, và 99,6% hàng dương test cùng sự kiện trong train (H2.5, `bao_cao_ket_qua_split_ablation_2026-11-09`).
2. Trên 5coin, không mô hình học nào hơn luật có hướng M0_dir ở ô đủ lực; bền ở 0,5% (ngưỡng 10/11) và n = 2 giờ (độ dài 11/11); 3% và 4h không kiểm được (H2.2, `bao_cao_do_nhay_nguong`, `bao_cao_do_dai_su_kien`).
3. Nhóm giá (A) và on-chain (B) mang thông tin trên `all` nhưng biến mất ở 5coin; phần lớn tín hiệu của A là độ lệch giá của chính coin (H1.1, H1.2, `bao_cao_logo_5coin`, `bao_cao_m2_vs_m0dir`).
4. Fusion, TCN/LSTM, GNN tĩnh đều không hơn M2 dưới cấu hình đã đăng ký (H2.3, H2.4, S4/S5/S6).
5. GNN tĩnh nhạy seed (ồn ≈ 0,1 PR-AUC, 6 seed), và không có bằng chứng đồ thị giúp, kể cả khi thêm cạnh UST (H3.4, `bao_cao_s6_da_seed_2026-11-11`, `bao_cao_s6_canh_ust`).
6. Thứ tự thời gian Terra→USDT, USDC→DAI phù hợp giả thuyết ở mức mô tả, 2 sự kiện; `C_maker_usdc_share` trước SVB không bất thường theo phân vị (H3.1, H3.2, `bao_cao_co_che_lan_truyen`).
7. Dữ liệu không đủ sức (8 cụm; cần ≈ 55) để khẳng định *không có* hiệu ứng — đây là một kết quả.
**Không được nói:**
- "Mô hình dự báo depeg tốt", "cảnh báo sớm hơn luật", "đồ thị không có ích nói chung", "UST truyền sang USDT/USDC truyền sang DAI" như nhân quả, "bền ở mọi ngưỡng", dùng số `all` làm bằng chứng cho giả thuyết nguồn, so trực tiếp với Lee et al., "mạng xã hội không có ích", "đã kiểm độ dài sự kiện" không ghi "chỉ n = 2 giờ".
- Gọi T10 là "độc lập" ở nghĩa học thuật; chỉ là "phiên Claude mới ngữ cảnh sạch".

## 6. Đóng — tiêu chí hoàn tất
Tuyên bố "AI/ML đã đóng" khi và chỉ khi:
- V1–V4 xong, bảng điểm nháp 3 có đủ 14 hàng, mỗi hàng có "báo cáo nguồn".
- V5–V7 xong, có ít nhất 1 phiên rà độc lập.
- V8 có commit tag `freeze-ai-ml-2026-11-24`.
- V9 có bản báo cáo cuối và slide đã Minh duyệt.
- Dọn dẹp V10 chưa đóng cũng được, nhưng phải có danh sách rõ ràng để Minh xử sau.

## 7. Rà soát hoàn tất ngày 13/11 (Claude tự rà, chưa độc lập) — việc phải sửa trong V4/V7
Kết luận: thí nghiệm V1–V3 xong đúng kế hoạch; 14/14 giả thuyết có kết luận hợp lệ; không cần chạy thêm để báo cáo (R5 là tùy chọn). Còn phần văn bản. Lỗi/thiếu sót tìm thấy:
1. H2.2 trong bảng điểm dẫn "M2 − M1 CI dương ở down 6h 5coin (+0,217)": số này từ S8 §6 (nhãn 1%, 4 cụm) và ở đó là INSUFFICIENT_POWER. Bỏ hoặc gắn nhãn "không đủ lực".
2. Số cụm ở 5coin không thống nhất (bảng điểm H1.1 "7–8", R2 "6", S8 "4"): thêm 1 câu — số cụm phụ thuộc ngưỡng nhãn (1% / 0,5%) và độ dài sự kiện.
3. Tiêu đề bảng điểm ghi "T10 rà độc lập": đổi thành "phiên Claude mới, ngữ cảnh sạch" (quy tắc §5).
4. Phụ lục A: H1.3 "tin 0,000–0,012" (nhỏ nhất thật 0,001); H1.4 "A, B bằng hoặc cao hơn C" (up 24h C 0,801 > A 0,796, gần bằng).
5. Dòng cũ trong kế hoạch này: V1 "Spearman ≥ 0,999999" (cổng thật max|Δ| ≤ 1e-9) và V2 "< 2,9 giờ".
6. Bất thường chưa giải thích (split ablation): F1 @FPR 1% gần như không đổi giữa các cách chia (0,477 vs 0,381) dù PR-AUC nhảy 0,42 → 0,99; recall = 1,0 kéo theo precision ≈ 0,31, tức FPR thực tế > 1%. Điều tra hoặc ghi giới hạn.
7. Chưa mở lại trong lượt rà này: reliability diagram 1h/6h/24h, Brier, ECE, false alerts/tháng (RQ2-E4), và số gốc trong CSV trên PC. T10 phải kiểm.
8. Từ ngữ: viết "GNN nhạy seed và không hơn baseline", KHÔNG viết "quá khớp" (R1 chưa chứng minh quá khớp).
9. Hai bài báo mốc (đã nhận PDF 13/11): Lee, Chiu & Hsieh, "Stablecoin Depegging Risk Prediction", SSRN 4700764 (preprint chưa bình duyệt; LR/RF/XGBoost; USDT, USDC, BUSD, DAI; 2022–2023; ngưỡng động theo khối lượng; sentiment tin tức; chính bài báo cáo sentiment không cho cảnh báo sớm có ý nghĩa). Zhou & Yang, "Predicting and Classifying Stablecoin De-Pegs Through Market and Attention-Based Signals", SSRN 6182238, 30/01/2026 (33 tệp CSV ngày, Type 1: 1–<20%, Type 2: ≥20%; chia ngẫu nhiên cấp tệp 11 train/22 test lặp 5 lần; Google Trends). Cả hai dữ liệu ngày, nhãn và cách chia khác ta: chỉ dùng làm bối cảnh, không làm bằng chứng cho kết quả của ta. Việc còn: đối chiếu từng dải F1 trong `bao_cao_event_study_prf1` với bảng số trong hai PDF (mới đọc trang đầu) trước khi cite.
10. [13/11 21:36] R5 xong cả hai giai đoạn (down và up): bản báo cáo `bao_cao_dyn_gnn_r5_2026-11-13`. Cần đưa vào bảng điểm nháp 3 (H3.4), báo cáo cuối (chương GNN + Giới hạn: trọng số UST-3CRV theo giờ và T-GNN/TGN không làm; UST cô lập nên trọng số động không mang được tín hiệu UST→USDT) và slide hạn chế.
11. [13/11 22:xx] Lớp 1 (Claude tự rà) XONG: `bang_diem_gia_thuyet_2026-11-11` nháp 3 (V4). Trạng thái các điểm: 1–5, 8 đã sửa trong bảng điểm hoặc ghi ở đây (điểm 5: V1 và V2 ở trên giữ như lịch sử; cổng thật max|Δ| ≤ 1e-9, V2 thời gian 2 phút); 6 (F1@FPR1%) giải thích một phần: FPR thực tế tại θ "1%" là 2–6% (Phụ lục C), nguyên nhân chưa điều tra, ghi là giới hạn; 7: Brier/ECE đã tính (5coin BSS ≈ 0; `all` +0,14…+0,50), reliability có trong CSV chưa dựng biểu đồ, false alerts/tháng không tính được dưới LOEO (ghi giới hạn); 9: hai PDF đã đọc toàn văn, dải F1 Zhou & Yang khớp, dải F1 và nhãn Lee et al. trong báo cáo cũ SAI và đã sửa (0,25–0,857; nhãn USDT 23%, BUSD 26%, USDC 2,2%, DAI 1,9%; SMOTE chỉ USDC và DAI; Zhou & Yang trích Lee et al. là Pacific-Basin Finance Journal 90, 102640 (2025), chưa kiểm). Phát hiện mới: recall tại "FPR 1%" không cùng FPR thực tế giữa luật và M2 (M0_dir ≈ 2,1%, M2 ≈ 5,1% ở down 24h `all`), nên H2.1 càng chưa ủng hộ. V5 `README_T10.md` đã gói. Việc kế tiếp: Minh chạy T10 (V6).
