# Báo cáo: Bỏ-một-nhóm (LOGO) trên phạm vi 5coin — 2026-11-11

Nhãn: **post-hoc**, kiểm lại kết luận nhóm nguồn của S3; không dùng chọn lại mô hình (SPEC §15). Chạy **sau khi đã thấy** kết quả S3 trên `all` (PLAN §1). Quy tắc diễn giải viết trước khi thấy số: `claude/ke_hoach_logo_5coin_2026-11-11.md` (= `research/logo_5coin/PLAN_LOGO_5COIN.md`).
Người làm: Claude viết PLAN, mã và báo cáo; Minh chạy trên PC. **Tự rà soát, chưa có người độc lập.**
Số liệu: `research/logo_5coin/out/` (`SUMMARY.md`, `compare_all_cells.csv`, `classification.json`, `META.json`, từng ô trong `R_n1_*`). Hash mã `train_v2/` trước = sau = run1 (`faa404cf…d7f7d1`); n_boot 1000; seed 20261103; kết thúc 2026-11-10 20:04 UTC.

## 1. Câu hỏi và thiết kế
Kết luận "A, B đóng góp; C, D, E_macro, E_news không có bằng chứng" của S3 được tính trên `all` (có LUSD, FRAX) và S8 cho thấy `all` bị artifact thành phần. Câu hỏi: kết luận có giữ trên **5coin** (DAI, USDC, USDT, USDe, UST) không?
Thiết kế: M2 (LightGBM, cấu hình đóng băng), LOEO từ 2021, huấn luyện lại 7 tập cột (FULL, FULL trừ A/B/C/D/E_macro/E_news; riêng E_news trên hàng tin OK) trên **mọi coin như run1**, chỉ **chấm điểm** trên 5coin (bỏ LUSD, FRAX khỏi hàng test). 8 ô: ngưỡng 0,5% và 1% × down/up × 6h/24h. Bỏ ô 1h và 3% (quá ít hàng dương/cụm).

## 2. Kiểm tái lập (đã qua)
- FULL huấn luyện lại trùng OOF M2 đã lưu ở **8/8 ô**, chênh điểm tối đa 0.
- Ở phạm vi `all`, ΔPR-AUC và verdict của 4 ô 1% khớp `S3_logo_ladder/*/comparisons.csv` (from2021, cohort `all`) **24/24 cặp**, chênh 0, verdict giống hệt. (Con số +0,22 / +0,16 trong báo cáo S3 là cohort `common`, nên khác +0,237 / +0,169 của cohort `all`; cả hai nằm trong S3.)

## 3. Kết quả theo quy tắc đã đặt trước (PLAN §4)
Đủ lực = ≥30 hàng dương và ≥5 cụm dương. **Chỉ 4/8 ô đủ lực, cả 4 đều là ô 0,5%** (275/67/300/81 hàng dương; 8/8/7/7 cụm). Mọi ô 1% trên 5coin có 3–4 cụm dương → không diễn giải.

**Phân loại: cả 6 nhóm = KHÔNG_CÓ_BẰNG_CHỨNG** (0 ô CONTRIBUTES, 0 ô NEGATIVE trong ô đủ lực).

ΔPR-AUC (FULL − FULL trừ nhóm) [CI95] ở 4 ô đủ lực (MDE 0,142 ở 8 cụm; 0,151 ở 7 cụm):
| Nhóm | 0,5% down 6h | 0,5% down 24h | 0,5% up 6h | 0,5% up 24h |
|---|---|---|---|---|
| A | +0,126 [0,015; 0,262] | +0,015 [−0,006; 0,057] | +0,027 [0,008; 0,048] | +0,027 [0,006; 0,054] |
| B | +0,075 [−0,030; 0,212] | −0,042 [−0,138; 0,013] | +0,007 [−0,002; 0,024] | −0,003 [−0,053; 0,027] |
| C | +0,075 [−0,033; 0,196] | +0,021 [0,001; 0,060] | −0,004 [−0,055; 0,010] | +0,006 [−0,039; 0,030] |
| D | +0,051 [0,002; 0,100] | −0,010 [−0,047; 0,000] | +0,011 [0,002; 0,024] | −0,006 [−0,019; 0,007] |
| E_macro | +0,006 [−0,034; 0,060] | −0,046 [−0,179; 0,000] | −0,014 [−0,065; 0,016] | 0,000 [−0,019; 0,009] |
| E_news | +0,047 [0,001; 0,107] | −0,002 [−0,075; 0,054] | −0,021 [−0,064; 0,001] | −0,031 [−0,059; −0,004] |
Verdict pipeline ở 24 ô-nhóm này: INSUFFICIENT_POWER hoặc NO_EVIDENCE (mọi hiệu ứng nhỏ hơn MDE).

## 4. Đọc kết quả
1. **Trên 5coin không nhóm nào có bằng chứng đóng góp.** Kết luận "A và B mang thông tin" của S3 (ví dụ down 6h +0,22/+0,16) **chỉ giữ ở phạm vi `all`**, không giữ ở 5coin.
2. **Nhóm A là nhóm duy nhất có dấu nhất quán:** điểm ước lượng dương ở cả 4 ô đủ lực, CI loại 0 ở 3/4 ô; lớn nhất ở down 6h (+0,126). Nhưng mọi hiệu ứng nhỏ hơn MDE, nên theo quy tắc đây **không phải kết luận**. 6h và 24h cùng ngưỡng/hướng dùng gần cùng sự kiện, không phải xác nhận độc lập.
3. **Phạm vi `all` có 6 ô CONTRIBUTES, tất cả là A hoặc B** (A: 0,5% down 6h +0,186, 0,5% up 6h +0,193, 0,5% up 24h +0,098, 1% down 6h +0,237; B: 1% down 24h +0,152, 1% down 6h +0,169). Trên 5coin các ô tương ứng hoặc yếu đi (0,5% down 6h: +0,186 → +0,126), hoặc không còn đủ lực (ô 1%).
4. **Không phân biệt được "hiệu ứng biến mất" với "mất lực".** Bỏ LUSD/FRAX giảm số cụm dương (18→8 ở 0,5% down 6h) nên MDE tăng (0,094 → 0,142); cùng lúc điểm ước lượng của A giảm. Hai thay đổi xảy ra đồng thời. Phù hợp với giả thuyết artifact thành phần (S8) nhưng **không chứng minh** nó.
5. Ô 1% down 6h trên 5coin cho A "CONTRIBUTES" (+0,214 [0,054; 0,420]) nhưng chỉ 36 hàng dương, 4 cụm → **không đủ lực, không được dùng** (đúng quy tắc §4.1; ghi ra để không ai nhặt riêng ô này).
6. E_news ở 0,5% up 24h có ΔPR-AUC âm có CI loại 0 (−0,031 [−0,059; −0,004]): bỏ E_news không hại, có thể có lợi nhẹ. Dưới MDE, một ô trong 48 phép so sánh, không diễn giải.

## 5. Hệ quả cho bảng điểm giả thuyết
- **H1.1 (vi cấu trúc/giá):** hạ từ "A đóng góp" xuống "ủng hộ một phần ở `all`; ở 5coin dấu dương nhất quán nhưng dưới MDE; không phân biệt được với luật có hướng" (khớp S8 và độ nhạy ngưỡng).
- **H1.2 (on-chain/Curve):** không có bằng chứng ở 5coin; ở `all` chỉ ở ô 1% down.
- **H1.3, H1.4, H1.5 (D, C, tin):** không có bằng chứng đóng góp riêng ở 5coin, nhất quán với S3.

## 6. Được nói / không được nói
**Được nói:** "Trên 5 coin chính, ở 4 ô đủ lực (ngưỡng 0,5%), không nhóm nguồn nào có bằng chứng đóng góp theo kiểm định đã đăng ký; nhóm giá (A) có hướng dương nhất quán nhưng nhỏ hơn mức phát hiện tối thiểu." "Kết luận A/B đóng góp ở `all` không giữ ở 5coin."
**Không được nói:** "nhóm X vô dụng/dư thừa" (chỉ "không phát hiện được", với MDE 0,14–0,15 hiệu ứng nhỏ hơn không loại trừ được); "A đóng góp" như kết luận; dùng số `all` làm bằng chứng; "kết luận bền ở ngưỡng 3% hoặc theo độ dài" (không kiểm); dùng ô 1% 5coin.

## 7. Hạn chế
- Một seed. M2 là LightGBM có subsample 0,8; **dao động giữa seed của M2 chưa đo** (chỉ đo cho GraphSAGE, 0,08–0,13 PR-AUC). Hiệu ứng nhỏ như +0,02 nằm trong vùng chưa biết ồn.
- Mô hình huấn luyện trên mọi coin nên vẫn "thấy" LUSD/FRAX khi học; đây là đóng góp nhóm cho mô hình run1 khi chấm trên 5coin, không phải mô hình tối ưu riêng cho 5coin.
- LOGO đo đóng góp biên: nhóm tương quan che nhau. Bậc cộng dồn (ladder) chưa chạy lại trên 5coin.
- 48 phép so sánh; 6h và 24h không độc lập.
- Chạy sau khi thấy S3; tự rà soát, chưa độc lập.
