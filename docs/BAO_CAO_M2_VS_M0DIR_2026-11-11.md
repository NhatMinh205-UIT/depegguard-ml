# Báo cáo P3: M2 / M2p so với luật có hướng M0_dir, phạm vi `all` và 5coin — 2026-11-11

Nhãn: **post-hoc, hợp nhất kết quả đã có; không chạy gì mới.** Người làm: Claude (tự rà soát, chưa độc lập).

## 0. Vì sao không chạy lại
Khi chuẩn bị P3 tôi kiểm tra các tệp post-hoc và thấy việc này **đã làm**: `docs/post_hoc/8_delta_all_vs_five.csv` (báo cáo S8 §6, 2026-11-08) có M2 và M2p so với M0_dir ở **cả hai phạm vi** (`ALL`, `FIVE`), 6 ô 1%, bootstrap theo cụm, n_boot 1000 (một số ô 5coin còn 966/482 lần hợp lệ). Tệp cũ hơn `1_m2_vs_m0_dir.csv` (2026-11-07, n_boot 500, chỉ `all`) cho cùng điểm ước lượng. Kế hoạch chốt (11/11) ghi P3 là việc cần làm vì tôi dựa vào câu "kiểm định với M0_dir chưa được tính" của báo cáo S0–S7 (07/11), câu đó đã lỗi thời. Chạy lại chỉ tạo bản sao; việc thực sự còn thiếu là **bảng gộp và phân loại** dưới đây, và sửa các báo cáo cũ (P5).

## 1. Bảng gộp (ΔPR-AUC = mô hình − M0_dir, median [CI95]; MDE; verdict pipeline)
Đủ lực = ≥30 hàng dương và ≥5 cụm dương (quy tắc dự án).

**Phạm vi `all` (có artifact LUSD/FRAX; chỉ tham khảo)**
| Ô | Hàng dương / cụm | M2 − M0_dir | M2p − M0_dir | Đủ lực |
|---|---|---|---|---|
| down 6h | 70 / 8 | +0,046 [−0,276; 0,187] WEAK | +0,045 [−0,401; 0,171] WEAK | có |
| down 24h | 244 / 8 | +0,013 [−0,224; 0,171] WEAK | +0,044 [−0,202; 0,168] WEAK | có |
| up 6h | 60 / 18 | +0,023 [−0,221; 0,206] WEAK | +0,068 [−0,175; 0,241] WEAK | có |
| **up 24h** | 254 / 29 | **+0,126 [0,036; 0,205] CONTRIBUTES** | **+0,152 [0,053; 0,242] CONTRIBUTES** | có |
| down 1h | 14 / 8 | −0,152 [−0,292; −0,062] INSUFF. | −0,131 [−0,256; −0,033] INSUFF. | không |
| up 1h | 15 / 14 | −0,058 [−0,209; 0,082] INSUFF. | −0,038 [−0,193; 0,091] INSUFF. | không |

**Phạm vi 5coin (bỏ LUSD, FRAX; ngưỡng 1%)**
| Ô | Hàng dương / cụm | M2 − M0_dir | M2p − M0_dir | Đủ lực |
|---|---|---|---|---|
| down 6h | 36 / 4 | +0,018 [−0,125; 0,082] | −0,029 [−0,362; 0,034] | không |
| down 24h | 144 / 4 | −0,102 [−0,353; 0,024] | −0,047 [−0,262; 0,052] | không |
| up 6h | 18 / 3 | −0,014 [−0,084; 0,010] | −0,016 [−0,079; −0,003] | không |
| up 24h | 71 / 3 | −0,009 [−0,045; −0,001] | −0,009 [−0,044; −0,001] | không |
| down 1h, up 1h | 6 / 4, 3 / 3 | không diễn giải | | không |
Ở 5coin, ngưỡng 0,5% (7–8 cụm, **đủ lực**) đã làm ở báo cáo độ nhạy ngưỡng: M2 − M0_dir từ −0,05 đến −0,09, cận trên CI ≤ 0,043, phân loại BỀN (M2 không hơn luật).

## 2. Phân loại theo quy tắc dự án
- **`all`, ô đủ lực (4 ô):** M2 và M2p đều **DẤU_HIỆU_LẺ** (1/4 ô CONTRIBUTES, là up 24h; 3 ô còn lại WEAK_EVIDENCE).
- **5coin, ngưỡng 1%:** **KHÔNG_ĐỦ_LỰC** (mọi ô 3–4 cụm dương).
- **5coin, ngưỡng 0,5%:** không ô đủ lực nào cho thấy M2 hơn M0_dir (báo cáo độ nhạy ngưỡng).

## 3. Đọc kết quả
1. Bằng chứng duy nhất cho "mô hình học hơn luật có hướng" là **một ô `all`: up 24h**. Ô này bị chi phối bởi LUSD/FRAX: 183/254 hàng dương (72%) nằm ngoài 5coin (254 − 71); ở 5coin M2 = 0,002 so với M0_dir 0,010.
2. Cùng kiểu ở các ô khác: LUSD/FRAX chiếm 100/244 (down 24h), 34/70 (down 6h), 42/60 (up 6h) hàng dương.
3. Vì thế câu "up 24h là lift thực sự, không ảo" trong báo cáo post-hoc 07/11 **không còn đứng**; thay bằng: "ở `all`, M2 hơn M0_dir ở up 24h; ở 5coin không có bằng chứng và thiếu lực ở 1%".
4. Số cụm dương ở `all` up 24h khác nhau giữa các nguồn (25 trong LOGO/S3, 29 trong S8, 61 trong tệp 07/11). Chưa đối soát nguyên nhân (có thể khác cách đếm cụm theo hàng OOF so với theo fold). Verdict CONTRIBUTES giữ ở cả ba, nhưng MDE ghi trong báo cáo cần nêu rõ nguồn đang dùng.
5. Ô 1h: ước lượng điểm của mô hình thấp hơn luật (down 1h −0,15), nhưng 14 hàng dương → INSUFFICIENT_POWER, không diễn giải.

## 4. Được nói / không được nói
**Được nói:** "Trên 5 coin chính, mô hình cây không hơn luật có hướng ở ô nào đủ lực (ngưỡng 0,5%); ở ngưỡng 1% không đủ lực để kết luận." "Ở phạm vi `all`, M2 hơn M0_dir ở up 24h, nhưng ~72% hàng dương thuộc LUSD/FRAX."
**Không được nói:** "mô hình hơn luật có hướng" như kết luận chung; "lift thực sự" ở up 24h; dùng số `all` làm bằng chứng chính; "luật tốt hơn mô hình" (ở 5coin chỉ là không chứng minh được).

## 5. Việc đi kèm
- P5 mở rộng: đặt banner đính chính ở `bao_cao_post_hoc_train_v2_2026-11-07` (phần 1, 5, 8 nói quá) và ở `bao_cao_ket_qua_train_v2_s0_s7` (mục 0 "tín hiệu mạnh nhất = up 24h"; mục 8 "chưa kiểm định M2 vs M0_dir").
- Bảng điểm giả thuyết (P1) lấy H2.2 từ báo cáo này.
