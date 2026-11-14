# Báo cáo R2: độ nhạy theo độ dài sự kiện (n = 2 giờ) — 2026-11-11

Nhãn: **post-hoc**; quy tắc viết trước khi chạy: `ke_hoach_do_dai_su_kien_2026-11-11`. Script: `research/threshold_sensitivity/run_threshold_sensitivity.py` (dùng lại nguyên, không sửa), kết quả `research/duration_sensitivity/out/`. Run1 vẫn là kết quả chính. Minh chạy trên PC của run1; Claude kiểm tra và chấm (tự rà soát, chưa độc lập).

## 0. Kết luận ngắn
1. **Kết luận chính không đổi khi đòi sự kiện kéo dài ≥ 2 giờ: BỀN.** Ở 5coin, 4/4 ô đủ lực (0,5%: down 6h, down 24h, up 6h, up 24h), M2 không hơn luật có hướng M0_dir ở ô nào (0 CONTRIBUTES).
2. **Ở 5coin M2 − M0_dir:** down 6h +0,003 [−0,337; 0,112]; down 24h −0,054 [−0,190; −0,007]; up 6h +0,052 [−0,019; 0,184]; up 24h −0,031 [−0,076; 0,056]. Chỉ down 24h có CI loại 0, về phía **M2 kém hơn** luật (giống n = 1: −0,052).
3. **Sức mạnh thấp:** mỗi ô chỉ 6 cụm dương, MDE = 0,163 (lớn hơn ước lượng 0,12–0,14 trong PLAN: tôi đã đoán thấp). "Không CONTRIBUTES" nghĩa là chưa chứng minh được M2 hơn luật, không phải chứng minh M2 bằng luật.
4. **Phạm vi và giới hạn:** chỉ n = 2 giờ ở ngưỡng 0,5%. n = 4 giờ **không làm** (XY v4.10 không có nhãn). Ô n = 2 giờ ở 1% và 3% không chạy vì ≤ 3 cụm (không đủ lực). Ô 1h không chạy.

## 1. Tôi đã kiểm gì trước khi tin kết quả
| Kiểm | Kết quả |
|---|---|
| Hash mã `train_v2/` trước/sau = run1 `faa404cf…d7f7d1`; `mode=real`; n_boot 1000; seed 20261103 | đạt (`META.json`) |
| Nhãn thật là n = 2 giờ chứ không phải n = 1 | `y` của ô `R_n2_0.5pct_down_6h` trùng cột XY `y_onset_R_n2_0.5pct_down_6h` trên mọi hàng, và khác cột `R_n1`; số onset và số dương khác n = 1 (ví dụ 5coin down 24h: 216 dương n2 vs 275 n1) |
| Số hàng và dương hợp lý so với n = 1 | n = 2 ít dương hơn ở mọi ô (5coin: 54/216/60/223 vs 67/275/81/300); cụm 6 vs 8 (down) và 6 vs 7 (up) |
| Số cụm khớp ước lượng trong PLAN | 6 cụm mỗi ô: khớp |
| MDE khớp | **không khớp ước lượng PLAN** (0,163 vs 0,12–0,14); MDE do pipeline tính, đúng theo số cụm (cùng bảng MDE của dự án: 8 cụm 0,142; 6 cụm 0,163) |
| Cùng phép chấm với n = 1 (cùng script, M0, M0_dir, M1, M2, M2p; `all` và 5coin) | đạt |
Không có cổng tái lập từng hàng như R1 vì đây là ô mới (không có OOF run1 để so). Độ tin cậy dựa vào việc dùng nguyên script và giao thức của độ nhạy ngưỡng đã chạy 10/11.

## 2. Bảng cạnh nhau, 5coin, ΔPR-AUC = M2 − M0_dir [CI95]
PR-AUC không so trực tiếp giữa n1 và n2 (tỷ lệ dương khác nhau); chỉ so Δ và kết luận.
| Ô (0,5%) | n = 1 (độ nhạy ngưỡng 10/11) | n = 2 (R2) | Cụm (n1 / n2) | Đủ lực |
|---|---|---|---|---|
| down 6h | −0,063 [−0,264; 0,043] NO_EVIDENCE | +0,003 [−0,337; 0,112] NO_EVIDENCE | 8 / 6 | có |
| down 24h | −0,052 [−0,149; 0,003] INSUFF. | −0,054 [−0,190; −0,007] INSUFF. | 8 / 6 | có |
| up 6h | −0,051 [−0,148; 0,003] NO_EVIDENCE | +0,052 [−0,019; 0,184] INSUFF. | 7 / 6 | có |
| up 24h | −0,091 [−0,161; 0,003] NO_EVIDENCE | −0,031 [−0,076; 0,056] INSUFF. | 7 / 6 | có |
Hai ô (up 6h, up 24h) có Δ tăng khoảng +0,06 đến +0,10 từ n1 sang n2, nhưng CI bao 0 rộng 0,16–0,35: không phải bằng chứng M2 tốt lên khi sự kiện kéo dài; chỉ là biến động của ước lượng với 6 cụm. M2p vs M0_dir cho kết quả tương tự (không ô 5coin nào CONTRIBUTES).

## 3. Phân loại theo quy tắc đặt trước
- **5coin, 4 ô đủ lực (≥30 hàng dương và ≥5 cụm): BỀN** (không ô nào CONTRIBUTES).
- Ghi chú về nhãn pipeline: 3/4 ô có verdict INSUFFICIENT_POWER theo quy tắc MDE của pipeline dù đạt ngưỡng "đủ lực" của dự án. Quy tắc dự án cho BỀN vì không có CONTRIBUTES; cần nói rõ đây là "không có bằng chứng", không phải "bằng chứng của không khác biệt".

## 4. Phạm vi `all` (tham khảo, có artifact LUSD/FRAX)
down 24h: M2 − M0_dir +0,134 [0,004; 0,224] CONTRIBUTES (n = 1: +0,229); M2p chỉ WEAK_EVIDENCE (+0,103). Còn lại không CONTRIBUTES (up 6h: M2p +0,069 CONTRIBUTES, M2 +0,057 INSUFFICIENT). Đây là cùng kiểu "dấu hiệu ở `all` biến mất ở 5coin" như các phân tích trước; hiệu ứng giảm từ n = 1 sang n = 2.

## 5. Được nói / không được nói
**Được nói:** "Kết luận M2 không hơn luật có hướng ở 5coin bền khi đổi ngưỡng 0,5% và khi đòi sự kiện kéo dài 2 giờ, 4/4 ô đủ lực, nhưng mỗi ô chỉ 6 cụm (MDE 0,163)." "Độ dài 4 giờ không kiểm: XY không có nhãn."
**Không được nói:** "đã kiểm độ dài sự kiện ở mọi mức"; "bền ở mọi ngưỡng và độ dài" (1% và 3% không đủ lực ở n = 2; 3% không kiểm được); "M2 bằng/ kém luật" như kết luận chắc (chỉ: chưa chứng minh hơn); dùng số `all` làm bằng chứng.

## 6. Hạn chế và lưu ý kỹ thuật
- 6 cụm mỗi ô; MDE 0,163.
- `SUMMARY.md` sinh bởi script dùng chung ghi tiêu đề "Độ nhạy ngưỡng nhãn" và câu "12 ô chạy song song" (cho lần chạy ngưỡng); với R2 chỉ có 4 ô n = 2 và cột "ngưỡng" chỉ ghi 0.5pct, không ghi n. Số liệu đúng; chỉ nhãn trong tệp tóm tắt chưa nêu n = 2. Khi trích dẫn, ghi rõ "n = 2 giờ".
- Ô up 6h/24h chạy lâu (≈ 4.800 giây/ô) hơn ô down (≈ 1.350 giây), do nhiều dương/onset hơn; tổng ≈ 3,5 giờ máy (ước lượng 2,7 giờ).
