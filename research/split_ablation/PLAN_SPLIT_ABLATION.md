# PLAN — Split ablation (post-hoc), đăng ký TRƯỚC khi chạy dữ liệu thật

Ngày soạn: 2026-11-09. Người yêu cầu: Minh. Trạng thái: **post-hoc, ngoài SPEC TRAIN r2**. Không dùng để chọn lại mô hình, đặc trưng, ngưỡng (SPEC §15). Mã nằm ngoài `train_v2/` và `scripts/` nên `code_tree_sha256` của run1 không đổi (script tự kiểm và ghi vào `out/META.json`).

## 1. Câu hỏi
Với cùng dữ liệu XY v4.10, nhãn `R_n1_1pct`, đặc trưng FULL và mô hình M2 (LightGBM, siêu tham số đóng băng), nếu chỉ đổi cách chia train/test từ LOEO sang chia ngẫu nhiên theo dòng thì PR-AUC thay đổi bao nhiêu? Mục tiêu là hiểu vì sao các nghiên cứu dùng chia ngẫu nhiên (vd. Lee, Chiu & Hsieh 2025) báo số cao, **không** phải để tuyên bố mô hình tốt hơn họ (nhãn, dữ liệu, tần suất khác nhau).

## 2. Thiết kế
- Ô chính: `R_n1_1pct_down` 24h và 6h. Ô phụ (tùy chọn `--cells all`): `R_n1_1pct_up` 6h và 24h.
- Mô hình: M2 (FULL) và M0_dir (luật, `A_dev_signed`) làm **điều khiển**.
- Ba cách chia: `loeo` (đúng run1), `block` (5-fold khối 14 ngày, purge+embargo 24h, không có luật cụm), `random` (5-fold phân tầng theo y, giống Lee et al.).
- Tập chấm điểm chung U = hợp các hàng test của LOEO (đã khử trùng). Mọi so sánh chính nằm trên U để tỷ lệ dương như nhau. Bảng "toàn bộ phạm vi" (tỷ lệ dương tự nhiên) chỉ để tham khảo, không so với LOEO.
- Hai phạm vi coin: `all` (có LUSD/FRAX, bị artifact thành phần ở báo cáo S8) và `5coin` (bỏ LUSD, FRAX; dự kiến INSUFFICIENT_POWER).
- Seed: `paths.SEED`, giống run1. CI: bootstrap theo cụm (`aggregate_oof`, n_boot mặc định 1000).

## 3. Cổng hợp lệ (nếu một cổng hỏng thì KHÔNG báo cáo số, sửa lỗi trước)
- G1. LOEO tái tạo OOF run1: `repro_check.json` = REPRODUCED cho M2 và M0_dir (chênh PR-AUC < 1e-3).
- G2. Điều khiển: PR-AUC của M0_dir trên U giống nhau giữa ba cách chia (độ lệch < 1e-6), vì điểm luật không phụ thuộc cách chia.
- G3. `code_tree_unchanged = true` trong `META.json`.

## 4. Quy tắc diễn giải (cố định trước)
Với M2, universe `matchedU`, mỗi ô chính và mỗi phạm vi coin:
- **CLEAR**: cận dưới CI95 của PR-AUC(random) > cận trên CI95 của PR-AUC(LOEO).
- **DIRECTION_ONLY**: PR-AUC(random) > PR-AUC(LOEO) nhưng CI chồng nhau.
- **NOT_SUPPORTED**: PR-AUC(random) ≤ PR-AUC(LOEO).

Kết luận chung (phạm vi `all`): **SUPPORTED** nếu CLEAR ở cả hai ô chính; **PARTIAL** nếu CLEAR ở một ô hoặc DIRECTION_ONLY ở cả hai; ngược lại **NOT_SUPPORTED**. Phạm vi `5coin` báo cáo riêng, không dùng để lật kết luận.

## 5. Điều được và không được nói theo từng kết quả
- SUPPORTED/PARTIAL: "Cùng dữ liệu và mô hình, chia ngẫu nhiên theo dòng cho PR-AUC cao hơn LOEO; chênh lệch đi cùng việc phần lớn hàng dương của test có sự kiện trùng trong train (same_event_leak_frac)." Không nói: "Lee et al. bị rò rỉ", "mô hình của em dự báo tốt", "tốt hơn hai bài báo".
- NOT_SUPPORTED: "Trên dữ liệu này cách chia không giải thích được khác biệt; khác biệt với Lee et al. nhiều khả năng do nhãn (ngưỡng vi mô, 23–26% dương) và dữ liệu hằng ngày." Giả thuyết rò rỉ bị bác bỏ ở đây và phải ghi như vậy.
- `block` không bắt buộc nằm giữa `loeo` và `random` (cỡ train khác nhau). Chỉ báo cáo, không rút kết luận liều-đáp ứng nếu không đơn điệu.
- Mọi kết luận về bất cứ điều gì có "so với bài báo" chỉ ở mức "cùng bậc độ lớn / không xếp hạng được".

## 6. Hạn chế đã biết
- Random-vs-LOEO còn lẫn khác biệt cỡ tập train (LOEO train gần toàn bộ dữ liệu ngoài cửa sổ test; random train 80%).
- Trên `5coin` chỉ có 3–4 cụm dương: CI rộng, thường INSUFFICIENT_POWER.
- Một seed chia cho `block` và `random`; không lặp nhiều seed (có thể thêm sau, ghi rõ).
- Nhãn khác Lee et al., nên số của họ không tái tạo được từ thí nghiệm này.

## 7. Điều chỉnh A1 (2026-11-09, SAU khi xem kết quả thật; công khai)
Cổng G2 ban đầu đặt ngưỡng 1e-6 (chỉ thử trên dữ liệu giả có điểm liên tục). Trên dữ liệu thật G2 hỏng với độ lệch 2e-5 đến 4e-4. Chẩn đoán: hàng, điểm số và nhãn của M0_dir giống hệt giữa ba cách chia (max|Δscore| = 0); 65% điểm của luật trùng nhau; `eval_scoring.pr_auc` phụ thuộc thứ tự hàng khi có điểm trùng (xáo thứ tự hàng 30 lần cho độ lệch 2,3e-4 đến 2,6e-4). Nên ngưỡng G2 được nới thành 1e-3 (nhỏ hơn hiệu ứng đang đo ít nhất ba bậc). Bản tóm tắt với ngưỡng gốc giữ ở `out/SUMMARY_strict_gate_1e-6_original.md` (gắn "không hợp lệ"). Đây là điều chỉnh sau khi thấy dữ liệu và phải được nêu khi báo cáo.
