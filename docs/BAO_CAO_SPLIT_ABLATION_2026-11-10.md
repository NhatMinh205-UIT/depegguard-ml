# Báo cáo Split ablation (phân tích post-hoc): kết quả phụ thuộc cách chia dữ liệu đến mức nào?

Ngày: 2026-11-10. Dự án: DepegGuard (cảnh báo sớm mất neo stablecoin, 7 coin, nhãn R_n1_1pct, XY v4.10). Trạng thái: **phân tích post-hoc, ngoài SPEC TRAIN r2**; không phải kết quả chính, không dùng để chọn lại mô hình, đặc trưng hay ngưỡng (SPEC §15).

Tài liệu này viết để một người đánh giá bên ngoài đọc độc lập. Mọi số lấy từ `research/split_ablation/out/` (SUMMARY.md, results_all.csv, META.json). Các điểm cần đánh giá phê phán nằm ở mục 7 và 8.

## 1. Câu hỏi nghiên cứu
Giữ nguyên dữ liệu, nhãn, đặc trưng và mô hình, chỉ đổi cách chia train/test. Chỉ số PR-AUC thay đổi bao nhiêu? Câu hỏi này xuất phát từ việc các bài báo cùng chủ đề (Lee, Chiu & Hsieh 2025, dùng chia ngẫu nhiên theo dòng) báo kết quả cao hơn nhiều so với đánh giá theo sự kiện của dự án.

## 2. Thiết kế
- Ô chính: R_n1_1pct_down với horizon 24h và 6h. Mô hình: M2 (LightGBM, 164 đặc trưng và 14 cờ thiếu, siêu tham số đóng băng) và M0_dir (luật `A_dev_signed` dưới peg, không học gì) làm điều khiển.
- Ba cách chia:
  1. **LOEO**: chia theo cụm sự kiện, test là ±7 ngày quanh cụm, purge và embargo 24h. Đúng pipeline run1.
  2. **Khối 14 ngày**: 5-fold theo khối thời gian xáo ngẫu nhiên, purge và embargo 24h quanh mỗi khối test, không có luật "cụm sự kiện nằm một phía".
  3. **Ngẫu nhiên theo dòng**: 5-fold phân tầng theo nhãn, không purge, không embargo (giống Lee et al.).
- Chấm điểm trên **cùng một tập hàng** U (hợp các hàng test của LOEO, đã khử trùng) để tỷ lệ dương như nhau giữa các cách chia.
- CI95: bootstrap theo cụm sự kiện, 1000 lần lặp. Một seed chia cho khối và ngẫu nhiên.
- Hai phạm vi coin: "all" (7 coin) và "5coin" (bỏ LUSD, FRAX, vì hai coin này có artifact thành phần: dữ liệu giá thưa, tỷ lệ dương 60–67% ở một số nhóm so với dưới 1% ở coin khác; xem báo cáo S8).

## 3. Cổng hợp lệ (đăng ký trước khi chạy)
- G1: LOEO tái tạo đúng OOF của run1 (M2 và M0_dir, cả hai ô). **Đạt.**
- G2: PR-AUC của luật M0_dir giống nhau giữa ba cách chia. **Hỏng ở ngưỡng 1e-6 đã đăng ký; đạt ở ngưỡng 1e-3 sau điều chỉnh A1** (xem mục 6).
- G3: hash mã `train_v2/` không đổi (faa404cf…, trùng run1). **Đạt.**

## 4. Kết quả chính (M2, PR-AUC, CI95 bootstrap theo cụm)

| Ô | Phạm vi | LOEO (run1) | Khối 14 ngày | Ngẫu nhiên theo dòng |
|---|---|---|---|---|
| down 24h | all | 0.423 [0.153; 0.765] | 0.466 [0.155; 0.750] | **0.992** [0.977; 0.999] |
| down 6h | all | 0.386 [0.276; 0.553] | 0.352 [0.174; 0.607] | **0.918** [0.863; 0.959] |
| down 24h | 5coin | 0.067 [0.004; 0.310] | 0.263 [0.006; 0.580] | 0.991 [0.981; 0.996] |
| down 6h | 5coin | 0.218 [0.056; 0.427] | 0.133 [0.025; 0.452] | 0.859 [0.814; 0.904] |

Phạm vi 5coin chỉ có 4 cụm dương (INSUFFICIENT_POWER), chỉ tham khảo.

**Điều khiển M0_dir** (luật không học): PR-AUC bằng nhau giữa các cách chia, 0.424 (24h, all) và 0.341 (6h, all). Dưới LOEO, M2 (0.423) gần bằng luật (0.424); dưới chia ngẫu nhiên, M2 (0.992) vượt xa luật.

**Cơ chế đo trực tiếp.** Tỷ lệ hàng dương của test mà train có hàng dương cùng (coin, onset), tức cùng sự kiện:

| Ô | LOEO | Khối 14 ngày | Ngẫu nhiên |
|---|---|---|---|
| down 24h | 0.000 | 0.000 | **0.996** |
| down 6h | 0.000 | 0.000 | **0.943** |

Lưu ý: 99,6% và 94,3% là **tỷ lệ rò rỉ cùng sự kiện**, không phải PR-AUC và không phải số của bài báo nào.

Phán quyết theo quy tắc đăng ký (cận dưới CI PR-AUC ngẫu nhiên lớn hơn cận trên CI PR-AUC LOEO): CLEAR ở cả hai ô chính, kết luận chung phạm vi all là SUPPORTED.

## 5. Diễn giải
- Cùng dữ liệu, nhãn, đặc trưng và mô hình, chỉ đổi cách chia: PR-AUC của M2 tăng từ khoảng 0.4 lên 0.92–0.99 khi chia ngẫu nhiên theo dòng.
- Gần như mọi hàng dương của test (94–99,6%) đã có chính sự kiện đó nằm trong train. Các dòng liền kề theo giờ gần như trùng nhau, nên mô hình "nhận ra" sự kiện đã thấy.
- Chia theo khối dùng cỡ train tương đương chia ngẫu nhiên (khoảng 80%) nhưng PR-AUC vẫn ở mức LOEO. Vì vậy cỡ tập train không giải thích được khác biệt; yếu tố tách hai mức là việc cùng sự kiện nằm ở cả train và test.
- "Mô hình học thắng luật" chỉ xuất hiện khi chia ngẫu nhiên.

## 6. Điều chỉnh sau khi thấy dữ liệu (A1), nêu công khai
Cổng G2 ban đầu đặt ngưỡng 1e-6 (chỉ thử trên dữ liệu giả có điểm liên tục). Trên dữ liệu thật G2 hỏng với độ lệch 2e-5 đến 4e-4. Chẩn đoán: hàng, điểm số và nhãn của M0_dir giống hệt giữa ba cách chia (max|Δscore| = 0); 65% điểm của luật trùng nhau; hàm `eval_scoring.pr_auc` phụ thuộc thứ tự hàng khi có điểm trùng (xáo thứ tự hàng 30 lần cho độ lệch 2,3e-4 đến 2,6e-4). Ngưỡng G2 được nới lên 1e-3, nhỏ hơn hiệu ứng đang đo hơn ba bậc. Bản tóm tắt với ngưỡng gốc được giữ (`out/SUMMARY_strict_gate_1e-6_original.md`, gắn "không hợp lệ"). Đây là điều chỉnh sau khi xem dữ liệu; kết luận không phụ thuộc vào nó.

## 7. Điều được và không được kết luận
**Được:** trên dữ liệu của dự án, chia ngẫu nhiên theo dòng làm PR-AUC tăng rất mạnh và đi cùng việc cùng sự kiện nằm ở cả train lẫn test; nên số của các nghiên cứu dùng chia ngẫu nhiên khó đối chiếu với đánh giá theo sự kiện.

**Không được:**
- Không kết luận Lee et al. hay Zhou & Yang bị rò rỉ. Nhãn của Lee et al. là ngưỡng vi mô (23–26% dương), dữ liệu hằng ngày, chỉ số F1; thí nghiệm này không tái tạo số của họ.
- Không kết luận mô hình dự báo tốt hay tốt hơn hai bài báo. Dưới đánh giá theo sự kiện (LOEO), M2 chỉ ngang luật cơ sở.
- Không dùng thí nghiệm này để chọn lại mô hình hay đặc trưng.

## 8. Hạn chế đã biết
- Chia theo khối và chia ngẫu nhiên mới chạy một seed.
- Phạm vi 5coin chỉ có 4 cụm dương (INSUFFICIENT_POWER); phạm vi all còn artifact LUSD/FRAX.
- F1 ở ngưỡng FPR 1% gần như không đổi giữa các cách chia (M2 ngẫu nhiên 0.477, LOEO 0.381, luật 0.48) dù PR-AUC nhảy từ 0.42 lên 0.99. Recall bằng 1.0 nên suy ra precision khoảng 0.31, tức FPR thực tế cao hơn mục tiêu 1%. Chưa điều tra nguyên nhân. Hệ quả: không so trực tiếp với bài dùng F1 qua chỉ số này.
- Lead time trung vị ở chia ngẫu nhiên chạm trần 24h (cửa sổ nhìn lại tối đa), không diễn giải.
- Người rà soát duy nhất là Claude (người viết mã và phân tích); chưa có kiểm tra độc lập.
- Random-vs-LOEO còn lẫn các khác biệt khác ngoài cách chia (ví dụ cỡ tập train); thí nghiệm khối 14 ngày loại trừ riêng yếu tố cỡ train, không loại trừ mọi yếu tố khác.

## 9. Tệp liên quan
`research/split_ablation/` gồm `run_split_ablation.py`, `make_summary.py`, `PLAN_SPLIT_ABLATION.md` (kế hoạch đăng ký trước và điều chỉnh A1) và thư mục `out/`. Mã nằm ngoài `train_v2/` và `scripts/` nên không đổi hash của run1.
