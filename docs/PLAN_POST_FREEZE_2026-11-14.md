# PLAN HẬU KIỂM SAU ĐÓNG BĂNG (Two-Tier) — viết 2026-11-14

Nhãn dùng trong mọi báo cáo/hình/bảng sinh từ kế hoạch này: **"Hậu kiểm mở rộng sau đóng băng (Post-freeze Exploratory / Sensitivity Check)"**. run1 (seed 20261103, `code_tree_sha256` faa404cf…00d5f7d1, XY v4.10) giữ nguyên là kết quả chính. Không kết quả nào ở đây được dùng để chọn lại mô hình, đổi ngưỡng hay sửa bảng điểm 14 giả thuyết (SPEC §15).

## 0. Quy tắc (mọi script)
- Mã nằm trong `research/post_freeze/` (ngoài `train_v2/` và `scripts/`, hai thư mục nằm trong phạm vi băm). Chỉ đọc XY v4.10 và run1.
- Mỗi script gọi `assert_frozen()` đầu tiên: dừng nếu `code_tree_sha256` hoặc `config_sha256` khác run1.
- Không đổi siêu tham số run1 (8 epoch, hidden 32, 200 cây…). Không chạy lại hay ghi đè run1.
- Báo cáo **mọi** thứ đã chạy, kể cả kết quả xấu. Hỏng cổng => ghi "đã thử, không hoàn tất", không chỉnh mã/siêu tham số để qua cổng.
- Việc sửa lỗi cho phép: chỉ trong `research/post_freeze/`, và ghi lại.
- Khai báo thứ tự: hậu kiểm 1 và 2 (tái lập, không có giả thuyết) đã được thử và chạy **trước** khi tôi viết tệp này. Hậu kiểm 3 và 4 (có so sánh) chưa chạy khi viết tệp này.

## 1. Cảnh báo giả / tháng trên walk-forward (lấp ô RQ2-E4)
- Chạy lại đúng logic S7 (cùng fold walk-forward 90 ngày, mô hình, cột, seed, n_boot 1000) cho M0, M0_dir, M2 ở 6 ô; giữ OOF.
- Số lấy từ hàm của mã run1 (`fa_rows_per_month_coin_fpr1/5`, `fa_episodes_per_month_coin_fpr1/5`, `fpr_realized_*`), thêm tách theo coin và phạm vi 5coin.
- θ do run1 chọn trên validation của từng fold (FPR danh nghĩa ≤ 1% và ≤ 5%); không đổi.
- Cổng: PR-AUC của M0 và M2 chạy lại == `S7_generalization/sets.csv` (scheme walkforward), sai ≤ 1e-3.
- Đọc: M0_dir walk-forward chưa từng có trong S7 (chỉ M0, M2), nên không có số run1 để đối chiếu riêng M0_dir; nó dùng cùng khung fold nên cùng độ tin cậy.

## 2. SHAP cục bộ (waterfall) cho Terra/UST, SVB/USDC, USDe/Binance (SPEC §11)
- Đã có từ S8/R3: bảng top-10 tại một hàng (hàng dương sớm nhất). Mới: nhiều mốc (−24, −12, −6, −3, −1 giờ so với onset) + hình waterfall + hình diễn biến SHAP theo nhóm, cho ô down 24h và down 6h.
- Cách làm = S8 (fit lại M2 bằng `run_folds`, TreeSHAP chính xác, log-odds trước Platt). Cổng: M2 tái lập OOF run1 (PR-AUC ≤ 1e-3) và `sigmoid(base + ΣSHAP) == điểm thô`.
- Giới hạn ghi trên hình: SHAP không phải nhân quả; NaN = thiếu dữ liệu, SHAP của cột thiếu thường chỉ nhận ra coin (R3); một sự kiện, một mô hình.

## 3. R-GCN tách 3 họ cạnh (Post-hoc Baseline Check)
**Câu hỏi.** Khi phân biệt loại cạnh (`shared_pool`, `collateral_exposure`, `lending_link`) thay vì ma trận kề nhị phân gộp, GNN có hơn GraphSAGE gộp cạnh của run1 (cùng seed) không?
**Thiết kế (cố định trước).** R-GCN 2 tầng: h' = ReLU(W_self h + Σ_r W_r mean_{N_r}(h)), 3 quan hệ, không basis decomposition. Mọi thứ còn lại = M5a run1 (đồ thị, đặc trưng, fold, 8 epoch, hidden 32, dropout 0,2, AdamW 1e-3, seed 20261103 + k, k = 0…5). Ô: down 24h và down 6h (giai đoạn 1); up 24h/6h chỉ nếu giai đoạn 1 xong và PC rảnh.
**Cổng (bắt buộc).** G1: R-GCN 1 quan hệ gộp tái lập từng hàng OOF của M5a run1 (max|Δscore| = 0; chứng minh mã mới chỉ thay tầng truyền thông điệp). G2: 3 quan hệ, cùng seed chạy hai lần giống hệt. G3: hash mã và cấu hình. G4: hợp ba họ cạnh == ma trận kề gộp của run1 (đã kiểm trên dữ liệu thật: 24 cạnh thông điệp = hợp của 18 + 1 + 12, trùng 7).
**Đo.** Chính: M5r vs M5a cùng seed (`compare_oof` ghép đôi, bootstrap theo cụm, n_boot 1000). Phụ (tham khảo): vs M5b, M5x, M2, M0_dir. "Đủ lực" = ≥ 30 hàng dương và ≥ 5 cụm dương. Phân loại như R5: ỔN ĐỊNH_CÓ_ÍCH (CONTRIBUTES ≥ 5/6 seed và |Δ trung bình| > khoảng ồn R), ỔN ĐỊNH_CÓ_HẠI (NEGATIVE ≥ 5/6), ỔN ĐỊNH_KHÔNG_ÍCH (không CONTRIBUTES ở seed nào và |Δ| < R), NHẠY_SEED (còn lại); không đủ lực => KHÔNG_ĐỦ_LỰC (chỉ báo số).
**Dự đoán đặt trước.** (a) Ở 5coin (4 cụm dương, ngưỡng 1%) mọi so sánh KHÔNG_ĐỦ_LỰC. (b) Ở `all`, chênh lệch M5r − M5a nằm trong khoảng ồn seed của R1. (c) `collateral_exposure` chỉ có một cạnh USDC→DAI nên W_collateral chỉ nhận gradient từ hàng của DAI; không kỳ vọng hiệu ứng riêng của họ này.
**Giới hạn khai báo trước.** R-GCN có nhiều tham số hơn M5a (3 ma trận W_r + W_self), nên "hơn" không phân biệt được "loại cạnh" với "nhiều tham số hơn". DAI–USDC–USDT xuất hiện ở hai quan hệ (pool và lending), nên nhận thông điệp hai lần. Đồ thị vẫn là 7 nút; không có bridge/holder (xem `EDGE_KINDS_EXCLUDED_2026-11-14.md`); đây không phải R-GCN trên đồ thị dị thể theo đề (6 loại nút).
**Được nói / không được nói.** Được nói: "R-GCN trên 3 họ cạnh có sẵn, so với GraphSAGE gộp cạnh, cho kết quả X ở ô/phạm vi Y (hậu kiểm, thăm dò)." Không nói: "đã kiểm đồ thị dị thể", "đã kiểm TGN", "R-GCN không có ích" nói chung.

## 4. LOSO cho GNN (M5a, M5b), 1 seed chuẩn
**Câu hỏi.** GNN khái quát sang stablecoin chưa thấy (LOSO) tốt hơn M2/luật/M5x không? (M2 LOSO ở run1 gần mức nền.)
**Thiết kế.** Fold LOSO của run1 (`make_folds(..., "loso")`, 7 fold, mỗi fold giữ một coin làm test); mã GNN run1 vốn đã chỉ dùng hàng train làm láng giềng khi fit. M5a, M5b ở seed 20261103; chạy lại M0, M2, M5x cùng fold để ghép đôi. Ô: down 24h, down 6h (up tùy chọn).
**Cổng.** M0 và M2 chạy lại phải khớp PR-AUC LOSO của S7 (≤ 1e-3) — chứng minh cùng thiết kế fold (đã kiểm ô down 6h: M0 0,050051 và M2 0,068036 khớp chính xác).
**Khai báo Confound Topology (ghi trong mọi đầu ra).** Rút một nút khỏi đồ thị 7 nút vừa kiểm tra khái quát hóa sang coin mới, vừa làm đổi cấu trúc liên kết giữa train (6 nút) và test (7 nút). Hai tác động không tách được từ một lần chạy. UST là nút cô lập nên fold UST không đổi topology; các fold khác có (`topology_by_fold.csv`). Tùy chọn `--with-noedge` (đồ thị rỗng, cùng mạng) là đối chứng thêm để thấy phần do cạnh; không phải bản chính.
**Đo.** Chỉ 1 seed nên không có khoảng ồn seed; so sánh ghép đôi bằng `compare_oof`, đọc theo cờ `powered` và `verdict`; không phân loại ổn định.
**Dự đoán đặt trước.** GNN LOSO không phân biệt được với M2/M5x (cùng mức gần nền); ở 5coin không đủ lực.
**Không được nói.** "GNN khái quát tốt/kém sang coin mới" như một kết luận (một seed, ít cụm, confound topology).

## 5. Khai báo
- Thiết kế R-GCN và LOSO được chọn sau khi đã thấy R1/R5 (GraphSAGE/GAT ≈ M5x) và bảng đối chiếu với đề; đây là kiểm tra sau-hậu-nghiệm, nằm cùng nhóm với R1–R5.
- Bốn hậu kiểm làm tăng số phép so sánh của toàn dự án; kết quả dương nào (nếu có) cần hiểu là giả thuyết cho nghiên cứu sau.
- Hậu kiểm 3 và 4 cần torch/GPU. Trợ lý chỉ kiểm được chúng trên dữ liệu tổng hợp (chạy được, G1/G2 của R-GCN đạt trên dữ liệu đó); chưa có số thật. Cổng kiểm vẫn chạy trên số thật để lỗi mã lộ ra trước khi báo số.

## 6. Quy tắc dừng
Đến 22/11 chưa có kết quả đạt cổng cho hậu kiểm 3 hoặc 4 thì bỏ mục đó, ghi "đã thử, không hoàn tất". Không làm trễ báo cáo cuối (≈ 01/12).

## 7. Cách đưa vào báo cáo
Chỉ thêm vào mục "Hậu kiểm mở rộng sau đóng băng", tách khỏi bảng điểm chính. Ô "CHƯA HOÀN THÀNH" ở D.6/BANG_DOI_CHIEU chuyển thành "đã chạy hậu kiểm (xem mục X)" kèm nhãn, không thành "đã chứng minh".
