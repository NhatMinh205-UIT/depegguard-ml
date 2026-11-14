# PLAN — S6 với cạnh UST (run thăm dò mới, ngoài train_v2/, KHÔNG thay run1)

Ngày viết: 2026-11-11, TRƯỚC khi chạy. Không đổi quy tắc sau khi thấy số.
Nhãn: "S6_UST_EDGES — post-hoc, THĂM DÒ; run1 giữ nguyên là kết quả chính (SPEC §15)".

## 1. Câu hỏi
Ở run1, UST là nút cô lập (0 cạnh; EXCLUDED: "pool UST-3CRV chưa thu"). Lý do đó đã hết: pool B (0xCEAF…B269, UST-3CRV) đã thu và QA (research/pool_signal, QA_REPORT.json).
Khi UST có cạnh, GraphSAGE/GAT có (i) hơn baseline độc lập M5x, (ii) cho tín hiệu lan truyền Terra sang USDT/USDC/DAI mà run1 không có (M5a lead USDT 0/24h) hay không?

## 2. Thay đổi DUY NHẤT
Thêm 3 cạnh vô hướng `shared_pool` UST–DAI, UST–USDC, UST–USDT, `indirect=True` (metapool ghép 3CRV, như LUSD/FRAX; D14), nguồn = dữ liệu pool B.
- Không đổi XY, feature, fold, seed (20261103), siêu tham số, kiến trúc, n_boot.
- Cạnh áp ở MỌI fold (ma trận kề tĩnh). Đồ thị `_direct` (include_indirect=False) KHÔNG đổi → M2, M5x, M5a_direct, M5b_direct dùng lại OOF run1, không train lại.
- Cài bằng cách thay `E.EDGES` trong script ngoài train_v2/ (hash mã run1 giữ nguyên; ghi lại vào META).
Chỉ train lại M5a, M5b (M5a_ust, M5b_ust). 6 ô 1% như S6 run1 (down/up × 1h/6h/24h). Ô ưu tiên chạy trước: down_24h, down_6h.

## 3. Kiểm soát (bắt buộc)
(a) Kiểm tra: UST hết cô lập ở đồ thị chính và VẪN cô lập ở đồ thị direct.
(b) ĐỐI CHỨNG tiếng ồn: chạy lại M5a với cạnh CŨ ở ô down_24h, so score với OOF run1. Nếu khác (GPU/thứ tự không tất định), đó là mức ồn nền; mọi chênh lệch M5a_ust vs M5a cũ nhỏ hơn mức ồn đó KHÔNG được diễn giải là tác dụng của cạnh.
(c) Trôi dạt ngoài Terra: báo mean|Δscore| M5a_ust vs M5a cũ ở các fold không chứa Terra.

## 4. Tiêu chí (đặt trước)
C1 (chính, mô tả — Terra, fold loeo_c24, xem `contagion_secondary.py` làm mẫu): lead time ở FPR 1% / 24h cho USDT: M5a_ust vs M5a cũ vs M0_dir vs M2. Báo số, không kết luận mạnh (1 sự kiện).
C2 (thống kê): compare_oof M5a_ust vs M5x, M5b_ust vs M5x, và vs bản cũ, vs M2, vs M0_dir; phạm vi all / 5coin / 4conn (4conn = DAI, USDC, USDT, USDe) — cùng quy tắc "đủ lực" (≥30 hàng dương, ≥5 cụm dương) và phân loại như PLAN_S6_5COIN.md §4. Verdict nguyên từ AG.compare_oof.
C3: trôi dạt (3c) và kiểm tái lập đối chứng (3b).
Không chọn ô đẹp nhất; liệt kê mọi ô.

## 5. Cách đọc kết quả (đặt trước)
- Chỉ nói "cạnh UST giúp" nếu: C2 ở phạm vi `all` hoặc `5coin` có CONTRIBUTES ở ô đủ lực VÀ độ lệch vượt mức ồn nền (3b). Lead USDT tăng ở Terra một mình = gợi ý, không phải bằng chứng.
- Nếu không đủ lực / không khác: báo "đã nối UST, vẫn không có bằng chứng; sức mạnh bị giới hạn bởi 2 sự kiện lan truyền".
- Báo CẢ run1 và run mới trong báo cáo; run1 vẫn là kết quả chính.

## 6. Giới hạn biết trước
- Chỉ Terra (và SVB cho USDC→DAI) là sự kiện lan truyền có dữ liệu on-chain.
- Cạnh tĩnh: có thể làm lệch nhẹ điểm các coin khác ở fold khác (3c đo việc này).
- Pool A (nhỏ) không dùng làm nguồn riêng; chỉ pool B.

## ADDENDUM 2026-11-11 (sau khi chạy 2 ô down; THÊM SAU khi thấy kết quả đối chứng, CHƯA thấy PR-AUC/lead của run mới)
Đã thấy: đối chứng (M5a, cạnh cũ, seed cũ, ô down_24h) tái lập run1 CHÍNH XÁC (max|Δscore| = 0) → huấn luyện tất định, mức "ồn nền do GPU" = 0.
Hệ quả: đối chứng 3(b) KHÔNG còn đo được biến thiên do đường huấn luyện bị xáo khi đổi cạnh. Thêm 3(d): M5a với 2 seed khác (seed+1, seed+2), mỗi seed chạy cả cạnh cũ và cạnh mới, ở các ô đã chọn (`--seed-variation`).
Quy tắc: khoảng dao động PR-AUC / lead giữa các seed (cùng cấu hình cạnh) là "mức ồn huấn luyện". Chỉ diễn giải chênh lệch cạnh mới − cũ là tác dụng của cạnh nếu |chênh lệch trung bình giữa hai cấu hình| > khoảng dao động giữa seed. Còn lại: "không phân biệt được với biến thiên huấn luyện".
Đã thấy thêm (mô tả, không phải hiệu năng): trôi dạt score M5a_ust vs run1 ở down_24h: mean|Δ| 0,0029 trên các coin khác, 0,0001 trên UST, max 0,999 (có hàng đổi mạnh). Điều này khớp cảnh báo PLAN §6 về cạnh tĩnh.
