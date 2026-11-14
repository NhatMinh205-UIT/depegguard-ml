> TRẠNG THÁI (ghi 2026-11-11, sau khi viết PLAN): **PLAN này chưa được chạy riêng.** `run_s6_5coin.py` chưa bao giờ chạy xong. Chức năng chấm lại S6 cũ trên 5coin/4conn được gộp vào `research/s6_ust_edges/score_s6_ust_edges.py` (C2: phạm vi all/5coin/4conn, gồm kiểm tái lập 24/24 với `S6_graph/*/comparisons.csv`, cùng quy tắc §4–§5 dưới đây). Giữ file này để truy vết quy tắc phân loại.

# PLAN — Chấm lại S6 (đồ thị) trên phạm vi 5coin / 4coin-nối-đồ-thị từ OOF đã lưu (post-hoc, KHÔNG train)

Ngày viết: 2026-11-11. VIẾT TRƯỚC KHI CHẠY. Không đổi quy tắc sau khi thấy số.
Nhãn: "S6_5COIN — post-hoc, chấm lại OOF run1/S6_graph trên tập con hàng; không chọn lại mô hình (SPEC §15)".

## 1. Câu hỏi
S6 `all` gồm LUSD, FRAX (hợp phần "artifact" ở `all`, cùng lý do với LOGO 5coin) và UST (cô lập trong đồ thị, 0 cạnh).
Trên phạm vi sạch hơn, GraphSAGE/GAT có hơn baseline độc lập (M5x) không? Phụ: có hơn M2 và M0_dir không?

## 2. Phạm vi (chỉ lọc hàng OOF đã lưu; mô hình đã huấn luyện trên mọi coin)
- `all`: 7 coin — dùng làm KIỂM TÁI LẬP (phải khớp comparisons.csv của S6).
- `5coin`: bỏ LUSD, FRAX (5 coin: DAI, USDC, USDT, USDe, UST).
- `4conn`: bỏ LUSD, FRAX, UST (4 coin có cạnh trực tiếp: DAI, USDC, USDT, USDe).
Ô: 6 ô 1% của S6 (down/up × 1h/6h/24h). S6 không chạy ô 0.5%. Ô 1h báo cáo nhưng gần như chắc chắn không đủ lực.

## 3. So sánh (cùng hàng OOF, bootstrap ghép cặp theo cụm, n_boot=1000, seed mặc định như run1)
Ứng viên vs M5x (chính, RQ3-E1): M5a, M5b, M5a_direct, M5b_direct.
Phụ: M5a vs M5a_direct, M5b vs M5b_direct (hiệu ứng cạnh gián tiếp); M5a, M5b vs M2; M5a, M5b vs M0_dir (reference_is_rule).
M0_dir lấy từ run1/S0_rule/<ô>/oof/M0_dir_<hướng>.parquet, khớp khóa fold_id|row với OOF S6.

## 4. "Đủ lực" và phân loại
Đủ lực khi ≥30 hàng dương VÀ ≥5 cụm dương trong phạm vi (cùng quy tắc LOGO 5coin). Verdict lấy nguyên từ AG.compare_oof (gồm MDE).
Với mỗi (phạm vi, mô hình đồ thị vs M5x) phân loại trên các ô ĐỦ LỰC:
- KHÔNG_ĐỦ_LỰC: không ô nào đủ lực.
- CÓ_HẠI: có ô đủ lực verdict NEGATIVE.
- ỦNG_HỘ_NHẤT_QUÁN: ≥ nửa số ô đủ lực là CONTRIBUTES (và ≥1).
- DẤU_HIỆU_LẺ: ≥1 CONTRIBUTES nhưng < nửa.
- KHÔNG_CÓ_BẰNG_CHỨNG: còn lại.
Không gộp ô, không chọn ô đẹp nhất; liệt kê mọi ô.

## 5. Kiểm tái lập (bắt buộc trước khi tin số 5coin)
Ở phạm vi `all`, mọi cặp phải khớp `S6_graph/<ô>/comparisons.csv` về d_pr_auc (|sai| < 1e-9) và verdict. Không khớp → dừng, báo lỗi, không báo cáo 5coin.

## 6. Giới hạn đã biết trước khi chạy
- 5coin ở 1%: chỉ ~3–4 cụm dương → nhiều ô sẽ KHÔNG_ĐỦ_LỰC; "không đủ lực" ≠ "không có tác dụng".
- UST cô lập (0 cạnh) → trên 5coin/4conn, kết luận KHÔNG nói được gì về lan truyền Terra.
- S6 chỉ chạy trên hàng tin OK (E_news_coverage_status=OK) → tập hàng nhỏ hơn run1 khác.
- Nếu `all` là nơi duy nhất mô hình đồ thị khác M5x, đó là dấu hiệu artifact thành phần, không phải bằng chứng đồ thị.
