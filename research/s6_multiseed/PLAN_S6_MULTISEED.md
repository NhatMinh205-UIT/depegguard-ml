# PLAN R1 — S6 đa seed: đo biến thiên do huấn luyện của GraphSAGE/GAT (post-hoc, ngoài train_v2/) — viết 2026-11-11, TRƯỚC khi chạy

Nhãn: "S6_MULTISEED — post-hoc; run1 (seed 20261103) vẫn là kết quả chính; không chọn lại mô hình (SPEC §15)".
Mã `train_v2/` không đổi (hash `faa404cf…d7`, script dừng nếu đổi). Thư mục: `research/s6_multiseed/`.

## 1. Câu hỏi
Kết quả S6 ở run1 (GraphSAGE ≈ M5x, GAT kém) là một seed. Phép chạy thăm dò S6 cạnh UST cho thấy PR-AUC giữa 3 seed dao động 0,08–0,13. Hỏi: (i) khi lặp nhiều seed, M5a/M5b có hơn baseline độc lập M5x không, và kết luận đó ổn định theo seed không; (ii) run1 nằm ở đâu trong phân phối seed (may hay rủi); (iii) khoảng ồn huấn luyện là bao nhiêu để làm ngưỡng diễn giải.
Đây là cái còn thiếu của H3.4 (GNN tĩnh): "kết quả GNN nhạy với seed" hiện chỉ có 3 seed, ô down.

## 2. Thiết kế
- Mô hình: M5a (GraphSAGE), M5b (GAT), M5x (XGBoost từng coin, đối chứng không láng giềng). Đồ thị run1 (E.EDGES gốc, **không** cạnh UST). Mọi thứ khác như run1: XY, feature, fold, siêu tham số, kiến trúc, 8 epoch.
- Seed: `20261103 + k`, k = 0 (đối chứng tái lập: phải khớp OOF run1 từng hàng, max|Δscore| = 0) và k = 1…5.
- Ô: **ưu tiên** down 24h và down 6h (1%). Mở rộng (nếu còn giờ máy, không bắt buộc): up 24h, up 6h. Ô 1h không chạy (không diễn giải được). Không chọn ô.
- Không train lại M2, M0_dir, M5a_direct, M5b_direct (lấy OOF run1).
- Chi phí ước lượng từ log run1: M5a ≈ 2,3 phút, M5b ≈ 2,7 phút mỗi ô, M5x chưa đo (đo ở lần chạy thử). Ước 6 seed × 3 mô hình × 2 ô ≈ 1,5–2 giờ máy.

## 3. Đo và phân loại (đặt trước)
Phạm vi: `all` (kiểm tái lập), `5coin` (chính), `4conn`. "Đủ lực" = ≥30 hàng dương và ≥5 cụm dương.
Với mỗi (ô, mô hình, phạm vi): PR-AUC theo seed k = 0…5 → trung bình, SD, min, max, **khoảng ồn R = max − min**, và hạng của run1 (k = 0) trong 6 giá trị.
Với mỗi (ô, phạm vi) và mỗi seed: `compare_oof` ghép đôi cùng seed, n_boot 1000: M5a vs M5x, M5b vs M5x (verdict, ΔPR-AUC, đủ lực). Cũng M5a, M5b vs M2 và vs M0_dir (tham khảo).
Phân loại mỗi so sánh (M5a vs M5x, M5b vs M5x), chỉ trên phạm vi/ô ĐỦ LỰC:
- **ỔN ĐỊNH_CÓ_ÍCH**: verdict CONTRIBUTES ở ≥ 5/6 seed.
- **ỔN ĐỊNH_KHÔNG_ÍCH**: verdict không phải CONTRIBUTES ở 6/6 seed, và |Δ trung bình| < khoảng ồn R lớn nhất của hai mô hình.
- **ỔN ĐỊNH_CÓ_HẠI**: NEGATIVE ở ≥ 5/6 seed.
- **NHẠY SEED**: còn lại (verdict đổi giữa các seed).
Ô không đủ lực: chỉ báo số, ghi KHÔNG_ĐỦ_LỰC, không phân loại.
Diễn giải chênh lệch giữa hai mô hình là "khác thật" chỉ khi |trung bình PR-AUC hai mô hình lệch nhau| > R lớn nhất của hai mô hình VÀ phân loại ổn định. Còn lại: "không phân biệt được với biến thiên seed".
Phụ (mô tả, 1 sự kiện): Terra (fold loeo_c24), ô down 24h, FPR 1%: số seed trong 6 mà M5a bắt ≥ 1 hàng dương của USDT (so với M0_dir/M2 từ run1).

## 4. Kiểm tái lập (bắt buộc, trước khi tin số)
(1) k = 0 khớp OOF run1 từng hàng (max|Δscore| = 0), cả M5a, M5b, M5x. Không khớp → dừng, báo lỗi, không báo cáo.
(2) Nếu có tệp seed1/seed2 của S6 cạnh UST (`research/s6_ust_edges/out/<ô>/oof/M5a_orig_seed{1,2}.parquet`), k = 1, 2 của M5a phải khớp (kiểm chéo độc lập về tất định).
(3) Nếu M5x không đổi theo seed (XGBoost không lấy mẫu ngẫu nhiên): báo "M5x không phụ thuộc seed", R_M5x = 0.

## 5. Được nói / không được nói (đặt trước)
Được: "Trên 6 seed, M5a/M5b so với M5x được phân loại X; biến thiên PR-AUC theo seed là R; run1 xếp hạng h/6." Không được: kết luận về lan truyền (R1 không chạm lan truyền); coi seed là mẫu độc lập về sự kiện (sức mạnh vẫn do số cụm quyết định: 5coin 3–4 cụm); gộp ô; chọn seed đẹp nhất.

## 6. Giới hạn biết trước
Seed chỉ thay đổi khởi tạo/xáo trộn của huấn luyện, không thay đổi dữ liệu hay fold, nên biến thiên giữa seed không phải biến thiên do mẫu. 5 seed là đủ để ước lượng khoảng ồn thô, không để ước lượng phân phối. Đồ thị tĩnh, UST cô lập như run1.

## ADDENDUM 2026-11-11 (sau lần chạy thử, TRƯỚC khi có kết quả chính thức)
Chạy thử M5x trên môi trường Linux CPU của phiên làm việc (không phải PC của run1): seed+0 **không** khớp OOF run1 (max|Δscore| = 0,25); seed+1 lệch seed+0 tối đa 0,28. Kết luận: (i) tất định chỉ đúng trên **cùng máy/cùng phần cứng và thư viện** với run1 (PC, GPU, torch 2.11+cu128); (ii) **phải chạy R1 trên PC của run1**, không chạy ở môi trường khác; (iii) M5x **có phụ thuộc seed** (R_M5x > 0), điều kiện §4(3) không xảy ra. Kết quả chạy thử đã chuyển vào `_vm_smoke_test_NOT_FOR_USE/` và không được dùng. Đo thời gian: M5x ≈ 51 giây/lần (CPU). Kiểm tái lập §4(1) vẫn là cổng bắt buộc: không khớp thì scorer dừng.
