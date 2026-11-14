# PLAN R5 — GNN tĩnh có trọng số cạnh theo thời gian (M5a_dyn, M5b_dyn) — viết 2026-11-13, TRƯỚC khi viết mã và chạy

Nhãn: "S6_DYN — post-hoc, THĂM DÒ; run1 (seed 20261103) vẫn là kết quả chính; không chọn lại mô hình (SPEC §15)".
Trạng thái: **bản nháp chờ Minh duyệt. Chưa có mã. Chưa chạy.** Mã đặt ngoài `train_v2/` (hash `faa404cf…` giữ nguyên, script tự kiểm).
Mục SPEC liên quan: §12.5 (RQ3-E4, Stretch: "edge weight theo thời gian từ pool liquidity, swap flow"). Đây KHÔNG phải TGN. Tên gọi trong báo cáo: "GNN tĩnh có trọng số cạnh theo thời gian". Không gọi là T-GNN/TGN.
Mở lại hướng đã ghi "đóng cứng" ở kế hoạch đóng §3.2: theo yêu cầu của Minh 13/11, chỉ bản nhẹ này.

## 1. Câu hỏi
Khi trọng số các cạnh có nghĩa kinh tế DeFi đổi theo giờ, GraphSAGE/GAT có (i) hơn chính nó với trọng số cố định (cùng seed), (ii) hơn baseline không láng giềng M5x không? Phụ: có bắt Terra→USDT, USDC→DAI (SVB) sớm hơn không (mô tả, 1 sự kiện mỗi loại).

## 2. Thiết kế (cố định trước)
- **Topology = đồ thị run1** (E.EDGES gốc; UST cô lập, 0 cạnh). Chỉ thay TRỌNG SỐ của hai họ cạnh:
  1. `shared_pool` giữa các coin 3pool (DAI, USDC, USDT): trọng số theo `B_curve_imbal_3pool` (XY, nhóm B).
  2. `collateral_exposure` USDC→DAI: trọng số theo `C_maker_usdc_share` (XY, nhóm C, chỉ DAI; dữ liệu ngày, available_time = ngày + 24h, KHÔNG phải theo giờ).
  Mọi cạnh khác của run1 (gián tiếp LUSD/FRAX, USDe…) giữ trọng số cố định như run1.
- **Hàm trọng số (cố định, không đổi sau khi thấy số):** w_t = clip(x_t / median_train(x), 0,25; 4), x = |`B_curve_imbal_3pool`| hoặc `C_maker_usdc_share`; median chỉ tính trên train của fold. x thiếu → w = 1 (trọng số run1). Mọi x lấy theo `available_time ≤ t` (cột XY đã như-of).
- **Kiến trúc:** M5a_dyn = GraphSAGE, tổng hợp láng giềng có trọng số w_t. M5b_dyn = GAT, log(w_t) cộng vào logit attention. Siêu tham số, 8 epoch, XY, feature, fold, seed như run1.
- **Không dùng, kèm lý do (ghi trong báo cáo):**
  - Tương quan trượt của độ lệch giá: SPEC §12.1 chỉ cấm làm cạnh DUY NHẤT (đề cho phép làm đặc trưng cạnh), nhưng không đưa vào bản chính vì nó lẫn "đồng biến giá chung" với "lan truyền qua hạ tầng DeFi" (đúng thứ H3.1 cần tách) và là hàm của nhóm A đã có ở nút.
  - Trọng số theo giờ từ pool UST-3CRV: dữ liệu pool B chưa nối vào XY (`bao_cao_qa_pool_curve_ust`: muốn dùng huấn luyện cần XY mới + QA + ký lại GOLD), `availability_verified = false`, chỉ phủ 2021-12 → 2022-05, và quy tắc pool đã được thiết kế sau khi xem dữ liệu quanh Terra. Ghi vào Giới hạn.

## 3. Ô, seed, kiểm soát
- Ô `all` (và lọc 5coin, 4conn): **giai đoạn 1** down 24h, down 6h. **Giai đoạn 2** (chỉ sau khi giai đoạn 1 chấm xong, nếu PC rảnh): up 24h, up 6h. Ô 1h không chạy.
- Seed 20261103 + k, k = 0…5. Đối chứng M5a, M5b, M5x: dùng OOF R1 đã có, cùng seed (không train lại).
- Chi phí ước (từ log R1, CHƯA đo cho bản dyn): ô down ≈ 2,3 và 2,7 phút/lần chạy → 24 lần ≈ 1 giờ; ô up cỡ R1 (≈ 8,3 giờ cho 36 lần) → 24 lần ≈ 5–6 giờ.

## 4. Cổng (bắt buộc, hỏng thì dừng, không báo số)
G1. Với w ≡ 1, M5a_dyn và M5b_dyn seed+0 PHẢI tái lập OOF run1 từng hàng (max|Δscore| = 0). Chứng minh mã mới chỉ thay trọng số.
G2. Cùng seed chạy hai lần cho kết quả giống hệt (PC của run1).
G3. Hash `train_v2/` không đổi.
G4. Không cột nào dùng ngoài `available_time ≤ t`; kiểm bằng cách cắt cụt tại Terra/SVB, trọng số tại t không đổi.

## 5. Đo và phân loại (đặt trước; cùng quy tắc R1)
"Đủ lực" = ≥30 hàng dương và ≥5 cụm dương. Mỗi (ô, phạm vi, mô hình): PR-AUC theo 6 seed, khoảng ồn R = max − min.
- Chính: dyn vs bản trọng số cố định cùng seed (M5a_dyn vs M5a; M5b_dyn vs M5b), `compare_oof` ghép đôi, n_boot 1000.
- Phụ: dyn vs M5x; vs M2; vs M0_dir (tham khảo).
- ỔN ĐỊNH_CÓ_ÍCH: CONTRIBUTES ở ≥ 5/6 seed VÀ |Δ trung bình| > R lớn nhất của hai mô hình. ỔN ĐỊNH_KHÔNG_ÍCH: không CONTRIBUTES ở 6/6 và |Δ| < R. ỔN ĐỊNH_CÓ_HẠI: NEGATIVE ≥ 5/6. NHẠY_SEED: còn lại. Ô không đủ lực: chỉ báo số, KHÔNG_ĐỦ_LỰC.
- Mô tả: Terra→USDT (fold loeo_c24, down 24h, FPR 1%) và SVB (loeo_c26, down 6h): số hàng dương bắt được và lead, dyn vs static vs M5x vs M0_dir, qua 6 seed.
- Dự đoán đặt trước (để không "thấy rồi mới giải thích"): 5coin 24/24 KHÔNG_ĐỦ_LỰC; ở `all` chênh lệch dyn − static nằm trong khoảng ồn; `C_maker_usdc_share` đổi chậm (0,31 → 0,37 → 0,51 quanh SVB, P4b) nên trọng số USDC→DAI gần như hằng trước onset.

## 6. Được nói / không được nói
**Được nói (nếu kết quả như dự đoán):** "Trọng số cạnh theo thời gian (pool 3pool, tỷ trọng USDC trong collateral DAI) không tạo khác biệt phân biệt được với biến thiên seed; T-GNN/TGN đầy đủ không làm."
**Không được nói:** "dynamic GNN không có ích" nói chung; "đã kiểm T-GNN/TGN"; dùng lead một sự kiện làm bằng chứng; nói cạnh UST theo giờ đã được kiểm.

## 7. Khai báo trước khi chạy
- Tôi đã xem hành vi của hai chuỗi x quanh SVB/Terra ở P4b/P4c (mô tả) trước khi viết hàm trọng số.
- Hàm trọng số là lựa chọn thiết kế tùy ý trong số nhiều lựa chọn; kết quả chỉ nói về hàm này.
- 6 seed, 4 ô đủ lực ở `all`, 8 cụm down; không đủ lực ở 5coin.

## 8. Quy tắc dừng
Đến 18/11 chưa có kết quả tái lập được (G1–G4 đạt) thì bỏ, ghi "đã thử, không hoàn tất". Không làm trễ V4–V9. Đóng băng 24/11 giữ nguyên.

## 9. Việc cần trước khi viết mã (Claude)
Đọc mã mô hình M5a/M5b trong `train_v2` (cách đồ thị/ma trận kề được dựng, GAT có nhận được hệ số cạnh không). Nếu GraphSAGE/GAT hiện tại dùng ma trận kề nhị phân không thể chèn trọng số mà không sửa `train_v2/`, thì M5a_dyn/M5b_dyn phải là bản sao ngoài `train_v2/` và G1 là cổng chứng minh bản sao đúng.
