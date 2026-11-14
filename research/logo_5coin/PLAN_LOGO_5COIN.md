# PLAN — Kiểm lại bỏ-một-nhóm (LOGO) trên phạm vi 5coin (đăng ký trước khi chạy), 2026-11-11

## 1. Vì sao làm
- Kết luận nhóm nguồn (A, B "đóng góp"; E_macro, E_news không có bằng chứng) trong S3 được tính trên phạm vi `all` (có LUSD, FRAX). Báo cáo S8 đã chỉ ra phạm vi `all` bị artifact thành phần LUSD/FRAX (tỷ lệ dương 60,7–66,7%, 100/244 hàng dương) nên kết luận đó **chưa được dùng** cho đến khi kiểm trên 5coin (USDC, USDT, DAI, USDe, UST).
- S3 không lưu OOF theo từng tập cột => không thể chấm lại; phải huấn luyện lại các tập LOGO.
- Đây là **post-hoc**, chạy sau khi đã thấy kết quả S3 trên `all`. Giao thức giữ nguyên run1; quy tắc diễn giải viết ở đây TRƯỚC khi thấy số.

## 2. Thiết kế (không đổi so với run1 ngoài mục ghi rõ)
- Dữ liệu XY v4.10, allowlist FINAL, LOEO from2021 (cụm 72h, purge+embargo 24h), M2 = LightGBM cấu hình đóng băng, seed, n_boot=1000, bootstrap ghép cặp theo cụm. Mã băm run1 `faa404cf…d7f7d1` phải không đổi (mã mới nằm ngoài `train_v2/` và `scripts/`).
- **Huấn luyện trên MỌI coin (như run1)**; chỉ **chấm điểm** trên hai phạm vi: `all` và `5coin` (bỏ LUSD, FRAX khỏi các hàng test). Không huấn luyện riêng trên 5coin để FULL trùng đúng OOF M2 của run1.
- Tập cột: FULL, FULL_MINUS_{A,B,C,D,E_macro,E_news}. Riêng E_news: so sánh FULL@OK vs FULL_MINUS_E_news@OK, huấn luyện chỉ trên hàng `E_news_coverage_status == OK` (giống `ablation.py`, SPEC §5E).
- Ô chạy (8): ngưỡng 0.5% và 1% × {down, up} × {6h, 24h}. Loại 1h (3–14 hàng dương) và 3% (5coin ≤3 cụm dương hoặc 0 hàng dương).
  - Ô 0.5% là ô có 7–8 cụm dương trên 5coin (đủ lực theo báo cáo độ nhạy ngưỡng). Ô 1% là ô chính của run1, dự kiến thiếu lực trên 5coin (3–4 cụm); vẫn chạy để đối chiếu với S3.

## 3. Kiểm tái lập (phải qua trước khi diễn giải)
- (a) OOF của FULL (huấn luyện lại) phải trùng OOF M2 đã lưu (run1/S1 với ô 1%; threshold_sensitivity/out với ô 0.5%) theo (fold_id, row): chênh điểm tối đa ≤ 1e-6. Nếu không trùng: báo cáo và KHÔNG diễn giải.
- (b) Ở phạm vi `all`, ΔPR-AUC của ô 1% phải gần với `S3_logo_ladder/<ô>/comparisons.csv` (from2021, all, logo). Ghi mọi chênh lệch.

## 4. Quy tắc diễn giải (đặt trước)
Với mỗi nhóm X và mỗi ô, trên phạm vi 5coin:
1. **Đủ lực** nếu ≥30 hàng dương và ≥5 cụm dương. Ô không đủ lực: liệt kê, **không diễn giải**.
2. Ô đủ lực: lấy `verdict` của `compare_oof` cho FULL vs FULL_MINUS_X (CONTRIBUTES / WEAK_EVIDENCE / NO_EVIDENCE / NEGATIVE / INSUFFICIENT_POWER theo MDE). ΔPR-AUC > 0 nghĩa là nhóm đóng góp.
3. Phân loại nhóm (chỉ trên ô đủ lực ở 5coin):
   - **KHÔNG_ĐỦ_LỰC**: không ô nào đủ lực.
   - **CÓ_HẠI**: có ô đủ lực NEGATIVE.
   - **ĐÓNG_GÓP_NHẤT_QUÁN**: ≥ nửa số ô đủ lực là CONTRIBUTES, không ô nào NEGATIVE.
   - **DẤU_HIỆU_LẺ**: có ≥1 ô CONTRIBUTES nhưng chưa đạt "nhất quán" => không được viết thành kết luận.
   - **KHÔNG_CÓ_BẰNG_CHỨNG**: có ô đủ lực nhưng không ô nào CONTRIBUTES.
4. Các ô cùng ngưỡng/hướng khác horizon (6h, 24h) chia sẻ gần như cùng sự kiện => **không** đếm là xác nhận độc lập. Tối đa 6 nhóm × 8 ô = 48 phép so sánh: một ô CONTRIBUTES lẻ loi không phải bằng chứng.
5. Không chọn ô đẹp nhất. Không đổi tham số sau khi thấy số.

## 5. Điều được và không được nói
- Được nói: nhóm nào có/không có bằng chứng đóng góp **trên 5coin, trong các ô đủ lực**, kèm số ô và số cụm.
- Không được nói: nhóm "vô dụng" hay "dư thừa" (chỉ "không có bằng chứng đóng góp"); đóng góp nhân quả; dùng số phạm vi `all` làm bằng chứng; tổng quát hóa sang ngưỡng 3% hoặc duration (§7A chưa chạy).
- Bỏ-một-nhóm đo đóng góp **biên** khi các nhóm khác còn đó: nhóm có thể bị che bởi nhóm tương quan. Bậc cộng dồn (ladder) chưa chạy lại trên 5coin.

## 6. Hạn chế đã biết
- Một seed; 5coin có 7–8 cụm dương ở 0.5% (3–4 ở 1%).
- E_news chỉ có tin quanh cửa sổ sự kiện/đối chứng: tập @OK nhỏ, nhiều khả năng thiếu lực.
- Huấn luyện trên mọi coin nên mô hình vẫn "thấy" LUSD/FRAX khi học; kết quả là đóng góp của nhóm cho mô hình run1 khi chấm trên 5coin, không phải mô hình tối ưu riêng cho 5coin.

## 7. Thời gian
- 8 ô × 9 lần huấn luyện (7 tập + 2 tập @OK) × 8 fold. Ước lượng 15–30 phút mỗi ô trên máy huấn luyện của bạn (S3 cũ tốn ~80 phút mỗi ô cho ~54 lần chạy). Script chạy tiếp được: ô nào có `CELL_DONE.json` thì bỏ qua; tập nào đã có OOF thì không huấn luyện lại.
