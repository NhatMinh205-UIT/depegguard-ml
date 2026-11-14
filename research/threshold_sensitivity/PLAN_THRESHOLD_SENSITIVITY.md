# PLAN — Độ nhạy ngưỡng nhãn (đăng ký trước khi chạy), 2026-11-10

## 1. Vị trí trong đề tài và trạng thái
- Đề tài yêu cầu: "Các ngưỡng này cần được kiểm tra độ nhạy". SPEC TRAIN_V2 §2 đã đặt sẵn **12 ô độ nhạy ngưỡng** `R_n1_{0.5pct,3pct}_{down,up}` × horizon {1h,6h,24h}; run1 mới chạy 6 ô chính (1%). Đây là **hoàn thành phần SPEC §2 còn thiếu**, không phải ý tưởng mới.
- Phải khai báo: lần chạy này diễn ra **sau khi đã thấy kết quả 6 ô chính** và sau các phân tích post-hoc (S8, split ablation, event study). Vì thế nó không "đăng ký trước" theo nghĩa nghiêm ngặt về thời điểm; tính chặt chẽ nằm ở chỗ: giao thức, mô hình, fold, siêu tham số **giữ nguyên run1**, và quy tắc diễn giải được viết **trước khi** thấy số của 12 ô.
- Không phủ định phần SPEC §7A (duration 1h/2h/4h) — **chưa chạy** trong đợt này; nêu rõ là còn thiếu.

## 2. Thiết kế (không đổi gì so với run1 ngoài danh sách dưới đây)
- Dữ liệu XY v4.10 (hash đóng băng), 164 đặc trưng + 14 cờ missing, allowlist FINAL, phạm vi từ 2021-01-01, LOEO (cụm 72h, test ±7 ngày, purge+embargo 24h), seed, n_boot=1000 bootstrap theo cụm.
- Mô hình và giai đoạn: **đầy đủ như run1** — chạy nguyên văn S0_rule + S1_baselines (M0, M0_dir, M1, M2, M2p; cohort all và @dev; bảng theo coin/loại) + S7_generalization (LOEO/LOSO/walk-forward) trên từng ô độ nhạy. Không bỏ gì.
- Thêm so với run1: chấm điểm lại từ cùng OOF cho phạm vi **5coin** (bỏ LUSD, FRAX) và so sánh M2 vs M0_dir, M2p vs M0_dir, M2p vs M2 trên cả `all` và `5coin`.
- Kiểm: code hash trước/sau = `faa404cf…d7f7d1` (run1). Mã mới nằm ngoài `train_v2/` và `scripts/`.

## 3. Phạm vi chính
- **5coin** (USDC, USDT, DAI, USDe, UST) là phạm vi chính vì phạm vi `all` bị artifact thành phần LUSD/FRAX (báo cáo S8). `all` chỉ là tham khảo, không dùng làm bằng chứng.

## 4. Quy tắc diễn giải (đặt trước)
Với mỗi ô, phạm vi 5coin:
1. **Đủ lực** nếu ≥30 hàng dương và ≥5 cụm dương (ngưỡng INSUFFICIENT_POWER của pipeline). Ô không đủ lực: **không diễn giải**, chỉ liệt kê.
2. Ô đủ lực: lấy kết luận `M2 vs M0_dir` từ `compare_oof` (CONTRIBUTES / WEAK_EVIDENCE / NO_EVIDENCE / NEGATIVE / INSUFFICIENT_POWER theo MDE).
3. Phân loại tổng (chỉ trên ô đủ lực ở 0.5% và 3%):
   - **BỀN**: không ô nào CONTRIBUTES ⇒ kết luận chính (mô hình ≈ luật hướng, không hơn có ý nghĩa) không đổi khi dịch ngưỡng.
   - **ĐỔI**: mọi ô đủ lực CONTRIBUTES ⇒ kết luận chính không bền.
   - **HỖN HỢP**: còn lại ⇒ báo cáo từng ô, không tổng quát hóa.
   - **KHÔNG_ĐỦ_LỰC**: không ô nào đủ lực ⇒ không kết luận về độ nhạy.
4. Không chọn ô tốt nhất để tuyên bố thắng. Không điều chỉnh bất kỳ tham số nào sau khi thấy số. 12 ô là đa so sánh: một vài ô CONTRIBUTES lẻ loi không được coi là bằng chứng.

## 5. Có thể và không thể nói
- Được nói: kết quả có/không bền khi ngưỡng đổi 0.5%/3%; số sự kiện/cụm ở mỗi ngưỡng; ô nào thiếu lực.
- Không được nói: "mô hình tốt hơn" nếu không CONTRIBUTES trên 5coin và đủ lực; không dùng số phạm vi `all` làm bằng chứng chính; không nói đã kiểm duration (§7A) khi chưa chạy.

## 6. Hạn chế đã biết
- Ngưỡng 3% chỉ có ~18 onset (4 fold LOEO) ở 24h trên dữ liệu thật ⇒ nhiều khả năng thiếu lực.
- Thứ tự cụm/số fold thay đổi theo ngưỡng nên PR-AUC giữa các ngưỡng không so trực tiếp được (khác tỷ lệ dương); chỉ so **ΔM2−M0_dir** và kết luận.
- Chạy sau khi thấy kết quả chính (xem §1).
