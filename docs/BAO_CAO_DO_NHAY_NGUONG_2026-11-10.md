# Báo cáo độ nhạy ngưỡng nhãn (SPEC §2) — 2026-11-10

Nhãn: **bổ sung sau kết quả (post-hoc)**, hoàn thành phần SPEC §2 còn thiếu; không dùng để chọn lại mô hình/ngưỡng (SPEC §15). Người làm: Claude (tự rà soát, chưa có người độc lập). Kế hoạch và quy tắc diễn giải được viết **trước** khi thấy số: `claude/ke_hoach_do_nhay_nguong_2026-11-10.md`.

Số liệu: `research/threshold_sensitivity/out/` (`SUMMARY.md`, `summary_table.csv`, `classification.json`, `META.json`). Mã băm trước/sau chạy = mã băm run1 (`faa404cf…d7f7d1`), `hash_unchanged = true`.

## 1. Kết luận

1. Theo quy tắc đặt trước, phân loại là **BỀN**: ở mọi ô đủ lực trên 5coin, M2 **không hơn** luật có hướng M0_dir.
2. **Bằng chứng chỉ có ở ngưỡng 0.5%.** Cả 4 ô đủ lực đều ở 0.5% (7–8 cụm dương). Ở **3% không có ô nào đủ lực** (≤3 cụm dương), nên **không kết luận được** về ngưỡng 3%.
3. Ở 4 ô đủ lực, ΔPR-AUC (M2 − M0_dir) đều **âm** (−0,05 đến −0,09) và cận trên CI95 ≤ 0,043. Không có dấu hiệu M2 hơn luật ở ngưỡng 0.5% dù đã có nhiều cụm hơn so với ngưỡng 1%.
4. Phạm vi `all` có hai ô CONTRIBUTES (0.5% down 24h: +0,229; 1% up 24h: +0,140). **Không dùng**: đây là phạm vi bị artifact thành phần LUSD/FRAX (báo cáo S8).

## 2. Các ô đủ lực (5coin; ≥30 hàng dương và ≥5 cụm dương)

| Ngưỡng | Hướng | h | Hàng dương / cụm | PR-AUC M0_dir | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | Kết luận pipeline |
|---|---|---|---|---|---|---|---|---|
| 0.5% | down | 6 | 67 / 8 | 0,204 | 0,141 [0,020; 0,301] | −0,063 [−0,264; 0,043] | 0,142 | NO_EVIDENCE |
| 0.5% | down | 24 | 275 / 8 | 0,093 | 0,042 [0,010; 0,105] | −0,052 [−0,149; 0,003] | 0,142 | INSUFFICIENT_POWER |
| 0.5% | up | 6 | 81 / 7 | 0,084 | 0,032 [0,010; 0,055] | −0,051 [−0,148; 0,003] | 0,151 | NO_EVIDENCE |
| 0.5% | up | 24 | 300 / 7 | 0,138 | 0,048 [0,011; 0,099] | −0,091 [−0,161; 0,003] | 0,151 | NO_EVIDENCE |

Ô 0.5% down 24h đạt ngưỡng hàng/cụm nhưng pipeline vẫn ghi INSUFFICIENT_POWER (theo quy tắc MDE); giữ nguyên, không sửa.

## 3. Các ô không diễn giải được

- Mọi ô 1h (3–13 hàng dương).
- Mọi ô 1% (3–4 cụm dương): số khớp báo cáo S8 mục 6 (ví dụ down 6h: M0_dir 0,194, M2 0,218; down 24h: 0,195 / 0,067), tức pipeline chấm lại tái tạo đúng số cũ.
- Mọi ô 3% down (3 cụm dương, 5–120 hàng dương).
- **3% up: không có hàng dương nào ở 5coin** (cả ba horizon). Các cú tăng ≥3% chỉ xuất hiện ở LUSD/FRAX. `make_summary` in ba dòng `nan` cho trường hợp này (lỗi hiển thị, không ảnh hưởng phân loại; ba dòng không được tính là đủ lực).

## 4. Điều được và không được nói

**Được:** "Dịch ngưỡng nhãn từ 1% xuống 0.5% (7–8 cụm dương), mô hình M2 vẫn không hơn luật có hướng; kết luận chính không đổi ở phạm vi 5coin." "Ở 3% không đủ sự kiện để kết luận."

**Không được:** "kết luận bền ở mọi ngưỡng" (3% không kiểm được); dùng số phạm vi `all` làm bằng chứng; nói mô hình hơn/thua tốt-xấu tuyệt đối (đây là so với luật M0_dir, trên 5coin); nói đã kiểm duration (§7A chưa chạy).

## 5. Hạn chế

- Chạy sau khi đã thấy kết quả 6 ô chính (đã nêu trong kế hoạch); quy tắc diễn giải đặt trước.
- 12 ô là đa so sánh; không ô nào CONTRIBUTES ở 5coin nên không có vấn đề chọn ô đẹp.
- 3% chỉ có ~18 onset down; 3–4 cụm.
- Số "hàng dương" trong log chạy (ví dụ 1466 ở 0.5% down 24h) khác bảng (505 ở `all`): nhiều khả năng log đếm toàn ô còn bảng chỉ đếm hàng được chấm trong các fold test; đây là suy luận, chưa kiểm.
- Một seed chia; chưa có rà soát độc lập. Duration (SPEC §7A, 27 ô) chưa chạy.
