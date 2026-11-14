# PLAN R2 — Độ nhạy theo độ dài sự kiện (n = 2 giờ) + ước lượng giờ máy — viết 2026-11-11, TRƯỚC khi chạy

Nhãn: **post-hoc; chạy sau khi đã thấy kết quả 6 ô chính và độ nhạy ngưỡng**; giao thức, mô hình, fold, siêu tham số giữ nguyên run1. Phần này xin quyết định D-C của Minh. Chưa chạy gì.

## 1. Phần SPEC §7A còn thiếu
Đề bài hỏi độ nhạy theo độ dài sự kiện. XY v4.10 có nhãn `R_n1_*` (1 giờ vượt ngưỡng) và `R_n2_*` (**2 giờ liên tiếp** vượt ngưỡng) cho ngưỡng 0,5%, 1%, 3% và horizon 1h, 6h, 24h. **Không có nhãn 4 giờ** (`R_n4_*`) trong XY. Do đó: n = 2 giờ làm được; **n = 4 giờ: không làm, ghi "không có nhãn trong XY v4.10"** (không tự dựng nhãn mới, vì sẽ đổi dữ liệu đã đóng băng).

## 2. Ô nào đáng chạy (kiểm trước, từ dữ liệu, phạm vi 5coin từ 2021, đủ điều kiện)
| Nhãn | Ô | Hàng dương | Cụm dương (ước theo khoảng cách 72h) | Đủ lực (≥30 hàng, ≥5 cụm) |
|---|---|---|---|---|
| n1 0,5% (đã có) | down 6h / 24h / up 6h / up 24h | 54 / 216 / 65 / 244 | 8 / 8 / 7 / 7 | có |
| **n2 0,5%** | down 6h | 42 | 6 | **có** |
| **n2 0,5%** | down 24h | 168 | 6 | **có** |
| **n2 0,5%** | up 6h | 42 | 6 | **có** |
| **n2 0,5%** | up 24h | 151 | 6 | **có** |
| n2 1% | down 6h / 24h | 30 / 120 | 3 | không |
| n2 1% | up 6h / 24h | 6 / 24 | 1 | không |
Ô 1h: không đủ lực ở mọi ngưỡng (14–15 hàng dương ở 1%), không chạy.
Bộ nạp dữ liệu đã thử với `R_n2_0.5pct_down` 24h (187.260 hàng, 1.264 dương) và `R_n2_0.5pct_up` 6h (196.807 hàng, 486 dương): chạy được.
**Kết luận:** chạy **4 ô**: `R_n2_0.5pct_{down,up}` × {6h, 24h}. Các ô n2 1% không đủ lực nên không chạy (số cụm đã rõ từ bảng trên).

## 3. Giờ máy
Độ nhạy ngưỡng (10/11) chạy đầy đủ S0+S1+S7 ở **≈ 2.400–2.500 giây/ô (≈ 41 phút)**; 12 ô ≈ 8 giờ. R2 = 4 ô ≈ **2,7 giờ** (cùng PC, cùng script `research/threshold_sensitivity/run_threshold_sensitivity.py`, không cần viết mã mới). Nếu thêm 2 ô n2 1% 24h cho đủ bộ: +1,4 giờ (không khuyến nghị).

## 4. Lệnh chạy (Minh, trên PC của run1, sau khi OK D-C)
```
python research\threshold_sensitivity\run_threshold_sensitivity.py --mode real --bases R_n2_0.5pct_down,R_n2_0.5pct_up --horizons 6,24 --out research\duration_sensitivity\out
python research\threshold_sensitivity\make_summary_threshold.py --out research\duration_sensitivity\out
```
Script kiểm hash mã run1 trước/sau; resumable theo ô.

## 5. Quy tắc diễn giải (đặt trước; giống PLAN_THRESHOLD_SENSITIVITY §4)
Phạm vi chính 5coin. Chỉ diễn giải ô đủ lực. Lấy `M2 vs M0_dir` từ `compare_oof`.
- **BỀN**: không ô đủ lực nào CONTRIBUTES ⇒ kết luận "M2 không hơn luật có hướng ở 5coin" không đổi khi đòi sự kiện kéo dài ≥ 2 giờ.
- **ĐỔI**: mọi ô đủ lực CONTRIBUTES. **HỖN HỢP**: còn lại, báo từng ô. **KHÔNG_ĐỦ_LỰC**: không ô nào đủ lực.
- Không chọn ô đẹp nhất; 4 ô là đa so sánh. Báo cạnh nhau với n1 0,5% (cùng ô, từ độ nhạy ngưỡng), chỉ so ΔM2−M0_dir (PR-AUC không so trực tiếp vì khác tỷ lệ dương).
Không được nói: "đã kiểm độ dài sự kiện" cho n = 4 giờ; "mô hình hơn" nếu không CONTRIBUTES ở 5coin đủ lực; dùng phạm vi `all` làm bằng chứng.

## 6. Hạn chế biết trước
Ở n2 các ô chỉ còn ≈ 6 cụm (đủ lực sát ngưỡng ≥ 5, MDE ≈ 0,12–0,14); kết quả "không CONTRIBUTES" khi MDE cỡ này nghĩa là "chưa chứng minh được", không phải "không có". Đếm cụm ở đây là ước lượng thô, số chính thức do pipeline tính.

## 7. Quyết định cần Minh (D-C)
Khuyến nghị **có**: 2,7 giờ máy, không cần mã mới, trả lời trực tiếp phần "độ dài sự kiện" của đề bài (nếu bỏ, phần này ghi "không làm"). Nếu không: ghi rõ trong báo cáo "độ dài sự kiện không kiểm tra".
