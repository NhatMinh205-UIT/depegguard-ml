# metrics/ — Thư viện metric và thống kê (Thành viên 1)

SPEC §7, §7A, §8, §8A, §9. Hiện thực `evaluate(...)` đã khai báo trong `common/interfaces.py`.

## Cần có
- PR-AUC (chính), ROC-AUC, Recall@FPR 1% và 5%, số cảnh báo giả mỗi tháng.
- Lead time (median, p25, p75), event detection rate — dựa trên `eval_scoring` (`paths.load_eval_scoring()`), không viết lại logic đã đóng băng.
- Brier, ECE, reliability diagram.
- Cluster bootstrap 1.000 lần (theo cụm sự kiện, không theo hàng); bảng MDE; tam giác bằng chứng (a)(b)(c).
- Quét ngưỡng × duration (27 ô); chọn và đóng băng `θ_alert` chỉ trên train/validation.

## Làm ngay được (dữ liệu giả, đáp án biết trước)
1. Điểm hoàn hảo → PR-AUC = 1; điểm ngẫu nhiên → PR-AUC ≈ tỷ lệ dương; điểm đảo ngược → thấp.
2. Recall@FPR tính tay trên ví dụ nhỏ.
3. Lead time trên chuỗi dựng sẵn (cảnh báo trước onset đúng 5 giờ → lead time 5).
4. **Ca tiêm lỗi**: bootstrap theo hàng thay vì theo cụm phải cho khoảng tin cậy hẹp bất thường (test so sánh); fit ngưỡng trên test phải bị chặn.

## Lưu ý
`eval_scoring.cluster_events` sai với pandas ≥ 3; môi trường đã ghim `pandas<3`.
