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

## Đã làm: `aggregate.py` (bước 1, 2026-11-04)
- `aggregate_oof(oof, events, horizon_h, n_boot=1000, seed=..., probabilistic=True, exclude_lusd_only_clusters=False)`
  gộp OOF của mọi fold -> bảng metric + khoảng tin cậy 95% bootstrap **theo cụm** (đơn vị = cụm hệ thống 72h; hàng nền 30 ngày là đơn vị riêng).
  Trả `metrics`, `per_fold`, `flags`, `meta`, `reliability`.
- `compare_oof(a, b, events, horizon_h, ..., reference_is_rule=False)`: so sánh ghép cặp (cùng hàng, cùng cụm bootstrap), Δ + CI, MDE, tam giác bằng chứng (a)(b)(c), `NO_LIFT_OVER_RULE` khi tham chiếu là luật M0.
- Ngưỡng chỉ lấy từ cột `theta`/`theta5` do runner tính trên validation; không có hàm nào fit ngưỡng trên test. Hàng không có θ bị báo trong `flags.n_rows_without_theta`, không điền.
- Cờ trung thực: `INSUFFICIENT_POS_FOLDS` (fold <10 hàng dương vẫn nằm trong OOF gộp, D3), `power_status` (<30 hàng dương hoặc <5 cụm dương -> INSUFFICIENT_POWER), `scale_note` (PR-AUC gộp giữa các fold chưa chắc cùng thang vì hiệu chỉnh theo fold).
- Cảnh báo giả/tháng chỉ có nghĩa với walk-forward (D4): LOEO chỉ test vùng sự kiện nên cột này là NaN và có ghi chú.
- Quy ước đo (cố định, không chỉnh sau khi thấy kết quả): cảnh báo = `score >= θ`; lead time = giờ từ cảnh báo sớm nhất trong 24h trước onset (cảnh báo sau onset không có lead); vùng sự kiện = ±7 ngày quanh onset.
- Test: `metrics/tests/test_aggregate.py` (23 test): điểm hoàn hảo/ngẫu nhiên/đảo ngược, Recall/precision tính tay, lead time dựng sẵn, bootstrap theo cụm rộng hơn theo hàng (tiêm lỗi), tái lập theo seed, MDE theo bảng SPEC, loại cụm chỉ-LUSD, đầu vào hỏng bị chặn, so sánh ghép cặp, chạy trọn với LightGBM OOF giả.
