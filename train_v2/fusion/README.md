# fusion/ — Fusion + RQ2 (Minh)

SPEC §6. Đã hiện thực (dữ liệu giả, có test): `early_fusion.py` (M4a), `late_fusion.py` (M4b).

## M4a Early Fusion — `EarlyFusionModel`
LightGBM (siêu tham số của M2) trên MỌI cột + một cột chỉ báo `EF_has_<nhóm>` cho mỗi nhóm = 1 nếu hàng đó có ≥ 1 feature
(không tính cờ `_missing`) khác NaN. Chỉ tính từ chính hàng đó → không rò rỉ. Không điền 0; NaN để nguyên cho cây.

## M4b Late Fusion — `LateFusionModel` (stacking trên OOF)
Trong một fold ngoài (chỉ hàng train):
1. Mỗi nhóm một LightGBM nền, chỉ trên cột của nhóm, chỉ trên hàng mà nhóm CÓ MẶT. Nhóm < 5 hàng dương → bỏ (`skipped_`).
2. Điểm OOF: 4 khối thời gian liền kề; mỗi khối được chấm bởi mô hình huấn luyện ngoài vùng [lo−48h, hi+24h] (purge 24h + embargo 24h).
3. Meta = Logistic (M1) trên logit(điểm OOF). Nhóm thiếu ở hàng → NaN → M1 điền trung bình train + cột `__isna` (**D12, chờ Minh duyệt**).
4. Dự đoán val/test: mô hình nền huấn luyện trên toàn bộ train. Val/test không bao giờ dùng để fit. Platt/θ do `runner` làm trên validation.
`needs_meta = True`: runner truyền `cfg["__meta_train"]` (coin, event_ts, onset_ts của hàng TRAIN) — không bao giờ của val/test.
Chẩn đoán: `meta_weights()` (hệ số meta theo nhóm), `skipped_`, `oof_scores_`, `inner_log_`, `degenerate_` (không nhóm nào học được → trả tần suất dương của train).

## Test (`tests/test_fusion.py`, 21 test)
Ngữ nghĩa chỉ báo; khối trong đúng purge/embargo; **điểm OOF của một khối không đổi khi hoán vị nhãn của chính khối**; stacking trong-mẫu làm nhóm nhiễu
trông có tín hiệu còn OOF thì không; nhóm tín hiệu có trọng số meta > 3× nhóm nhiễu; nhóm thiếu/bị bỏ/toàn bộ bị bỏ; runner truyền meta đúng và chỉ cho mô hình cần;
LOEO đầu-cuối PR-AUC > 4× tỷ lệ dương; đổi feature của hàng test không đổi θ/Platt.

## So sánh L5 vs L6
Dùng `common/ablation.py` (`run_ladder`): chỉ trên hàng `E_news_coverage_status == OK`.

## Chưa làm
Trọng số meta trên dữ liệu thật; so sánh M4a vs M4b vs M2 trên dữ liệu thật (sau GOLD).
