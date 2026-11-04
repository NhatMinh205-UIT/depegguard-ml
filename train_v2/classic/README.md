# classic/ — Mô hình cổ điển + RQ1 (Minh)

SPEC §4, §4A, §5A–5E.

## Phạm vi
- M0 rule, M1 Logistic, M2 LightGBM, M2′ XGBoost, đều kế thừa `common.interfaces.Model`.
- Đơn nguồn S1–S6 và S_FULL; leave-one-group-out (LOGO); ladder L0–L6; so sánh theo loại stablecoin.

## Làm ngay được (dữ liệu giả)
1. Lớp `Model` cho M1 (impute + scale chỉ fit trên train; NaN không điền 0 mà dùng imputer + cờ thiếu theo SPEC).
2. M2/M2′ với seed cố định, early stopping bằng validation của fold.
3. Test: mô hình học được tín hiệu giả có đáp án (AUC cao trên bảng giả có tín hiệu), AUC ≈ 0,5 khi nhãn xáo ngẫu nhiên, và **ca tiêm lỗi**: đưa test vào fit thì test rò rỉ phải FAIL.

## Thứ tự (SPEC §4A, không nhảy bậc)
M0 → M1 → M2 → M2′; mỗi bậc xong thì Codex kiểm rồi mới sang bậc sau.


## Đã có
- `lgbm_model.py`: M2 LightGBM (số cây cố định, NaN giữ nguyên, không early stopping trên val). Test: `tests/test_lgbm_pipeline.py` (tín hiệu thật >> nhãn xáo trộn). Chạy: `python scripts/run_synth_smoke.py`.
- Còn thiếu: M0 rule baseline, M1 Logistic (cần chuẩn hóa fit-on-train + cắt đuôi), M2′ XGBoost, M3–M5.

## Đã làm: M0 và M1 (2026-11-04)
- `rule_model.py` (M0): điểm = `|A_dev_signed|`, không học, `probabilistic=False` (runner không Platt; aggregate bỏ Brier/ECE). Thiếu => điểm −1 (không bao giờ bắn).
- `logit_model.py` (M1): chỉ thống kê từ train — cắt đuôi [0,1; 99,9]%, điền trung bình đã cắt + cột `__isna`, chuẩn hoá; cột nhị phân giữ nguyên; cột hằng bị bỏ và ghi trong `dropped_`; `coef_table()` để đọc hệ số.
- Test: `test_rule_model.py`, `test_logit_model.py` (gồm ca tiêm lỗi rò rỉ), `test_compare_script.py`.
- Chạy cạnh nhau trên dữ liệu giả: `python scripts/run_synth_compare.py` (xem `docs/BAO_CAO_M0_M1_AGGREGATE_2026-11-04.md`).

## Đã làm: M2′ XGBoost (2026-11-04)
- `xgb_model.py`: 200 cây cố định, depth 4 (≈ dung lượng M2), subsample/colsample 0.8, L2 = 1; không early stopping, NaN giữ nguyên. Không chỉnh để khớp hay vượt M2.
- Test: `test_xgb_model.py` (NaN ≠ 0, validation bị bỏ qua, tái lập, gần M2, nhãn xáo trộn tụt về ngẫu nhiên).
