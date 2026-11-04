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
