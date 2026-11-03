# fusion/ — Fusion + RQ2 (Minh)

SPEC §6.

## Phạm vi
- M4a early fusion (ghép feature các nhóm), M4b late fusion (stacking trên OOF của mô hình theo nhóm).
- Calibration (fit trên validation của fold); so sánh L5 với L6 **chỉ trên hàng `E_news_coverage_status == OK`**.

## Làm ngay được (dữ liệu giả)
1. Khung stacking đúng quy tắc OOF: meta-learner chỉ thấy dự đoán out-of-fold, không thấy test.
2. Test rò rỉ: đổi nhãn test thì đầu ra train không đổi.
3. Test calibration: hiệu chỉnh fit trên val không đổi khi test thay đổi.

## Phụ thuộc
`common/` (folds, interface) và `classic/` (mô hình thành phần).
