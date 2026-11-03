# explain/ — Giải thích mô hình (Thành viên 2)

SPEC §5C, §11.

## Phạm vi
- SHAP cho M2 (LightGBM): theo hàng và **gộp theo nhóm A–E**.
- Permutation importance theo **khối 24 giờ** (xáo cả khối thời gian, không xáo hàng lẻ vì sẽ phá cấu trúc chuỗi).

## Làm ngay được (dữ liệu giả)
1. Bảng giả có một feature quyết định nhãn → SHAP và permutation phải xếp feature đó đầu.
2. Gộp nhóm: tổng |SHAP| theo nhóm khớp tổng thành phần.
3. **Ca tiêm lỗi**: permutation xáo hàng lẻ trên chuỗi tự tương quan cho kết quả khác với xáo khối; test ghi nhận khác biệt.

## Phụ thuộc
Mô hình M2 từ `classic/` (làm sau); trước đó dùng mô hình LightGBM tạm trên dữ liệu giả.
