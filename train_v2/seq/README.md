# seq/ — Mô hình chuỗi (Thành viên 2)

SPEC §4A (M3), §6A. M3a TCN, M3b LSTM; M3c TFT chỉ nếu còn thời gian.

## Phạm vi
- `Dataset` cửa sổ **tạo tại chỗ theo chỉ số**, không dựng sẵn tensor (24 giờ × ~180 feature × 300k hàng ≈ 5 GB float32 trên PC 16 GB RAM).
- Seed cố định; early stopping bằng validation của fold; kế thừa `common.interfaces.Model`.

## Làm ngay được (dữ liệu giả)
1. `Dataset`: cửa sổ tại thời điểm t chỉ chứa hàng ≤ t. **Test rò rỉ**: đổi giá trị ở t+1 thì đầu ra tại t không đổi.
2. Test hình dạng/đầu ra, test tái lập (cùng seed → cùng kết quả), test NaN được xử lý đúng quy định SPEC (không điền 0).
3. Mô hình nhỏ chạy được trên GPU và CPU.

## Môi trường
Cần PyTorch build CUDA 12.8 (README gốc, mục 3). Kiểm `torch.cuda.is_available()`.
