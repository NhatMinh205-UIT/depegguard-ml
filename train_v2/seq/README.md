# seq/ — Mô hình chuỗi M3a TCN, M3b LSTM (SPEC §4A, §6A)

Trạng thái: **đã hiện thực, mới chạy trên dữ liệu GIẢ**. M3c (TFT/hybrid) KHÔNG làm => `SKIPPED_INSUFFICIENT_POWER` (D13, chờ Minh).

## Thiết kế
- `windows.py`: `CellContext` lập lưới (coin × giờ) -> vị trí hàng; `window_pos(pos, T)` trả cửa sổ T giờ gần nhất của CÙNG coin (cũ -> mới, `-1` = giờ vắng).
  Cửa sổ tạo tại chỗ theo chỉ số, không dựng sẵn tensor. T ≤ 24 (embargo 24h) nên cửa sổ của mẫu train không chạm vùng test; `windows_clear_of` kiểm trên fold thật.
- `sequence_models.py`: `TCNModel` (conv nhân quả giãn nở, residual), `LSTMModel`; điểm = logit ở bước cuối.
  Tiền xử lý = đúng M1 (D9) fit chỉ trên train (cắt đuôi, chuẩn hoá, thiếu => trung bình train + `__isna`), thêm kênh "giờ vắng". Không điền 0 vào dữ liệu thô.
- Huấn luyện: **epoch cố định, KHÔNG early stopping, validation bị bỏ qua khi fit** (nhất quán D2; D13). AdamW, BCEWithLogits + pos_weight = clip(sqrt(neg/pos), 1, 30).
  Platt hiệu chỉnh trên validation do runner làm. Seed cố định; CPU tất định, GPU không bảo đảm bit-exact.
- `needs_context=True`: `run_folds` truyền `cfg["__context"]` (đặc trưng mọi hàng của cell, không có nhãn); cần `cell.index` là RangeIndex.

## Test (`tests/`)
`test_windows.py` (numpy thuần): cửa sổ chỉ ≤ t, cùng coin, thứ tự, hàng trùng, vùng test. `test_sequence_models.py` (cần torch): hình dạng, tất định,
**đổi đặc trưng ở t+1 không đổi điểm tại t**, đối chứng đổi t-1 thì đổi, NaN, validation bị bỏ qua, epoch cố định, LOEO > 3× prevalence và nhãn xáo trộn tụt (đánh dấu `slow`).

## Môi trường
Cần PyTorch (README gốc, mục 3; build CUDA 12.8 cho RTX 50). `torch` chưa nằm trong `requirements.txt`; test dùng `importorskip` nên bị bỏ qua khi chưa cài.
