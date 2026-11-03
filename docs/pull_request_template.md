## Khối việc
<!-- ví dụ: metrics/ — PR-AUC + Recall@FPR (SPEC §7) -->

## Mục SPEC liên quan
<!-- §... -->

## Checklist (bắt buộc)
- [ ] `pytest` chạy xanh trên máy mình, có ca PASS và ca tiêm lỗi phải FAIL
- [ ] Chỉ dùng dữ liệu giả (`make_synth_xy`) — chưa chạy trên dữ liệu thật
- [ ] Không commit dữ liệu, kết quả nặng, khóa API/khóa ví (`python scripts/scan_secrets.py` sạch)
- [ ] Không điều chỉnh gì dựa trên test; scaler/imputer/ngưỡng chỉ fit trên train (SPEC §8A, §13)
- [ ] Thiếu dữ liệu để null, không điền 0 (SPEC §10)
- [ ] Không đổi lựa chọn đã ghi trong SPEC; nếu thấy SPEC có vấn đề thì ghi vào mô tả PR để Minh quyết
- [ ] Đặt seed rõ ràng, không dùng `random` không seed

## Ghi chú / bất thường phát hiện
<!-- Lỗi hay bất thường: ghi ở đây, không sửa lặng lẽ -->
