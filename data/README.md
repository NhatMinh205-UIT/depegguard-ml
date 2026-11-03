# data/ — KHÔNG commit gì ở đây (trừ file này và .gitkeep)

Chép dữ liệu tải từ Google Drive vào thư mục này (xem `docs/DATA_ACCESS.md`). `.gitignore` chặn toàn bộ
phần còn lại, kể cả `*.parquet`.

Dữ liệu thật CHỈ được dùng để train sau khi có `GOLD_V1_APPROVED.md` do Minh ký. Trước đó chỉ dùng
dữ liệu giả (`train_v2/common/make_synth_xy.py`, Minh soạn).
