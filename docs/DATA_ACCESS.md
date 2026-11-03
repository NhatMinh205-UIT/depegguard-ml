# Lấy dữ liệu

## Hiện tại (trước GOLD)
Không có dữ liệu thật để dùng. Viết code và test trên dữ liệu giả `train_v2/common/make_synth_xy.py` (Minh soạn; cùng schema, vài nghìn hàng, có vài cụm sự kiện).

## Sau khi có Codex PASS + FINAL SPEC + `GOLD_V1_APPROVED.md`
Minh đăng lên Google Drive thư mục chia sẻ (chỉ thành viên nhóm) gồm:

| Tệp | Mục đích |
|---|---|
| `xy_1h_candidate_v4_10_news_v1_2.parquet` (112.626.351 byte) | bảng X/y đã đóng băng |
| `SHA256SUMS.txt`, `qa_report.json`, `build_manifest.json` | đối chiếu |
| `feature_allowlist.json`, `train_v2_config.json` (FINAL) | cột được dùng và cấu hình |

Các bước:

1. Tải tệp vào `depegguard_ml/data/`.
2. Chạy `python scripts/check_env.py --hash`. Phải in `SHA256 KHỚP XY v4.10`.
   (SHA256 đầy đủ: `6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396`.)
3. Không khớp: dừng, báo Minh. Không dùng file lệch hash.

## Quy tắc
- Chỉ đọc. Không ghi đè, không "làm sạch" file dữ liệu.
- Đọc theo cột trong allowlist, ép `float32`, không đọc cả 448 cột (tiết kiệm RAM).
- Dữ liệu và kết quả nặng không đưa lên GitHub, không gửi ngoài nhóm.
- Kết quả nặng (OOF, mô hình) đặt trong `outputs/` rồi tải lên thư mục Drive của nhóm theo tên khối.
