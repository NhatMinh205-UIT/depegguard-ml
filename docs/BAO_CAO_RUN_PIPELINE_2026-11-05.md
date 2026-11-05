# Báo cáo: pipeline chạy huấn luyện thật TRAIN_V2 (DepegGuard) — 2026-11-05

Dự án: cảnh báo sớm mất neo (depeg) của stablecoin ở các horizon 1h/6h/24h, phục vụ RQ1/RQ2/RQ3 của Bài tập 10 (UIT).
Người thực hiện: Claude (vai trò triển khai và tự rà soát). Codex cross-check bị bỏ qua, nên việc rà soát này KHÔNG độc lập.
Tuân thủ SPEC TRAIN r2 (`TRAIN_V2_SPEC_PREREG_2026-11-02`) và các quyết định D1–D14. Dữ liệu X/y v4.10 (7 đồng, 164 đặc trưng + 14 cờ `_missing`) giữ nguyên.

## 1. Mục đích
Có một chương trình duy nhất chạy toàn bộ thí nghiệm theo đúng trình tự đã đăng ký trước (pre-registration), sao cho không thể lỡ tay đổi cấu hình, bỏ qua bước hay chạy lại sau khi đã thấy kết quả (SPEC §15).

## 2. Thành phần
- `scripts/run_train_v2.py`: dòng lệnh.
- `train_v2/pipeline/stages.py`: định nghĩa 8 giai đoạn và danh sách mô hình.
- `train_v2/pipeline/driver.py`: kiểm tra điều kiện, nạp ô dữ liệu, chạy giai đoạn, ghi kết quả.

Tám giai đoạn, chạy lần lượt:
- S0_rule: luật cơ sở M0 (và biến thể theo hướng).
- S1_baselines: M0, M1 Logistic, M2 LightGBM, M2p XGBoost.
- S2_single_source: từng nguồn dữ liệu riêng lẻ.
- S3_logo_ladder: bỏ từng nhóm đặc trưng (LOGO) và thang bổ sung (ladder).
- S4_fusion: Early Fusion M4a, Late Fusion M4b.
- S5_sequence: TCN M3a, LSTM M3b (cửa sổ 24h, số epoch cố định, không early stopping).
- S6_graph: GraphSAGE M5a, GAT M5b, XGBoost theo từng đồng M5x, biến thể chỉ cạnh trực tiếp.
- S7_generalization: so sánh các kiểu chia dữ liệu (LOEO theo cụm hệ thống, LOSO, walk-forward).

Phạm vi: 6 ô chính = 2 nhãn (R_n1_1pct_down, R_n1_1pct_up) × 3 horizon (1h, 6h, 24h).

## 3. Ràng buộc được thực thi bằng mã
- Giai đoạn k chỉ chạy khi giai đoạn k-1 đã có STAGE_DONE.json trong cùng lần chạy (run-id).
- Giai đoạn đã xong không chạy lại hay ghi đè. Muốn thử khác phải dùng run-id mới và ghi nhãn exploratory.
- Hash mã nguồn hoặc hash cấu hình đổi giữa các giai đoạn của một lần chạy: từ chối.
- Chế độ thật chỉ chạy khi: (a) có `data/GOLD_V1_APPROVED.md` chứa đúng SHA256 của XY v4.10 (do Minh ký, Claude không tạo); (b) cấu hình khớp mã và không còn quyết định mở; (c) manifest được lập sau GOLD với `--env` và khớp trạng thái hiện tại.
- Chế độ thật cấm rút gọn: không có `--quick`, `--n-boot`, `--days`, `--horizons`, và không có `--stage all`.
- Có thể ngắt giữa chừng: mỗi ô có CELL_DONE.json, chạy lại cùng lệnh sẽ bỏ qua ô đã xong. STAGE_DONE chỉ được ghi khi đủ 6 ô.
- Mỗi giai đoạn ghi: CSV theo ô và CSV tổng, OOF dạng parquet, `report.md`, STAGE_DONE.json (sha256 từng CSV, thời gian chạy, phiên bản torch/CUDA).

## 4. Kết quả kiểm tra (chỉ dữ liệu GIẢ)
- Test tự động: 24 test nhanh qua (pipeline + cấu hình/manifest).
- Chạy đầu-cuối trên dữ liệu giả (chế độ rút gọn, horizon 24h, 2 ô): cả 8 giai đoạn hoàn thành, không có dòng lỗi, mọi trạng thái OK.
- Thời gian (rút gọn, CPU 2 nhân): S0 29 giây, S1 124 giây, S2 463 giây, S3 622 giây, S4 338 giây, S5 179 giây, S6 228 giây, S7 44 giây. Chế độ thật (3 horizon, bootstrap 1000, epoch đầy đủ) sẽ lâu hơn nhiều; S5–S6 nên chạy trên máy có GPU.
- Kết quả trên dữ liệu giả KHÔNG có ý nghĩa nghiên cứu. Không được dùng để rút kết luận.
- Kiểm tra cổng: nhảy bước, chạy lại, đổi mã giữa chừng, chạy thật khi thiếu GOLD, và dùng `--quick` ở chế độ thật đều bị từ chối đúng như thiết kế.

## 5. Sự cố ghi nhận
Giai đoạn S5 chết hai lần trong môi trường container với lỗi `Intel oneMKL FATAL ERROR: Cannot load libtorch_cpu.so`, khi torch được nạp muộn sau khoảng 25 phút chạy. Nạp torch trước khi chạy thì hết lỗi. Nguyên nhân chưa được chứng minh nên chưa sửa mã; lỗi chưa từng thấy trên máy của Minh. Nếu xuất hiện trên máy thật, cần điều tra riêng.

## 6. Chưa làm
- Ô độ nhạy (ngưỡng 0.5%, 3%, theo duration, SPEC §7A).
- Chia ngẫu nhiên (random split) để so sánh.
- SHAP và permutation importance.
- RQ3-E3 (event study) và RQ3-E5.
- Ảnh reliability.
- Bước tổng hợp cuối theo SPEC §16.
- Test L5(v4.10 bỏ E_news) == L5(v4.7) và độ nhạy theo độ phủ tin tức.
- Các cạnh đồ thị (verified=False) chưa được kiểm với XY thật.
- Chưa chạy dữ liệu thật; chưa có số liệu nghiên cứu nào.

## 7. Các bước tiếp theo (của Minh)
1. Giải nén bản cập nhật vào gốc repo `E:\BlockChains\depegguard-ml` (đã xong và đã kiểm khớp từng file), xóa thư mục thừa `_to_delete_pipeline_update`.
2. Chạy `python -m pytest -m "not slow"`, kỳ vọng toàn bộ qua.
3. Quét secret (`scripts/scan_secrets.py`), commit, push.
4. Ký GOLD: tạo `data/GOLD_V1_APPROVED.md` chứa SHA256 của XY v4.10 (`6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396`) — chỉ khi chắc đây là bộ dữ liệu cuối.
5. Lập manifest: `python scripts/make_train_v2_manifest.py --write --env`. Sau bước này không sửa mã nữa; sửa mã nghĩa là lập lại manifest và mở lần chạy mới.
6. Chạy thật từng giai đoạn: `python scripts/run_train_v2.py --mode real --stage S0_rule --run-id run1`; đọc `report.md` rồi mới chạy giai đoạn kế.
7. Việc dọn dẹp riêng: thu hồi và tạo lại hai khóa Alchemy; xóa hai file tạm `_claude_tmp_schema_v4_10.json` và `_claude_tmp_policy_v4_2.json`.
