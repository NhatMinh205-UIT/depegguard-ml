# AGENTS.md — hướng dẫn cho trợ lý AI làm việc trong repo này

Repo: mã huấn luyện và đánh giá DepegGuard (cảnh báo sớm depeg stablecoin). Người dùng là sinh viên làm bài nghiên cứu; kết quả phải trung thực hơn là đẹp.

## Đọc trước khi viết bất cứ gì
1. `README.md` (mục 0: luật cứng).
2. `docs/TRAIN_V2_SPEC_PREREG_2026-11-02.md` — SPEC đã chốt trước khi thấy kết quả. Mọi lựa chọn (mô hình, metric, chia dữ liệu, ngưỡng) đã nằm ở đó. Không tự đưa ra lựa chọn khác.
3. `docs/SPEC_DECISIONS_2026-11-04.md` (bổ sung SPEC: cách chia fold, validation, tổng hợp OOF), `docs/TASK_SPLIT.md` và `README.md` của thư mục khối đang làm.
4. `train_v2/common/interfaces.py` — chữ ký giữa các khối. Không tự đổi.

## Luật cứng (vi phạm = kết quả nghiên cứu vô giá trị)
1. **Không chạy trên dữ liệu thật** (file XY v4.10) trừ khi người dùng xác nhận đã có `GOLD_V1_APPROVED.md` do Minh ký. Trước đó chỉ dùng dữ liệu giả (`train_v2/common/make_synth_xy.py`).
2. **Không tune theo test.** Mọi thứ cần fit (scaler, imputer, calibration, ngưỡng cảnh báo, siêu tham số) chỉ fit trên train hoặc validation của fold. Không "thử vài cấu hình rồi chọn cái tốt nhất trên test". Không tuyên bố tuning để tăng metric.
3. **Thiếu dữ liệu là `NaN`, không điền 0.**
4. **Không rò rỉ tương lai.** Dữ liệu tại thời điểm t chỉ dùng thông tin có sẵn ≤ t (kiểm cột `*_available_time`). Chia fold có purge 24h + embargo 24h; các hàng cùng cụm sự kiện nằm cùng một phía. Cửa sổ chuỗi không được chứa hàng sau t.
5. **Fold dưới 10 mẫu dương** → đánh dấu `INSUFFICIENT_POS`, không bỏ im lặng, không gộp lén.
6. **Không sửa** nhãn, dữ liệu, `vendor/` (mã đóng băng; có test SHA256), SPEC. Không sửa file ngoài thư mục khối được giao nếu chưa hỏi.
7. **Cột loại khỏi mô hình:** `A_cexdex_now_gap`, `A_cexdex_now_dev_abs`.
8. **Không đổi lựa chọn sau khi thấy kết quả.** Nếu kết quả xấu, báo cáo đúng như vậy. Không đổi nhãn, metric hay tập dữ liệu để cải thiện.
9. **Không bao giờ ghi khóa API, khóa ví, mật khẩu** vào code, test, README hay commit. Không commit dữ liệu, `outputs/`, trọng số mô hình, `.env`.
10. **Không nói quá dữ liệu.** Dữ liệu có rất ít sự kiện (xem SPEC §19; ~14 sự kiện từ 2021). Kết luận về nguồn tin tức, nhóm B/C/D và RQ3 chủ yếu là định tính. Dùng đúng thuật ngữ: `INSUFFICIENT_POWER` khi không đủ sức mạnh thống kê.
11. **Bất thường thì báo, đừng sửa lặng lẽ.** Test đỏ, số liệu lạ, SPEC mâu thuẫn: nói rõ với người dùng và ghi vào mô tả PR.

## Khi viết code
- Mỗi module có unit test trên dữ liệu giả, gồm ca PASS và ca **tiêm lỗi phải FAIL** (ví dụ cố tình cho test lọt vào fit; test phải đỏ). Mẫu: `tests/test_skeleton.py`.
- Đặt seed rõ ràng. Dùng `float32`; đọc theo cột trong allowlist, không đọc cả 448 cột. Không dựng sẵn tensor cửa sổ cho chuỗi.
- Môi trường: `pandas<3` (file đóng băng `eval_scoring.py` sai âm thầm với pandas 3). Đọc `vendor/eval_protocol_v1/SOURCE.md`.
- Chạy `pytest` và `python scripts/scan_secrets.py` trước khi đề xuất commit. Mỗi PR một khối việc, nhánh `feat/<khối>-<mô-tả>`; không push thẳng `main`.

## Khi không chắc
Hỏi người dùng. Với lựa chọn nghiên cứu (mô hình nào, metric nào, ngưỡng nào), đáp án nằm ở SPEC; nếu SPEC không nói thì đó là câu hỏi cho Minh, không phải chỗ để AI tự quyết.
