# Quyết định allowlist — 2026-11-04

Minh giao quyền quyết 4 điểm còn mở cho Claude (04/11/2026). Quyết định chỉ dựa trên **schema và tài liệu QA đã có**, không đọc dữ liệu thật, không dựa vào metric. Minh/Codex có thể đảo trước khi ký GOLD. Hiện thực: `train_v2/common/allowlist_decisions.py`; sinh file: `python scripts/make_allowlist_draft.py --final` → `configs/feature_allowlist.json` (status `FINAL`, `codex_check: PENDING`). Đọc XY thật vẫn bị khóa bởi `GOLD_V1_APPROVED.md`.

| # | Điểm | Quyết định | Lý do |
|---|---|---|---|
| 1 | `B_supply_chg_zscore_30d` vs `_v2` | Giữ `_v2`, loại bản cũ | Chính sách 2026-10-25 (verification PASS): z-score cũ nổ (58–70 hàng \|z\|>1000), `_v2` bằng 0 hàng nổ. Đây là chính sách đã có, không phải quyết định mới. |
| 2 | `A_dev_signed` vs `_v5` | Giữ `A_dev_signed_v5` (+ cờ missing), loại bản cũ | `_v5` tính từ giá V5 (CEX+DEX), cùng nguồn giá với nhãn V5; bản cũ lệch ở 11.908 dòng (> 1e-4). Giá phải trả: `_v5` mở rộng cohort (7.166 dòng `main_eligible` có `_v5` mà bản cũ null) → báo cáo phải ghi số dòng tăng thêm. |
| 3 | `A_dev_abs` vs `_v5` | Như trên | Như trên. |
| 4 | 11 cột tuổi/độ cũ | Giữ 3: `D_oracle_age_min`, `D_reserve_age_days_continuity`, `D_reserve_age_days_strict`. Loại 8 cột còn lại. | Giữ khi độ cũ là tín hiệu giao thức đã được QA ghi nhận (oracle là "tín hiệu nhịp chậm — giữ tuổi như feature tường minh"; attestation age nằm sẵn trong model_feature_policy). Loại độ trễ thu thập / hàm của đồng hồ: `C_aave_obs_age_h`, `C_maker_age_h`, `C_liq_obs_age_h`, `C_frax_obs_age_h`, `C_frax_tcr_stale_h`, `A_cexdex_age_h`, `E_fred_age_vix_h`, `E_fred_age_rates_h` (FRED hàng ngày ⇒ tuổi là hàm xác định của giờ trong ngày, không mang thông tin kinh tế, và là lối tắt "nhận ra giai đoạn dữ liệu" làm méo so sánh nguồn ở RQ2). |

## Phát hiện thêm khi làm
Bản nháp đầu **bỏ sót** 4 cột mà chính sách 2026-10-25 đã loại: `A_dev_roll_signed_zscore_1h`, `A_dev_roll_abs_zscore_1h` (nổ tới 2.88e8), `B_curve_delta_balance_1h` (bản tuyệt đối, đã có `_rel_model_safe`), và `B_supply_chg_zscore_30d`. Đã thêm vào `POLICY_EXCLUDED` (kèm cờ `_missing` của chúng) và có test.

## Kết quả trên schema XY v4.10 (256 cột ứng viên)
164 feature + 14 cờ thiếu; loại 78 cột; 0 mục chờ quyết.

## Điều chưa làm / rủi ro còn lại
- Chưa đối chiếu `in_allowlist` trong `build_manifest.json` ở laptop (cần Minh gửi). Nếu manifest khác quyết định này ở cột nào thì dùng manifest làm bằng chứng và sửa `allowlist_decisions.py`.
- Chưa quét "cột nổ" cho các nhóm mới (A_imb, B_flow, C_liq/frax, E_fred, E_news) vì cần đọc dữ liệu. Mô hình tuyến tính/sâu sẽ dùng chuẩn hóa fit-on-train kèm cắt đuôi theo phân vị train; mô hình cây không bị ảnh hưởng.
- Độ nhạy (tiền đăng ký, không dùng để chọn mô hình): một dòng chạy LightGBM với 3 cột tuổi bị bỏ, để thấy kết quả phụ thuộc vào chúng đến đâu.
- Codex kiểm cùng FINAL SPEC.
