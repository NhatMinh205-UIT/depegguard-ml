# DepegGuard — Báo cáo kỹ thuật ngắn: M2′ XGBoost và chạy đơn nguồn (2026-11-04)

**Dành cho:** NotebookLM / nhóm. **Nối tiếp:** `BAO_CAO_M0_M1_AGGREGATE_2026-11-04.md`. **Tác giả:** Claude (triển khai và tự rà; không độc lập).
**Trạng thái:** mọi số liệu đến từ **dữ liệu GIẢ**. Chưa đọc XY thật, chưa train thật, chưa GOLD, chưa đổi allowlist. Không có con số nào là kết quả nghiên cứu.

## 1. Đã làm được gì
| Hạng mục | File | Vai trò |
|---|---|---|
| M2′ XGBoost | `train_v2/classic/xgb_model.py` | cùng nguyên tắc với M2: 200 cây cố định, không early stopping, NaN giữ nguyên, depth 4 ≈ 16 lá; kiểm tra kết luận không phụ thuộc thư viện cây |
| Nhóm nguồn và tập cột | `train_v2/common/groups.py` | map cột → A/B/C/D/E_macro/E_news từ allowlist FINAL; tập S1…S6/S_FULL, FULL_MINUS_X (LOGO), bậc L1…L6; cohort theo coin; thu hẹp fold |
| Chạy một tập cột | `train_v2/common/experiments.py` | cùng fold, cùng seed, cùng mô hình; trả `BLOCKED_*` thay vì bỏ im lặng |
| Script đơn nguồn | `scripts/run_synth_single_source.py` | S1…S6 + S_FULL, hai cohort `own`/`common`, nhiều horizon, heatmap nguồn × horizon |
| Script so sánh | `scripts/run_synth_compare.py` | thêm M2′ và so sánh M2′ vs M2 (độ bền) |

Kiểm tra trên **allowlist thật (chỉ tên cột)**: 178 cột (164 feature + 14 cờ thiếu) đều rơi đúng một nhóm SPEC: A 50, B 38, C 38, D 9, E_macro 22, E_news 21. Đồng nhất thức SPEC được test: `L5 ≡ FULL bỏ E_news`; S1…S6 đôi một rời nhau và hợp lại bằng S_FULL.

## 2. Cam kết phương pháp luận và bằng chứng
| Cam kết | Cách bảo đảm | Test |
|---|---|---|
| NaN không bị điền 0 (cây) | dự đoán cho NaN khác dự đoán cho x = 0 khi thiếu mang tín hiệu; đột biến "điền 0" làm test đỏ | `test_nan_is_a_value_not_zero` |
| Không early stopping/không dùng validation để học | phá nát validation không đổi dự đoán; đủ 60/60 cây | `test_val_is_ignored_and_no_early_stopping` |
| Mỗi nguồn chỉ thấy cột của nguồn đó | mô hình "gián điệp" ghi lại cột lúc fit | `test_model_sees_only_the_requested_columns` |
| Nhiễu thuần không thắng nguồn có tín hiệu | S1 ≫ nhiễu ≈ tỷ lệ dương | `test_signal_source_beats_pure_noise` |
| Giữ thiết kế fold khi thu hẹp coin | chỉ thu hẹp chỉ số; đếm lại meta; `validate_folds` vẫn sạch | `test_restrict_folds_keeps_design_and_validates` |
| Cohort theo SPEC §19.1 | coin có đúng 0% dữ liệu của nguồn bị loại (S3 không chạy cho UST, S4 chỉ USDC/USDT) | `test_eligible_coins_follow_spec_zero_percent_rule` |
| Cụm hệ thống không đổi giữa các nguồn | `events` luôn là toàn bộ onset | `test_cohort_run_uses_only_eligible_coins_and_full_events` |

## 3. Chạy thử (DỮ LIỆU GIẢ, LOEO, 24h, M2, bootstrap theo cụm 30 lần cho bảng nhanh)
Chỉ chứng minh đường ống chạy đúng; không diễn giải về stablecoin.
- Dữ liệu giả chỉ cài tín hiệu vào nhóm A (mạnh) và B (yếu); C, D, E là nhiễu. Kết quả đúng như vậy: PR-AUC S1 ≈ 0,32; S2 ≈ 0,04; S3–S6 ≈ 0,015 (bằng tỷ lệ dương); S_FULL ≈ 0,34.
- Cohort `own` và `common` cho cùng thứ tự nguồn, nhưng mẫu `common` chỉ còn 2 coin (USDC, USDT) nên khoảng tin cậy rộng hơn.
- Đây là phép thử "kênh đúng": nếu một nguồn không có tín hiệu thì khung đánh giá không được bịa ra tín hiệu cho nó.

## 4. Giới hạn đã biết
1. Tự rà, không độc lập.
2. Lọc tin chưa có: S6 và phép so sánh L6−L5 cần `E_news_coverage_status = OK` (SPEC §5E). Loader chưa đưa cột này ra. **Việc phải làm trước khi chạy thật.**
3. Cohort `own` làm các nguồn có tập hàng khác nhau, nên so sánh giữa nguồn chỉ công bằng trên `common`; báo cả hai.
4. B_flow (25 cột) và A_imb (16 cột) đang nằm trong allowlist nhưng manifest cũ ghi "cần Minh duyệt riêng": nếu không duyệt, S1 và S2 phải chạy lại sau khi bỏ chúng.
5. Cùng các giới hạn về thang PR-AUC gộp và số mẫu dương ít đã nêu ở báo cáo trước.
6. Môi trường: container dùng xgboost 3.4.1, máy ảo PC 3.2.0; máy Windows của Minh cần `xgboost>=2.0` (đã có trong `requirements.txt`). Chưa ghim phiên bản; kết quả thật phải kèm phiên bản trong manifest.

## 5. Cần Minh quyết (chưa có kết quả thật nên đăng ký bây giờ vẫn hợp lệ)
- **D7, D8, D9:** như báo cáo trước (M0 theo chiều, M0 cùng cohort, mean-impute theo SPEC §10).
- **D10 — cohort đơn nguồn:** báo cả `own` (đúng §19.1) và `common`. *Khuyến nghị: báo cả hai, kết luận so sánh dựa trên `common`.*
- **D11 — B_flow/A_imb:** duyệt hay không.

## 6. Bước tiếp theo
Early Fusion (M4a) và Late Fusion (M4b); LOGO và ladder chạy bằng chính `experiments.py`; lọc tin (`E_news_coverage_status`) trong loader; `train_v2_config.json` + `train_v2_manifest.json`; test `L5(v4.10 bỏ E_news) == L5(v4.7)`. Sau đó TCN/LSTM và GNN. Chạy dữ liệu thật chỉ sau khi Minh ký GOLD, một lần có chủ đích.
