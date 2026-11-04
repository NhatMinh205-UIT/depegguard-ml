# DepegGuard — Báo cáo kỹ thuật ngắn: aggregate_oof, M0, M1 (2026-11-04)

**Dành cho:** NotebookLM / nhóm. **Tác giả:** Claude (triển khai và tự rà; Codex không còn khả dụng nên phần rà này KHÔNG độc lập).
**Trạng thái:** mọi số liệu dưới đây đến từ **dữ liệu GIẢ**. Chưa đọc XY thật, chưa train, chưa GOLD, chưa đổi allowlist. Không có con số nào ở đây là kết quả nghiên cứu.

## 1. Đã làm được gì
| Hạng mục | File | Vai trò |
|---|---|---|
| Gộp OOF + bootstrap theo cụm | `train_v2/metrics/aggregate.py` | `aggregate_oof` (bảng metric + CI95, 1000 lần), `compare_oof` (so ghép cặp, MDE, tam giác bằng chứng, `NO_LIFT_OVER_RULE`) |
| M0 luật cơ sở | `train_v2/classic/rule_model.py` | điểm = `|A_dev_signed|` (SPEC §4); không học; θ do runner chọn trên validation |
| M1 Logistic | `train_v2/classic/logit_model.py` | tiền xử lý chỉ từ train: cắt đuôi theo phân vị, điền trung bình, cột chỉ báo thiếu, chuẩn hoá |
| So sánh M0/M1/M2 | `scripts/run_synth_compare.py` | chạy ba mô hình cạnh nhau, in bảng theo SPEC §6D |
| Runner | `train_v2/common/runner.py` | mô hình `probabilistic=False` (M0) không bị Platt; θ vẫn tính trên validation |

Kiểm thử: **114 test đạt** (container và máy ảo PC). Thêm 5 "đột biến" cố ý làm hỏng code (rò rỉ thống kê từ validation, điền NaN bằng 0 thô, Platt cho luật, θ lấy trên test, thiếu = 0) trong bản sao; cả 5 đều làm test đỏ, bản gốc xanh.

## 2. Cam kết phương pháp luận và bằng chứng
| Cam kết | Cách bảo đảm trong code | Test |
|---|---|---|
| Ngưỡng cảnh báo chỉ từ validation, đóng băng khi test | `theta_from_val_negatives` trên hàng âm của validation, tie-safe; đổi nhãn test không đổi θ | `test_theta_does_not_depend_on_test_labels` |
| `θ_rule` = quét tối ưu Recall@FPR 1% | với điểm đơn điệu, ngưỡng nhỏ nhất thoả FPR≤1% là tối ưu; so với vét cạn mọi ngưỡng | `test_theta_equals_bruteforce_sweep` |
| Không rò rỉ khi chuẩn hoá (M1) | mọi thống kê (phân vị, trung bình, độ lệch chuẩn) chỉ từ train; phá nát val/test không đổi gì; điểm một hàng không phụ thuộc hàng khác | `test_stats_come_from_train_only`, `test_row_independence_no_batch_statistics`, ca tiêm lỗi `Leaky` |
| Không tự điền 0 cho dữ liệu thiếu | M1: NaN → trung bình train + cột `__isna`; M0: thiếu → điểm −1 (không bao giờ ≥ θ); cây giữ NaN | `test_nan_is_imputed_with_train_mean_not_raw_zero`, `test_missing_rows_never_alert` |
| Khoảng tin cậy theo cụm, không theo hàng | đơn vị bootstrap = cụm hệ thống 72h; khối nền 30 ngày là đơn vị riêng | `test_cluster_bootstrap_is_wider_than_row_bootstrap_under_cluster_effect` |
| Không tuyên bố hơn khi dưới MDE | `compare_oof` trả `INSUFFICIENT_POWER` nếu \|ΔPR-AUC\| < MDE(số cụm) | `test_compare_small_delta_is_insufficient_power_not_a_win` |
| Tiền đăng ký siêu tham số | M1: cắt đuôi [0,1; 99,9]%, C=1, L2, không class_weight; M2: 200 cây, không early stopping | hằng số `DEFAULT_CFG`; sẽ đóng băng vào `train_v2_config.json` |

## 3. Kết quả chạy thử (DỮ LIỆU GIẢ, LOEO, 24h, 27 fold, bootstrap theo cụm 200 lần cho bảng này; mặc định của hàm vẫn là 1000)
Chỉ để chứng minh đường ống chạy đúng, không diễn giải về stablecoin.
- M0 PR-AUC ≈ 0,06; M1 ≈ 0,34; M2 ≈ 0,35 (tỷ lệ dương trong OOF ≈ 0,015). M1 và M2 hơn M0 có ý nghĩa (tam giác 3/3, Δ ≈ 0,29 > MDE 0,077).
- **M2 không hơn M1** (Δ = 0,005, CI chứa 0 → `INSUFFICIENT_POWER`). Đúng kỳ vọng vì tín hiệu giả là tuyến tính; đây là phép thử rằng khung so sánh không bịa ra lợi thế cho mô hình phức tạp.
- Walk-forward: cảnh báo giả ≈ 7,1/tháng·coin tại FPR 1%, khớp lý thuyết 1% × 730,5 giờ ≈ 7,3 (kiểm tra chéo độc lập của công thức đếm).
- LOEO cho "cảnh báo giả/tháng" = n/a vì chỉ test vùng quanh sự kiện; con số này phải lấy từ walk-forward.

## 4. Giới hạn đã biết
1. Tự rà, không độc lập (nên nhờ một thành viên đọc `aggregate.py`, `rule_model.py`, `logit_model.py`).
2. PR-AUC gộp giữa các fold chưa chắc cùng thang (Platt theo fold). M0 không hiệu chỉnh, điểm thô được gộp thẳng.
3. Số mẫu dương rất ít (14/70/244 hàng ở 1h/6h/24h; 8 cụm hệ thống): nhiều ô sẽ ra `INSUFFICIENT_POWER`; đó là kết quả hợp lệ.
4. **M0 có thể bị bất lợi giả tạo**: (i) `abs` bắn cả khi giá lệch lên trong khi nhãn là chiều down; (ii) A giá của LUSD/FRAX chỉ phủ khoảng 12–16% nên điểm M0 thiếu ở phần lớn hàng, mà LUSD chiếm 8/16 onset. Nếu chỉ so với M0 nguyên bản, "lift over rule" có thể bị thổi phồng.

## 5. Điểm cần Minh quyết (trước khi chạy dữ liệu thật; chưa thấy kết quả thật nên đăng ký bây giờ vẫn hợp lệ)
- **D7 — M0 theo chiều:** giữ `abs` làm M0 chính (đúng chữ SPEC §4), và đăng ký thêm `M0-dir` = `−A_dev_signed` cho chiều down (`+` cho up) làm baseline phụ cạnh M0. Code đã có tuỳ chọn `transform`. *Khuyến nghị: đăng ký.*
- **D8 — M0 cùng cohort:** báo thêm kết quả mọi mô hình trên tập hàng mà `A_dev_signed` không thiếu, để so với M0 công bằng. *Khuyến nghị: đăng ký như độ nhạy.*
- **D9 — Mean-impute:** M1 dùng **trung bình đã cắt đuôi** (đúng SPEC §10 "mean impute"), thay cho trung vị tôi từng đề xuất trong phiên trước. Thay đổi nhỏ, theo văn bản SPEC đã duyệt.
- Vẫn chờ: nhóm B_flow/A_imb có duyệt không; thu hồi/tạo lại 2 khoá Alchemy; ký `GOLD_V1_APPROVED.md` (chỉ Minh).

## 6. Bước tiếp theo (đúng thứ tự đã chốt)
M2′ XGBoost → chạy đơn nguồn S1…S6/S_FULL (cột theo nhóm từ allowlist) → Early/Late Fusion → TCN/LSTM → GNN; song song: `train_v2_config.json`, `train_v2_manifest.json`, test `L5(v4.10 bỏ E_news) == L5(v4.7)`, walk-forward trong bảng chính. Chạy dữ liệu thật chỉ sau khi Minh ký GOLD, và chỉ một lần có chủ đích (SPEC §15).
