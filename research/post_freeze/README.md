# research/post_freeze/ — HẬU KIỂM MỞ RỘNG SAU ĐÓNG BĂNG

Kế hoạch và quy tắc: `docs/PLAN_POST_FREEZE_2026-11-14.md`. Khai báo họ cạnh không dùng: `docs/EDGE_KINDS_EXCLUDED_2026-11-14.md`.
Mọi đầu ra mang nhãn "Post-freeze Exploratory / Sensitivity Check". Chỉ đọc XY v4.10 và run1. Đừng đặt `.py` mới trong `train_v2/` hoặc `scripts/`.

| Thư mục | Việc | Cần torch/GPU | Lệnh (PowerShell, tại gốc repo) |
|---|---|---|---|
| `wf_false_alarms/` | Cảnh báo giả/tháng walk-forward (M0, M0_dir, M2) | Không | `python research\post_freeze\wf_false_alarms\run_wf_false_alarms.py` |
| `local_shap/` | SHAP waterfall Terra/SVB/USDe | Không | `python research\post_freeze\local_shap\run_local_shap.py --docs-figures docs\figures` |
| `rgcn_check/` | R-GCN 3 họ cạnh vs GraphSAGE | Có | `... run_rgcn_check.py --gate`, rồi `... run_rgcn_check.py`, rồi `... score_rgcn_check.py` |
| `gnn_loso/` | LOSO cho M5a, M5b | Có | `python research\post_freeze\gnn_loso\run_gnn_loso.py` |
