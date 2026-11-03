# vendor/eval_protocol_v1 — bản sao đóng băng

Sao chép nguyên byte từ `data_v2/scripts/evaluation/eval_protocol_v1/` (2026-11-03). **Không sửa.**

| Tệp | SHA256 |
|---|---|
| `eval_scoring.py` | `77a6c85f73ee52b89bcb12a915fa5a762592ba28ce9a961ca53eba7aaec9c2a8` |

Hàm: `cluster_events`, `lead_time_hours`, `window_hit`, `pr_auc`, `bootstrap_by_event`, `purge_embargo_mask`, `loeo_folds`, `systemic_clusters`.

Nạp qua `train_v2.common.paths.load_eval_scoring()` (kiểm SHA256 trước khi dùng).

**Giới hạn đã biết:** `cluster_events` chia theo nano giây nên sai âm thầm với pandas ≥ 3 (datetime µs). Vì vậy `requirements.txt` ghim `pandas<3`. Nếu sau này cần pandas 3, việc sửa phải đi qua Minh và Codex, không sửa tại đây.

`test_eval_scoring.py` là bài test gốc, chạy độc lập: `python vendor/eval_protocol_v1/test_eval_scoring.py`.
