# configs/

- `feature_allowlist.DRAFT.json` — bản NHÁP sinh bằng `python scripts/make_allowlist_draft.py` (chỉ đọc schema). Có mục `needs_decision`.
- `feature_allowlist.json` — bản FINAL (`"status": "FINAL"`), do Minh duyệt sau khi Codex kiểm. `load_cell` chỉ chấp nhận file này với dữ liệu thật.
- `train_v2_config.json` — số cây, seed, patience… (tiền đăng ký) — chưa có.

Không sửa tay bản DRAFT để "qua" khóa; muốn dùng thì giải quyết từng mục trong `needs_decision` và đổi status.
