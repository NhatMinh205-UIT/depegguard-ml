# configs/

- `feature_allowlist.DRAFT.json` — bản NHÁP sinh bằng `python scripts/make_allowlist_draft.py` (chỉ đọc schema). Có mục `needs_decision`.
- `feature_allowlist.json` — bản FINAL (`"status": "FINAL"`), do Minh duyệt sau khi Codex kiểm. `load_cell` chỉ chấp nhận file này với dữ liệu thật.
- `train_v2_config.json` — cấu hình TIỀN ĐĂNG KÝ (siêu tham số mọi mô hình, seed, fold, metric, nhóm/ladder/lọc tin, quyết định D1–D12). Sinh từ hằng số trong code:
  `python scripts/make_train_v2_config.py --write`; kiểm: `--check`. Test so file với code và FAIL nếu lệch. Còn `open_decisions: ["D12"]` → chưa được chạy dữ liệu thật.
- `train_v2_manifest.json` — hash đầu vào (XY kỳ vọng, eval_scoring, allowlist, policy, config, tài liệu quyết định) + hash từng file mã nguồn. KHÔNG đọc XY thật.
  `python scripts/make_train_v2_manifest.py --write [--env]` / `--verify`. Mã nguồn đổi → manifest lệch: tạo lại NGAY TRƯỚC lần chạy dữ liệu thật đầu tiên (sau GOLD + D12) và commit.

Không sửa tay bản DRAFT để "qua" khóa; muốn dùng thì giải quyết từng mục trong `needs_decision` và đổi status.
