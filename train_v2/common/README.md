# common/ — Nền tảng (Minh)

SPEC §1, §13, §16. Các khối khác phụ thuộc vào thư mục này, nên làm trước.

## Đã có
- `paths.py`: vị trí dữ liệu/kết quả, SHA256 cố định (XY v4.10, eval_scoring), `verify_xy`, `load_eval_scoring`, `EXCLUDED_FROM_MODEL`.
- `interfaces.py`: chữ ký `load_cell`, `Model`, `evaluate`, `Fold` (chưa có logic, trừ `make_folds` gọi sang `folds.py`).
- `make_synth_xy.py`: `make_synth_cell(n_days, horizon_h, seed)` — dữ liệu giả cùng dạng một ô, có tín hiệu thật, cụm hệ thống, NaN theo nhóm, hàng onset có thể vắng (như `elig`).
- `folds.py`: `make_folds(cell, "loeo"|"loso"|"walkforward", scope_start=..., val_frac=...)`, `validate_folds` (kiểm độc lập), `summarize_folds`. Test: `tests/test_folds.py` (có ca tiêm lỗi; đã thử phá purge và phá ràng buộc cụm thì test đỏ).

## Việc cần làm
1. ~~`make_synth_xy.py`~~ xong. ~~`make_folds`~~ xong (theo addendum 2026-11-04).
2. `load_cell`: (phải trả thêm cột `onset_ts` và `attrs["horizon_h"]`, `attrs["events"]` — xem `interfaces.py`) đọc theo allowlist, `float32`, lọc `elig`, kiểm SHA256 trước khi đọc.
3. `feature_allowlist.json` và `train_v2_config.json` FINAL (có hash; loại `A_cexdex_now_*`), sau khi Codex kiểm SPEC.
4. `train_v2_manifest.json`: git sha, phiên bản thư viện, hash dữ liệu, seed.
5. Test: `L5(v4.10 bỏ E_news) == L5(v4.7)`; test không giao nhau giữa train/val/test; test cụm không bị cắt đôi.

## Cấm
Điền 0 cho dữ liệu thiếu; fit bất cứ thứ gì trên test; đọc dữ liệu thật trước GOLD.

## Các điểm SPEC chưa nói
Đã chốt ở [`docs/SPEC_DECISIONS_2026-11-04.md`](../../docs/SPEC_DECISIONS_2026-11-04.md) (D1–D6): đơn vị LOEO, validation, fold ít dương, walk-forward, LOSO, phân tích LUSD. `folds.py` hiện thực D1, D2, D4, D5 và phần đánh dấu của D3.
