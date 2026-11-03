# common/ — Nền tảng (Minh)

SPEC §1, §13, §16. Các khối khác phụ thuộc vào thư mục này, nên làm trước.

## Đã có
- `paths.py`: vị trí dữ liệu/kết quả, SHA256 cố định (XY v4.10, eval_scoring), `verify_xy`, `load_eval_scoring`, `EXCLUDED_FROM_MODEL`.
- `interfaces.py`: chữ ký `load_cell`, `make_folds`, `Model`, `evaluate`, `Fold` (chưa có logic).

## Việc cần làm
1. `make_synth_xy.py`: bảng giả cùng schema (khóa `coin`, `event_ts`; feature; `y`; `cluster_id`), vài nghìn hàng, vài cụm sự kiện, có NaN. Mở khóa cho các thành viên khác viết test.
2. `make_folds`: LOEO (±7 ngày), LOSO, walk-forward; purge 24h, embargo 24h; hàng cùng cụm cùng một phía; fold dưới 10 dương → `INSUFFICIENT_POS`. Dùng `eval_scoring` qua `paths.load_eval_scoring()`.
3. `load_cell`: đọc theo allowlist, `float32`, lọc `elig`, kiểm SHA256 trước khi đọc.
4. `feature_allowlist.json` và `train_v2_config.json` FINAL (có hash; loại `A_cexdex_now_*`), sau khi Codex kiểm SPEC.
5. `train_v2_manifest.json`: git sha, phiên bản thư viện, hash dữ liệu, seed.
6. Test: `L5(v4.10 bỏ E_news) == L5(v4.7)`; test không giao nhau giữa train/val/test; test cụm không bị cắt đôi.

## Cấm
Điền 0 cho dữ liệu thiếu; fit bất cứ thứ gì trên test; đọc dữ liệu thật trước GOLD.
