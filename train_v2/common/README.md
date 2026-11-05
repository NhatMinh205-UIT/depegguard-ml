# common/ — Nền tảng (Minh)

SPEC §1, §13, §16. Các khối khác phụ thuộc vào thư mục này, nên làm trước.

## Đã có
- `paths.py`: vị trí dữ liệu/kết quả, SHA256 cố định (XY v4.10, eval_scoring), `verify_xy`, `load_eval_scoring`, `EXCLUDED_FROM_MODEL`.
- `interfaces.py`: chữ ký `load_cell`, `Model`, `evaluate`, `Fold` (chưa có logic, trừ `make_folds` gọi sang `folds.py`).
- `make_synth_xy.py`: `make_synth_cell(n_days, horizon_h, seed)` — dữ liệu giả cùng dạng một ô, có tín hiệu thật, cụm hệ thống, NaN theo nhóm, hàng onset có thể vắng (như `elig`).
- `cell_loader.py`: `load_cell(base, horizon)` thật. Khóa bằng code: XY thật chỉ đọc khi có `data/GOLD_V1_APPROVED.md` chứa SHA256; allowlist phải `FINAL`; không bao giờ nạp `A_cexdex_now_*`; thiếu = NaN. Tính `onset_ts` cho hàng y=1 và `attrs["events"]`.
- `allowlist_rules.py` + `scripts/make_allowlist_draft.py`: dựng allowlist NHÁP từ schema (không đọc dữ liệu) → `configs/feature_allowlist.DRAFT.json`, các điểm chưa chắc nằm ở `needs_decision`.
- `make_synth_xy.py` còn có `make_synth_xy_parquet` (parquet giả cùng tên cột XY) để test loader.
- `runner.py`: `run_folds` (fit train → Platt trên val → θ từ hàng âm của val → chấm test) + `summarize_oof` tối thiểu. Chạy thử: `python scripts/run_synth_smoke.py` (dữ liệu giả).
- `folds.py`: `make_folds(cell, "loeo"|"loso"|"walkforward", scope_start=..., val_frac=...)`, `validate_folds` (kiểm độc lập), `summarize_folds`. Test: `tests/test_folds.py` (có ca tiêm lỗi; đã thử phá purge và phá ràng buộc cụm thì test đỏ).

## Việc cần làm
1. ~~`make_synth_xy.py`~~ xong. ~~`make_folds`~~ xong (theo addendum 2026-11-04).
2. ~~`load_cell`~~ xong (cell_loader.py, có test tiêm lỗi).
3. ~~Allowlist~~ đã chốt 4 điểm (`docs/ALLOWLIST_DECISIONS_2026-11-04.md`) → `configs/feature_allowlist.json` FINAL (Codex còn phải kiểm; chưa đối chiếu build_manifest.json). Còn lại:  `train_v2_config.json` FINAL (có hash; loại `A_cexdex_now_*`), sau khi Codex kiểm SPEC.
4. ~~`train_v2_config.json` + `train_v2_manifest.json`~~ xong (2026-11-05): `config.py`, `manifest.py`, `scripts/make_train_v2_config.py|make_train_v2_manifest.py`. Config sinh từ hằng số trong code; test FAIL nếu JSON lệch code. Còn `open_decisions=[D12]`.
5. Test: `L5(v4.10 bỏ E_news) == L5(v4.7)`; test không giao nhau giữa train/val/test; test cụm không bị cắt đôi.

## Cấm
Điền 0 cho dữ liệu thiếu; fit bất cứ thứ gì trên test; đọc dữ liệu thật trước GOLD.

## Các điểm SPEC chưa nói
Đã chốt ở [`docs/SPEC_DECISIONS_2026-11-04.md`](../../docs/SPEC_DECISIONS_2026-11-04.md) (D1–D6): đơn vị LOEO, validation, fold ít dương, walk-forward, LOSO, phân tích LUSD. `folds.py` hiện thực D1, D2, D4, D5 và phần đánh dấu của D3.

## Đã làm: nhóm nguồn và thí nghiệm (2026-11-04)
- `groups.py`: map cột allowlist → nhóm SPEC (A/B/C/D/E_macro/E_news); `single_source_sets` (S1…S6, S_FULL), `logo_sets` (FULL_MINUS_X), `ladder_sets` (L1…L6); `eligible_coins`/`common_coins` (coin có đúng 0% dữ liệu của nguồn thì bị loại, SPEC §19.1); `restrict_folds` thu hẹp fold, đếm lại meta.
- `experiments.py`: `run_feature_set` (cùng fold/seed/mô hình cho mọi tập cột; trả BLOCKED_* thay vì im lặng) và `results_table`.
- Chạy thử trên dữ liệu giả: `python scripts/run_synth_single_source.py` (xem `docs/BAO_CAO_M2P_DON_NGUON_2026-11-04.md`).
- ~~Lọc `E_news_coverage_status = OK`~~ xong: `load_cell(..., require_e_news_ok=True)` hoặc `attrs["e_news_coverage_status"]` + `ablation.news_ok_mask`.

## Đã làm: LOGO + Ladder, cấu hình, manifest (2026-11-05)
- `ablation.py`: `run_logo` (FULL vs FULL_MINUS_X, A = nhiều nhóm hơn), `run_ladder` (L1…L6, L1 vs L0 = M0 luật); mọi phép so sánh có E_news (L6−L5, FULL vs FULL_MINUS_E_news) chạy trên hàng OK (`@OK`); không có thông tin phủ → lỗi.
- `scripts/run_synth_logo_ladder.py` (M1/M2/M2p/M4a/M4b; cohort all + common). Test: `tests/test_ablation.py`.
- `config.py`, `manifest.py` (xem `configs/README.md`). Test: `tests/test_config_manifest.py`.
