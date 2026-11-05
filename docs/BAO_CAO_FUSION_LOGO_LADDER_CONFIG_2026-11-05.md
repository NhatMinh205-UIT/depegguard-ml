# Báo cáo Cụm 2–4: Fusion (M4a/M4b), LOGO + Ladder, cấu hình + manifest — 2026-11-05

**Phạm vi:** toàn bộ chạy trên DỮ LIỆU GIẢ (600 ngày, 6 coin, 16 fold LOEO, 504 hàng dương, horizon 24h, n_boot=100). KHÔNG đọc XY thật, KHÔNG phải kết quả nghiên cứu. Claude tự rà soát (Codex không khả dụng) — không độc lập.

## 1. Fusion
- **M4a Early Fusion** (`train_v2/fusion/early_fusion.py`): LightGBM (siêu tham số M2) trên mọi cột + cột `EF_has_<nhóm>` (nhóm có ≥1 feature không-cờ khác NaN ở hàng đó). Không điền 0.
- **M4b Late Fusion** (`late_fusion.py`): mỗi nhóm một LightGBM nền (chỉ trên hàng nhóm có mặt) → điểm OOF theo 4 khối thời gian (purge 24h + embargo 24h) → meta Logistic (M1) trên logit(OOF). Nhóm thiếu → NaN → M1 điền trung bình train + `__isna` (**D12, chờ Minh duyệt**). Nhóm < 5 hàng dương bị bỏ. Runner truyền `cfg["__meta_train"]` (chỉ hàng train) cho mô hình `needs_meta`.
- **Test (21):** điểm OOF của một khối không đổi khi hoán vị nhãn của chính khối; stacking trong-mẫu làm nhóm nhiễu có AUC cao hơn OOF > 0.05 (OOF ≈ 0.5); trọng số meta nhóm tín hiệu > 3× nhóm nhiễu; nhóm thiếu/toàn bộ bị bỏ vẫn chấm điểm; đổi feature hàng test không đổi θ/Platt; LOEO PR-AUC > 4× tỷ lệ dương.
- **Số liệu giả (FULL, cùng fold):** PR-AUC M2 0.330 [0.281; 0.367], M4a 0.332 [0.279; 0.369], M4b 0.291 [0.243; 0.326]. M4a−M2 = +0.002 (NO_EVIDENCE); M4b−M2 = −0.039 [−0.057; −0.016], dưới MDE (0.100) nên verdict INSUFFICIENT_POWER, không được nói "M2 tốt hơn M4b". Giải thích khả dĩ (chưa kiểm): stacking mất tương tác chéo nhóm; dữ liệu giả có tín hiệu cộng tính theo nhóm nên không cần fusion. **Không tinh chỉnh M4b sau khi thấy số này** (SPEC §15).

## 2. LOGO + Ladder (`train_v2/common/ablation.py`, `scripts/run_synth_logo_ladder.py`)
- A = tập nhiều nhóm hơn, B = tập ít nhóm hơn; ΔPR-AUC > 0 = nhóm thêm vào đóng góp. Cùng fold, cùng seed, cùng hàng OOF (compare_oof ghép cặp theo cụm).
- **Lọc tin:** mọi phép so sánh có E_news (L6−L5, FULL vs FULL_MINUS_E_news) chạy trên hàng `E_news_coverage_status == OK` (tập `@OK`); thiếu thông tin phủ → lỗi; không có hàng OK → BLOCKED (không crash, bước khác vẫn chạy).
- **Kết quả giả (M2, cohort all):** bỏ A: ΔPR-AUC +0.303 [0.260; 0.332] CONTRIBUTES (nhóm tín hiệu duy nhất đủ mạnh). Bỏ B: +0.038 (tín hiệu ở 3 coin) → INSUFFICIENT_POWER. Bỏ C/D/E_macro/E_news (nhiễu): |Δ| ≤ 0.005, CI chứa 0. L1 vs L0 (luật M0): +0.246, CONTRIBUTES, NO_LIFT_OVER_RULE=False. L6−L5 (hàng OK): +0.003 [−0.006; 0.010], INSUFFICIENT_POWER. M4a cho kết luận cùng hướng.
- MDE với 15–16 cụm dương ≈ 0.10: đa số Δ nhỏ sẽ là INSUFFICIENT_POWER — đúng với cảnh báo SPEC §8, cần nói thẳng khi báo cáo RQ1 thật.
- **Chưa chạy:** M4b trong LOGO/Ladder (rất chậm, ~25 phút/horizon); cohort `common` chỉ có test cấu trúc.

## 3. Cấu hình + manifest
- `configs/train_v2_config.json`: sinh từ HẰNG SỐ TRONG CODE (`train_v2/common/config.py`); test so JSON với `build_config()` và FAIL nếu lệch → không thể đổi siêu tham số lén. Gồm siêu tham số mọi mô hình, seed 20261103, fold (purge/embargo/LOEO ±7d), metric (n_boot 1000, FPR 1%/5%), nhóm/ladder, lọc tin, quyết định D1–D12. `open_decisions=["D12"]` → `assert_ready_for_real_run` từ chối chạy dữ liệu thật cho tới khi Minh duyệt D12.
- `configs/train_v2_manifest.json`: hash đầu vào kỳ vọng (XY v4.10, eval_scoring, allowlist, policy, config, tài liệu quyết định) + hash từng file mã nguồn; `--env` thêm phiên bản thư viện, git SHA, thời điểm. KHÔNG đọc XY thật (có test). Mã nguồn đổi → `--verify` báo lệch; tạo lại ngay trước lần chạy thật đầu tiên.

## 4. Còn lại / cần Minh
1. Duyệt hoặc sửa **D12**. 2. Ký GOLD (chỉ Minh). 3. Sau GOLD: tạo lại manifest (`--write --env`), chạy S1–S6, LOGO, Ladder, M0–M2′, M4 trên dữ liệu thật đúng một lần. 4. Chưa làm: TCN/LSTM, GNN, SHAP/permutation, test `L5(v4.10 bỏ E_news) == L5(v4.7)` (cần dữ liệu thật). 5. Thu hồi/tạo lại hai khóa Alchemy.
