# TRAIN_V2 — Chia việc cho nhóm (4 người) — 2026-11-03

> Ghi chú repo: đường dẫn `scripts/evaluation/train_v2/<x>` trong tài liệu này tương ứng `train_v2/<x>` trong repo `depegguard_ml`. Bản gốc nằm ở `reports/TRAIN_V2_TASK_SPLIT_2026-11-03.md` trong thư mục dữ liệu của Minh.

Căn cứ: `reports/TRAIN_V2_SPEC_PREREG_2026-11-02.md` (r2, Minh đã duyệt 2026-11-03). Mọi mục dưới đây trỏ tới § của SPEC; không tự đổi lựa chọn trong SPEC.

## 0. Luật chung (đọc trước khi làm)

1. **Chưa chạy huấn luyện trên dữ liệu thật** cho đến khi có đủ: Codex PASS cho E_news v1.2 / XY v4.10, FINAL SPEC (allowlist + config có hash), và `GOLD_V1_APPROVED.md` có chữ ký Minh. Trước đó chỉ **viết code + unit test trên dữ liệu giả** (§15: chạy trên dữ liệu thật rồi sửa lựa chọn = vi phạm).
2. Không tune trên test. Scaler / imputer / calibration / `θ_alert` / `θ_rule` chỉ fit trên train (hoặc validation của fold) (§13, §8A).
3. Thiếu dữ liệu = null, không điền 0 (§10). Fold ít hơn 10 positive → `INSUFFICIENT_POS`, không bỏ im lặng (§13).
4. Mỗi người một thư mục con trong `scripts/evaluation/train_v2/` (tên bên dưới) để khỏi đè file nhau. Mỗi module phải có unit test (ca PASS + ca tiêm lỗi phải FAIL, như `g_gates_v2/test_gates_v410.py`).
5. Cột loại khỏi model: `A_cexdex_now_gap`, `A_cexdex_now_dev_abs` (§1).
6. Lỗi hay bất thường: ghi lại và báo Minh, không sửa lặng lẽ.

## 1. Hợp đồng giao diện (Minh viết trước, ~30–60 phút, mọi người chờ cái này)

Để 4 người làm song song mà ghép được, `common/interfaces.py` cố định:

```
load_cell(base, horizon) -> DataFrame   # khóa: coin, event_ts; cột feature theo allowlist; y; cluster_id; elig đã lọc
make_folds(cell, scheme)  -> list[Fold] # scheme ∈ {"loeo","loso","walkforward"}; Fold = (fold_id, train_idx, val_idx, test_idx)
Model.fit(X_train, y_train, X_val, y_val, cfg) ; Model.predict_proba(X) -> ndarray
evaluate(y_true, score, event_ts, coin, cluster_id, theta=None) -> dict   # đủ metric §7
```
Dữ liệu giả cho test: `common/make_synth_xy.py` sinh bảng cùng schema, nhỏ (vài nghìn hàng), có vài cụm sự kiện.

## 2. Phân công

| Người | Khối việc | Thư mục | SPEC |
|---|---|---|---|
| **Minh** (nhiều nhất) | **A. Nền tảng**: interface, loader có kiểm hash, `make_folds` (LOEO / LOSO / walk-forward, purge 24h, embargo 24h, hàng cùng cụm cùng một phía), allowlist + config FINAL, `train_v2_manifest.json`, unit test `L5(v4.10 bỏ E_news) == L5(v4.7)` | `common/` | §1, §13, §16 |
| | **B. Mô hình cổ điển + RQ1**: M0 rule, M1 Logistic, M2 LightGBM, M2′ XGBoost; single-source S1–S6/S_FULL; leave-one-group-out; ladder L0–L6; stablecoin-type heterogeneity | `classic/` | §4, §4A, §5A–5E |
| | **C. Fusion + RQ2**: M4a early fusion, M4b late fusion (OOF stacking), calibration, so sánh L5 vs L6 chỉ trên `E_news_coverage_status=OK` | `fusion/` | §6 |
| | Chạy tất cả trên PC của Minh sau GOLD; điều phối Codex; ký duyệt | | |
| **Thành viên 1** | **Thư viện metric & thống kê**: PR-AUC (chính), ROC-AUC, Recall@FPR 1%/5%, false alerts/tháng, lead time (median/p25/p75) dựa trên `eval_protocol_v1/eval_scoring.py`, Brier/ECE/reliability diagram, event detection rate, cluster bootstrap 1.000 lần, bảng MDE, tam giác bằng chứng (a)(b)(c), quét ngưỡng × duration (27 ô), chọn và đóng băng `θ_alert` | `metrics/` | §7, §7A, §8, §8A, §9 |
| **Thành viên 2** | **Mô hình chuỗi**: M3a TCN, M3b LSTM (M3c TFT nếu còn thời gian), dataset cửa sổ **tạo tại chỗ** (không dựng sẵn toàn bộ tensor), seed cố định, early stopping bằng validation của fold | `seq/` | §4A (M3), §6A |
| | **Giải thích**: SHAP cho M2 (theo hàng và gộp theo nhóm A–E), permutation importance theo **khối 24 giờ** (không xáo hàng lẻ) | `explain/` | §5C, §11 |
| **Thành viên 3** | **RQ3 đồ thị**: dựng graph (7 node; cạnh `shared_pool`, `collateral_exposure`, `lending_link` từ dữ liệu pool/Aave/Maker đã có), baseline XGBoost từng coin không dùng láng giềng (RQ3-E1), GraphSAGE + GAT 2 tầng (RQ3-E2), event study Terra và SVB (RQ3-E3: lead time node thứ cấp, ΔRecall@1%FPR), GNNExplainer/attention (RQ3-E5). Dynamic graph chỉ khi xong static | `graph/` | §12 |

Viết báo cáo, bảng và biểu đồ cuối cùng: cả nhóm; Thành viên 1 gom số liệu, Minh duyệt.

## 3. Việc làm được ngay trong lúc chờ Codex (trước ~01:00)

1. Minh: viết `interfaces.py` + `make_synth_xy.py` (hoặc nhờ Claude soạn bản nháp), rồi chép XY v4.10 sang PC và **kiểm hash** `6fb1e45fe4d17f7b…` (chỉ để có file; chưa train).
2. Thành viên 1: bắt đầu `metrics/` bằng test trên dữ liệu giả (có đáp án biết trước: ví dụ score hoàn hảo → PR-AUC = 1).
3. Thành viên 2: viết `Dataset` cửa sổ cho TCN/LSTM và test rò rỉ: cửa sổ tại thời điểm t không được chứa hàng sau t.
4. Thành viên 3: dựng danh sách cạnh từ dữ liệu có sẵn, mỗi cạnh ghi nguồn (pool nào, thị trường nào); chưa huấn luyện.

## 4. Gợi ý cấu hình PC (RTX 5050, 7800X3D, 16 GB RAM)

- XY v4.10 chỉ 112 MB trên đĩa; đọc các cột số khoảng 0,6 GB trong pandas — ổn. Dùng `float32`, đọc theo cột allowlist, không đọc 448 cột.
- **Không dựng sẵn tensor cửa sổ** cho TCN/LSTM (24 giờ × ~180 feature × 300k hàng ≈ 5 GB float32); tạo cửa sổ theo chỉ số khi huấn luyện.
- LightGBM / XGBoost chạy CPU tốt trên 7800X3D. TCN/LSTM/GNN nhỏ vừa GPU 8 GB.
- RTX dòng 50 cần bản PyTorch build CUDA 12.8 trở lên; kiểm `torch.cuda.is_available()` trước. PyTorch Geometric trên Windows: kiểm bản wheel tương thích trước khi cài.
- Đặt seed, ghi phiên bản thư viện vào manifest (G8 đã làm vậy cho gate).

## 5. Thứ tự chạy sau khi có GOLD (SPEC §4A, §15 — không nhảy bậc)

M0 → M1 → M2 → M2′ → M3 (a, b) → M4 → M5. Mỗi bậc xong thì Codex kiểm độc lập (§17) rồi mới sang bậc sau. Báo cáo bậc thấp trước bậc cao.
