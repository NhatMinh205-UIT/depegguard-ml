# TRAIN_V2_SPEC_PREREG — Giao thức huấn luyện và đánh giá, đăng ký trước

**Ngày đăng ký:** 2026-11-02 (r0) → 2026-11-03 (r1) → 2026-11-03 (**r2 — bản này**).
**Trạng thái:** CHỜ MINH DUYỆT. **Chưa chạy huấn luyện nào.**

Thay thế toàn bộ SPEC r1. Chịu trách nhiệm bám sát ma trận RQ1-E1…RQ3-E5 trong `ke_hoach_bai10_depeg2_bo_sung_thuc_nghiem.md` (file đề bài trong Project).

**Thay đổi r2 (so với r1):**
1. Thêm **§4A** single-source M1–M6 (RQ1-E1) — thiếu ở r1.
2. Thêm **§5A** leave-one-group-out ablation (RQ1-E2) song song với ladder cộng dồn.
3. Thêm **§5B** heterogeneity theo stablecoin type (RQ1-E4).
4. Bổ sung **§7** metric đầy đủ theo đề: Recall@FPR 1%/5%, false alerts/month, median/p25/p75 lead time, reliability diagram, event detection rate.
5. Thêm **§8A** quy trình chọn ngưỡng cảnh báo (operating point) fit trên validation, đóng băng khi test.
6. Viết lại **§4** rule baseline bắt buộc report cạnh mọi model, không chỉ là mốc riêng.
7. Thêm **§7A** sensitivity threshold × duration (đề yêu cầu).
8. Chi tiết hoá **§11** (SHAP tổng theo nhóm, permutation theo block thời gian) và **§12** (RQ3 event contagion metrics).
9. Thêm **§19** Đánh giá v4.10 trước khi train (có đủ dữ liệu không, giới hạn còn gì).
10. **§1** đổi vai XY: v4.10 là dataset chính duy nhất; v4.7 chỉ dùng cho unit test tái lập.

---

## 1. Đầu vào đóng băng

| Thành phần | Đường dẫn | sha256 (16 đầu) |
|---|---|---|
| **XY chính (duy nhất)** | `data/xy/xy_1h_candidate_v4_10_news_v1_2/xy_1h_candidate_v4_10_news_v1_2.parquet` | `6fb1e45fe4d17f7b` (QA 13/13 PASS; chờ Codex) |
| XY tham chiếu cho unit test | `data/xy/xy_1h_candidate_v4_7_groupc_fred_alfred_v3/...` | `0e339fa0763a00cd` |
| Feature news nguồn | `data/features/candidate/e_news_v1_2/features_e_news_v1_2.parquet` | `b6a6b86bfd8b7986` (sửa 2026-11-03: r2 ghi nhầm `2ae52c21…` là hash của v1.1) |
| Label | `data/silver/candidate/pipeline_v5/labels_1h_v5.parquet` | `a365b816…` |
| Luật lọc tin (SPEC amendment) | `scripts/features/e_news_v1_2/rules_v12.py` | `3d11df2a172653d3` |
| Allowlist feature | `scripts/evaluation/train_v2/feature_allowlist.json` | TBD, chốt ở FINAL. **Bắt buộc loại** `A_cexdex_now_gap`, `A_cexdex_now_dev_abs` (bar hiện tại, available > prediction_time; builder đã gắn `needs_timing_review`; G5 phát hiện 525 hàng có giá trị mà không có `A_cexdex_available_time`) |
| Config | `scripts/evaluation/train_v2/train_v2_config.json` | TBD, chốt ở FINAL |

**Chỉ dùng XY v4.10 để train.** v4.7 chỉ được đọc một lần để chạy unit test "L5 trên v4.10 bỏ cột E_news_* ≡ L5 trên v4.7". Mọi output ghi vào `data/evaluation/train_v2/`.

Script training kiểm hash trước mọi run; dừng nếu lệch. Không sửa C3 Lock, V4.2, Label V5, XY cha, FRED v3, bất kỳ feature đã PASS.

---

## 2. Ô nhãn — chốt trước

**Ô chính:** 6 ô = `R_n1_1pct_{down,up}` × horizon `{1h, 6h, 24h}`.
**Ô độ nhạy ngưỡng:** 12 ô = `R_n1_{0.5pct,3pct}_{down,up}` × horizon `{1h, 6h, 24h}`.
**Ô độ nhạy duration (§7A):** quét duration ∈ {1h, 2h, 4h} với ngưỡng chính 1%.

Tổng **18 ô ngưỡng + 3 ô duration = 21 ô báo cáo**.

Direction `down` và `up` train riêng (§3). Không trộn.

Cấm sau khi thấy kết quả: đổi ô chính, thêm/bỏ ngưỡng, chọn horizon tốt nhất.

---

## 3. Hai mô hình riêng cho hai chiều

Train model riêng cho `down` và `up`, không gộp `|lệch|`.

Lý do cơ chế: `A_dev_signed` và các z-score đổi chiều giữa hai loại sự kiện. Lệch lên (DAI premium 2021, USDT trú ẩn SVB) do flight-to-safety; lệch xuống do mất niềm tin. Gộp lại trộn hai cơ chế trái dấu.

Nếu `up` không đủ positive events (xảy ra với nhiều coin): báo `INSUFFICIENT_POS`, chạy riêng vẫn ghi; không gộp sang `down`.

---

## 4. Rule baseline — bắt buộc report cạnh mọi model

Baseline M0:

```
Rule(t) = 1 nếu |A_dev_signed(t)| ≥ θ_rule
         0 ngược lại
```

- `θ_rule` quét trên validation để tối ưu Recall@FPR=1% (fit per-fold); đóng băng khi chạy test.
- Model nào không thắng M0 ở PR-AUC và lead time → ghi `NO_LIFT_OVER_RULE`.
- M0 phải xuất hiện ở mọi bảng kết quả (RQ1-E1, RQ1-E2, RQ2-E1…E5). Không được bỏ cột M0.

Đây là bắt buộc của đề (`baseline table`), không phải tuỳ chọn.

---

## 4A. Thang mô hình

| Mã | Model | Dùng cho | Thứ tự |
|---|---|---|---|
| M0 | Rule threshold trên `A_dev_abs` | Baseline bắt buộc | Chạy trước |
| M1 | Logistic Regression (chuẩn hoá fit per-fold) | RQ1, RQ2 — tuyến tính, đọc hệ số | Sau M0 |
| M2 | LightGBM | RQ1, RQ2 — phi tuyến chính (đề nêu đích danh) | Sau M1 |
| M2′ | XGBoost | RQ1, RQ2 — robustness cho M2 | Sau M2 |
| M3a | TCN | RQ2 — chuỗi thời gian | Sau M2′ |
| M3b | LSTM | RQ2 — chuỗi thời gian hồi quy | Song song M3a |
| M3c | TFT (optional) | RQ2 — nếu Minh muốn | Song song M3a/b |
| M4a | Early Fusion (concat A|B|C|D|E) với LightGBM | RQ2-E2 | Sau M3 |
| M4b | Late Fusion (per-group LightGBM → Logistic meta) | RQ2-E3 | Song song M4a |
| M5a | GraphSAGE (static) | RQ3-E2 | Sau M4 |
| M5b | GAT (static) | RQ3-E2 | Song song M5a |
| M5c | T-GNN / TGN (optional) | RQ3-E4 Stretch | Sau M5a/b |

Hyperparameters cố định trong `train_v2_config.json` **trước khi chạy**. Không tune trên tập test. Nếu cần tune, chỉ dùng nested CV trong train của fold.

**Giảm scope hợp lệ:** M3c và M5c là optional; nếu dữ liệu không đủ, báo `SKIPPED_INSUFFICIENT_POWER` chứ không bỏ im lặng.

---

## 5. RQ1 — Nguồn nào có tín hiệu cảnh báo sớm tốt nhất?

Ma trận 4 chiều: `source-group × stablecoin-type × horizon × direction`.

### 5A. Experiment RQ1-E1 — Single-group

Chạy cùng family model (M1 Logistic + M2 LightGBM, bắt buộc; M2′ XGBoost robustness) trên từng nguồn riêng:

| Mã | Input | Ý nghĩa |
|---|---|---|
| S1 | Chỉ A | Market-only |
| S2 | Chỉ B | On-chain-only |
| S3 | Chỉ C | DeFi/Lending-only |
| S4 | Chỉ D (oracle + reserve + static design) | Reserve/Oracle/Design-only |
| S5 | Chỉ E_macro (FRED) | Macro-only |
| S6 | Chỉ E_news | News-only |
| S_FULL | A + B + C + D + E_macro + E_news | Full multimodal |

**Output bắt buộc cho mỗi (S, horizon, direction):**
- PR-AUC, Recall@FPR=1%, Recall@FPR=5%, median lead time, false alerts/month.
- Heatmap `source × horizon`.
- Bảng stratified theo stablecoin type (§5B).

### 5B. Experiment RQ1-E2 — Leave-one-group-out ablation

Train Full `S_FULL`, lần lượt bỏ từng nhóm:

```
FULL          = A+B+C+D+E_macro+E_news
FULL_MINUS_A  = B+C+D+E_macro+E_news
FULL_MINUS_B  = A+C+D+E_macro+E_news
FULL_MINUS_C  = A+B+D+E_macro+E_news
FULL_MINUS_D  = A+B+C+E_macro+E_news
FULL_MINUS_E_macro = A+B+C+D+E_news
FULL_MINUS_E_news  = A+B+C+D+E_macro
```

Chú ý: `FULL_MINUS_E_news` chính là **"không tin"**, là bản so sánh trực tiếp để trả lời "tin có đóng góp không". Dùng cùng tập hàng, cùng fold, cùng seed như `FULL`, lọc theo `E_news_coverage_status = OK` (§5 cũ của r1).

```
Delta_PR_AUC(group) = PR_AUC(FULL) - PR_AUC(FULL_MINUS_group)
Delta_LeadTime(group) = LeadTime(FULL) - LeadTime(FULL_MINUS_group)
```

Không rút kết luận "tốt nhất" từ một metric đơn. Một nguồn có thể tăng PR-AUC ít nhưng tăng lead time đáng kể.

### 5C. Experiment RQ1-E3 — Attribution

- **SHAP TreeExplainer** cho M2 LightGBM: local + global.
- Aggregate SHAP theo `feature_group` (A/B/C/D/E_macro/E_news) → so sánh với `Delta_PR_AUC` của §5B. Nếu SHAP nói nhóm quan trọng nhưng ablation không giảm metric → ghi `REDUNDANCY_SUSPECTED` (correlation với nhóm khác), không khẳng định causal.
- **Permutation importance** cho M1 + M2, permutation theo **block thời gian 24h** (không shuffle điểm lẻ) để không phá cấu trúc chuỗi.
- Report top-20 feature cho M2 trên **fold đại diện cố định trước** (fold có nhiều cluster nhất); không chọn fold đẹp nhất.

### 5D. Experiment RQ1-E4 — Heterogeneity theo stablecoin type

Phân nhóm:
- **Fiat-backed:** USDC, USDT.
- **Crypto-collateralized:** DAI, LUSD.
- **Hybrid/Algorithmic (collateralized theo thiết kế hiện tại):** FRAX.
- **Synthetic:** USDe.
- **Failed algorithmic:** UST (historical).

Bảng bắt buộc: `type × source` cho PR-AUC và lead time (ô chính 1%/24h/down).

**Giả thuyết đăng ký trước:**
- Reserve/issuer (D) lớn hơn ở fiat-backed.
- Collateral/liquidation (C) lớn hơn ở crypto-collateralized.
- News (E_news) event-driven, phản ứng trễ.

Nếu một type có < 2 coin đủ nguồn → ghi `INSUFFICIENT_TYPE_COVERAGE`, không ép báo cáo.

### 5E. Ladder cộng dồn (giữ từ r1, bổ trợ)

| Bậc | Features | Mục đích |
|---|---|---|
| L0 | Rule M0 | Lower bound |
| L1 | A chỉ | Đơn nguồn giá |
| L2 | A + B | +on-chain |
| L3 | A + B + C | +DeFi state |
| L4 | A + B + C + D | +reserve/oracle |
| L5 | A + B + C + D + E_macro | +macro |
| **L6** | **L5 + E_news** | Multimodal đầy đủ |

Ladder cộng dồn và LOGO (§5B) là **hai cách đo khác nhau**, cùng chạy. Ladder trả lời "thêm nguồn này giúp bao nhiêu khi đã có các nguồn trước"; LOGO trả lời "bỏ nguồn này ra khỏi full thì mất bao nhiêu".

**Quy tắc so sánh L5 và L6 (giữ từ r1):**
- Tin chỉ tồn tại từ 2021-01-01. XY có 52,682 hàng trước đó có `E_news_coverage_status = OUTSIDE_NEWS_COVERAGE`.
- L6 − L5 chỉ tính trên hàng `E_news_coverage_status = OK`, cùng fold, cùng seed.
- Hàng `SOURCE_UNVERIFIED_GAP` (15/06–01/07/2025) và `COIN_NOT_LAUNCHED` bị loại khỏi phép so sánh tin.
- L0–L5 báo cáo hai phạm vi: (a) toàn kỳ, (b) chỉ từ 2021-01-01. Phạm vi chính kết luận = (b).
- **Unit test:** train L5 trên XY v4.10 (bỏ cột E_news_*) phải bằng-bit với train L5 trên XY v4.7. CI bắt buộc.
- Sensitivity cho giả định `available = ts_hour + 1h` với +0h, +3h, +6h.

### Giới hạn tin đã biết (ghi trước khi nhìn kết quả)

- FRAX (68 bài) và LUSD (23 bài) gần như không có tin → S6 và L6−L5 không có ý nghĩa với hai coin này.
- Trong 6 cụm sự kiện 2021+, chỉ Terra (UST) và SVB (USDC) có tin dày. USDe 10/10/2025 có 2 bài, cả hai sau sự kiện.
- Độ chính xác nội dung tin ước lượng 70–90% theo mẫu 499 bài đọc tiêu đề, chưa kiểm bằng người. Ghi trong mọi báo cáo có dùng tin.

---

## 6. RQ2 — Multisource có tốt hơn single-source không?

### 6A. Baseline model family (RQ2-E1)

Chạy đủ: M0 Rule, M1 Logistic, M2 LightGBM, M2′ XGBoost trên S_FULL. Dùng cùng base learner (M2 LightGBM) để so Early vs Late fusion.

### 6B. Early Fusion (RQ2-E2)

```
[A | B | C | D | E_macro | E_news] → LightGBM → P(depeg)
```

- ASOF join theo `available_time` trước khi concat (đã làm ở XY).
- Missing flag cho từng modality.
- Không forward-fill News/Reserve vô hạn; dùng `*_age` + tolerance.

### 6C. Late Fusion (RQ2-E3)

```
A → model_A → p_A ─┐
B → model_B → p_B ─┤
C → model_C → p_C ─┼→ Logistic meta → P(depeg) calibrated
D → model_D → p_D ─┤
E_macro → model_Em → p_Em ─┤
E_news → model_En → p_En ─┘
```

- Base model = LightGBM mỗi nhóm.
- Meta-model fit trên **out-of-fold prediction** của base trên train; không fit meta trên in-sample.
- Khi modality thiếu, truyền missing indicator; strategy chốt trên validation.

### 6D. Calibration (RQ2-E4)

Bảng bắt buộc (ô chính 1%/24h/down, aggregate per-fold):

| Model | PR-AUC | Recall@1%FPR | Recall@5%FPR | False alerts/month | Median lead | p25 lead | p75 lead | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 Rule | | | | | | | | | |
| Best single-source | | | | | | | | | |
| Early Fusion (M4a) | | | | | | | | | |
| Late Fusion (M4b) | | | | | | | | | |

- Calibration isotonic hoặc Platt, fit **trên validation**, đóng băng khi test.
- Kèm **reliability diagram** cho mỗi horizon 1h/6h/24h, mỗi direction.
- Nếu Late không thắng Early → báo trung thực; không đổi metric sau khi thấy kết quả.

### 6E. Generalization (RQ2-E5)

Report cùng mô hình trên 4 cách chia:
- **LOEO** (chính): mỗi crisis event F1…F6 làm test, loại `[event−7d, event+7d]` khỏi train.
- **LOSO**: giữ 1 coin làm test, train trên 6 coin còn lại.
- **Walk-forward**: expanding window, test horizon 90 ngày.
- **Random split theo hàng**: **chỉ corroboration** cho RQ2 (`AUC(random) >> AUC(LOEO)` nếu không có leakage).

Đo `Delta_PR_AUC(walk-forward → LOEO)` và `Delta_PR_AUC(walk-forward → LOSO)` để quantify overfitting theo event/coin.

---

## 7. Metrics — chốt trước

### 7.1. Discrimination (chính)
- **PR-AUC** (lớp dương hiếm) — metric chính.
- ROC-AUC — phụ.

### 7.2. Operating point
- **Recall@FPR=1%**, **Recall@FPR=5%**.
- Precision tại hai điểm trên.
- **False alerts/month** = số alert / (tháng × coin), tính trên test ngoài vùng event.

### 7.3. Early-warning
- **Median lead time**, p25, p75 — tính từ alert đầu tiên vượt threshold đến bar depeg đầu tiên của event.
- Lead time **chỉ tính trên event được phát hiện trước depeg** (TP sớm). Alert sau onset: lead = 0, không âm.

### 7.4. Calibration
- **Brier score**, **ECE** (10 bin), **reliability diagram** cho mỗi horizon × direction.
- Calibration isotonic/Platt fit chỉ trên validation.

### 7.5. Event-level
- **Event detection rate** = số event được phát hiện ≥ 1 TP sớm / tổng event.
- **False alarms per event** = số FP trong 7 ngày trước mỗi event.

### 7.6. Không dùng accuracy làm metric chính (lớp dương quá hiếm).

### 7.7. Confidence intervals
- Bootstrap **theo cụm**, 1,000 lần, CI 95%.
- Không bootstrap theo hàng.

---

## 7A. Sensitivity threshold × duration

Ô chính dùng `R_n1_1pct` với duration 1h. Quét:

| Ngưỡng | Duration | Số ô |
|---|---|---|
| 0.5%, 1%, 3% | 1h, 2h, 4h | 9 cell/horizon × 3 horizon = 27 cell |

Chạy đủ cho M2 LightGBM, direction `down`. Chỉ aggregate kết quả, không chọn ô "đẹp nhất" rồi tuyên bố thắng. Mục đích: xác minh kết luận robust khi dịch chuyển ngưỡng và kéo dài yêu cầu persistance.

---

## 8. Statistical power

Từ C3b-1: SD(ΔAUC per-cluster) = 0.143.

| Số cụm | MDE AUC (95%, power 80%) |
|---|---|
| 5 | 0.179 |
| 8 | 0.142 |
| 15 | 0.104 |
| 55 | 0.054 |

Ô chính từ 2021 có **5–7 cụm đủ nguồn**. Phép so sánh tin có khoảng 2 cụm có tin dày (Terra, SVB) → gần như chắc chắn dưới MDE. Kết quả hợp lệ có thể là `INSUFFICIENT_POWER`.

**Pre-registered:** nếu ΔAUC giữa hai cấu hình < MDE → `INSUFFICIENT_POWER`, không phải "A tốt hơn B".

---

## 8A. Operating point — chọn và đóng băng ngưỡng

- Ngưỡng cảnh báo `θ_alert` chọn trên **validation** để đạt FPR ≤ 1%; báo thêm điểm 5%.
- Đóng băng `θ_alert` khi chạy test / LOEO / LOSO.
- Mỗi (model, horizon, direction) có một `θ_alert` riêng; lưu trong `operating_points.json`.
- Không re-tune `θ_alert` sau khi thấy test; cấm (§14).

---

## 9. Chuẩn đánh giá "có đóng góp" — tam giác bằng chứng

Thay vì ngưỡng cứng ΔAUC, dùng **tam giác bằng chứng**:

Cấu hình được gọi "có đóng góp" khi **≥ 2 trong 3** điều kiện:
- **(a) Effect size:** ΔPR-AUC trung vị theo cụm > 0 ở ô chính 1%/24h/down.
- **(b) Uncertainty:** bootstrap CI 95% theo cụm **không chứa 0**.
- **(c) Practical significance:** lead time tăng ≥ 1h HOẶC PR-AUC tăng ≥ 0.02 HOẶC ECE giảm ≥ 0.02.

Chỉ 1 điều kiện: `WEAK_EVIDENCE`. 0 điều kiện hoặc hướng ngược: `NO_EVIDENCE` hoặc `NEGATIVE`.

---

## 10. Missing data — chốt trước

- **Không điền 0.**
- Dùng cột `*_missing` + `*_reason` đã có trong XY (A, B, C, D, FRED, News).
- Hàng `y = −1` (UNKNOWN) hoặc `ev_state = 1` loại theo `elig_*`.
- Imputer per-fold-train, không touch test.
- News features (theo E_news v1.2):
  - `E_news_coverage_status = OK` và không có bài trong cửa sổ: count = 0 (bài thực sự không có), tone/neg_ratio = null.
  - `OUTSIDE_NEWS_COVERAGE`, `SOURCE_UNVERIFIED_GAP`, `COIN_NOT_LAUNCHED`: mọi cột count/tone/neg = null.
  - Cửa sổ 24h/168h chạm khoảng trống hoặc trước 2021: cột tương ứng = null (`E_news_window_complete_*` = False).
  - Model phải nhận null là null (LightGBM/XGBoost có cơ chế riêng; Logistic dùng indicator + mean impute per-fold).

---

## 11. Explanation — RQ1 yêu cầu chi tiết

- **SHAP** cho M2 LightGBM (TreeExplainer, exact):
  - Global importance per feature.
  - Group importance = sum |SHAP| theo nhóm A/B/C/D/E_macro/E_news.
  - Local force plot cho 3 event: Terra (UST), SVB (USDC), USDe-Binance.
- **Permutation importance** cho M1 Logistic + M2 LightGBM:
  - Permute theo **block thời gian 24h** (giữ cấu trúc chuỗi).
  - 10 lần permute, báo trung bình + sd.
- **GNNExplainer** cho M5 GraphSAGE/GAT (nếu RQ3 chạy):
  - Edge importance cho 2 event Terra, SVB.
  - Subgraph attribution.
- Fold đại diện: fold có **nhiều cluster nhất**, cố định trong config, không chọn fold đẹp nhất.

---

## 12. RQ3 — Graph-aware contagion

### 12.1. Scope graph tối thiểu (RQ3-E0)

Node = stablecoin (7 coin). Edge có economic meaning:
- `shared_pool`: hai stablecoin cùng pool Curve/Uniswap.
- `collateral_exposure`: A là collateral/backing của B (USDC–DAI qua PSM).
- `lending_link`: cùng trong lending market.

Không dùng rolling correlation làm edge duy nhất. Node feature tại t = feature A/B/C/D/E có `available_time ≤ t`.

### 12.2. Baseline độc lập (RQ3-E1)

- XGBoost per-coin không dùng graph neighborhood.
- Input chỉ node-own features.

### 12.3. Static GraphSAGE/GAT (RQ3-E2)

- 2 graph layers, hidden size nhỏ, dropout. Tune chỉ trên validation.
- So với baseline độc lập trên **cùng samples, cùng folds, cùng seed**.
- Task: dự báo `y_down_warn_h` của từng stablecoin.

### 12.4. Contagion event analysis (RQ3-E3)

Hai event: Terra (UST → USDT) 05/2022, SVB (USDC → DAI, FRAX) 03/2023.

Đo xem graph model có:
- Phát hiện **node thứ cấp sớm hơn** baseline (DAI, FRAX, USDT ở Terra; DAI ở SVB).
- Recall tốt hơn ở cùng FPR.
- Attention/message-passing tập trung trên edge có ý nghĩa kinh tế (`shared_pool`, `collateral_exposure`) hay không.

Metric:
- Lead time cho node thứ cấp.
- Delta Recall@1%FPR cho node thứ cấp giữa GNN và baseline.
- Qualitative: top edge theo attention weight.

### 12.5. Dynamic graph (RQ3-E4, Stretch)

Chỉ sau khi Static xong. Edge weight theo thời gian từ pool liquidity, swap flow. TGN là future.

### 12.6. Explainability (RQ3-E5)

- Attention weight là diagnostic, không tự động là causal.
- GNNExplainer / subgraph attribution cho Terra và SVB.
- Đối chiếu edge explanation với quan hệ DeFi đã biết.

---

## 13. Chia dữ liệu

| Cách | Vai trò |
|---|---|
| **LOEO** (leave-one-event-out) | **Chính** cho RQ1 + RQ3 |
| **LOSO** (leave-one-stablecoin-out) | Tổng quát hoá coin |
| **Walk-forward** | Robustness thời gian |
| **Random split theo hàng** | Chỉ RQ2 corroboration leakage |

- Hàng cùng cụm nằm trọn một phía.
- Dùng `elig_*` của XY để lọc.
- Scaler, imputer, calibration, `θ_alert`, BOCD hazard tuning — fit chỉ trên train.
- Purge mọi sample train có label window `(t, t+24h]` chồng val/test. Embargo ≥ 24h.
- LOEO: loại `[event_start − 7d, event_end + 7d]` khỏi train.

Fold không đủ positive (<10): báo `INSUFFICIENT_POS`, bỏ fold khỏi aggregate.

---

## 14. Phạm vi thời gian

Minh xác nhận giữ phạm vi **2021-01-01 → 2026-06-30**. Không thu thập thêm 2017–2020. Dữ liệu giá/nhãn/on-chain đã có sẵn trước 2021 (USDT từ 2017, DAI từ 2019, USDC từ 2020) vẫn nằm trong XY, dùng theo §5E: báo cáo 2 phạm vi, kết luận chính dùng phạm vi (b) từ 2021.

Nếu sau này cần 2017–2020, đó là task riêng, ngoài SPEC này.

---

## 15. Cấm sau khi thấy kết quả

- Đổi ô, ngưỡng, horizon, cách chia, feature allowlist, metric.
- Đổi `θ_alert` sau khi thấy test.
- Thêm feature mới vào tập chính.
- Chỉ báo cáo cells có kết quả tốt.
- Chạy bậc cao hơn trước khi báo cáo bậc thấp.
- Gọi bất kỳ kết quả nào là GOLD hoặc APPROVED mà không có `GOLD_V1_APPROVED.md` có chữ ký Minh.

Nếu Minh muốn đổi gì sau khi thấy kết quả: ghi rõ "thay đổi sau khi thấy kết quả"; chạy track riêng nhãn `exploratory`, không phải kết luận chính.

---

## 16. Output

`data/evaluation/train_v2/`:
- `per_cluster_metrics.csv` — mọi (model, bậc, horizon, direction, cluster).
- `per_cell_metrics.csv` — aggregate theo ô.
- `per_coin_metrics.csv` — breakdown coin.
- `per_type_metrics.csv` — breakdown stablecoin type (§5D).
- `single_source_table.csv` — RQ1-E1 (S1…S6, S_FULL).
- `logo_table.csv` — RQ1-E2 (FULL vs FULL_MINUS_X).
- `ladder_table.csv` — L0…L6 cumulative.
- `calibration.csv` + `reliability_diagrams/` (PNG mỗi horizon × direction).
- `lead_time.csv` (median + p25 + p75 + false alerts/month).
- `evidence_triangle.csv` — bảng (a)/(b)/(c) cho mỗi so sánh.
- `shap_values_m2/` + `shap_summary.csv` + `shap_group_importance.csv`.
- `permutation_importance.csv`.
- `operating_points.json` — `θ_alert` đóng băng.
- `gnn_explainer_m5/` + `edge_attention.csv`.
- `event_study_svb.md`, `event_study_terra.md`.
- `train_v2_manifest.json` — hash inputs, config, env, git sha.
- `qa_report.json` — unit tests PASS, bao gồm `L5(v4.10 drop news) == L5(v4.7)`.

---

## 17. Codex cross-check

Trước khi chạy M0: Codex cross-check SPEC r2 này và `train_v2_config.json`.
Sau mỗi stage (M0, M1, M2, M3, M4, M5): Codex cross-check kết quả độc lập.

---

## 18. Cần Minh duyệt — 6 điểm

1. SPEC r2 (§1–§17) để chạy từ M0.
2. Hai model riêng cho hai chiều (§3).
3. Chấp nhận trước RQ1 có thể `INSUFFICIENT_POWER` (§8).
4. Pre-registered directional expectations (§12 ở r1 giữ, chuyển vào appendix r2):
   - Giá vẫn mạnh nhất về PR-AUC, nhưng B/C/D cải thiện lead time ở coin có cơ chế tương ứng.
   - Random > LOEO về AUC. Late ≥ Early về PR-AUC. L6 vs L5: USDC/USDT hưởng lợi nhiều hơn LUSD/FRAX.
   - GNN có thể overfit với 2 cụm; event-study là bản ghi chính của RQ3.
   - News (L6 − L5) có thể `WEAK_EVIDENCE` hoặc `NO_EVIDENCE`, không coi là thất bại.
5. Phạm vi 2021–2026, không thu thêm 2017–2020 (§14).
6. XY v4.10 là dataset chính duy nhất; v4.7 chỉ dùng cho unit test (§1).

Ký duyệt: commit vào file này một dòng cuối: `# APPROVED <ngày> — Minh`.

---

## 19. Đánh giá v4.10 — có đủ dữ liệu không?

Đánh giá ngắn trước khi train. Phần này không ảnh hưởng SPEC, chỉ ghi để minh bạch.

### 19.1. Phủ nguồn theo coin

**Sửa 2026-11-03:** bảng r2 viết từ trí nhớ và **sai ở nhiều ô** (DAI không có D reserve; USDe có Aave; UST không có C; LUSD/FRAX/USDe/UST không có B_flow). Bảng dưới là số đo từ XY v4.10 (% ô non-null trung bình theo nhóm, chỉ cột feature số; sinh bởi gate G7, file `coverage_presence_matrix.csv`). `✗` = đúng 0%.

| Coin | A giá | B supply / curve / flow | C DeFi | D reserve | D oracle | E macro | E FRED | E news: hàng OK có bài trong 168h |
|---|---|---|---|---|---|---|---|---|
| USDC | 93 | 99 / 41 / 89 | Aave 86 | 39 | 83 | 82 | 100 | 95% (dày) |
| USDT | 84 | 83 / 28 / 62 | Aave 60 | 22 | 58 | 58 | 100 | 99% (dày) |
| DAI | 76 | 97 / 39 / 85 | Aave 79, Maker 100 | ✗ | 84 | 79 | 100 | 45% (ít; direct 24h chỉ 5.6%) |
| LUSD | 16 | 99 / 54 / ✗ | Liquity 100 | ✗ | 73 | 95 | 100 | 5% (✗) |
| FRAX | 12 | 86 / 54 / ✗ | Frax 100 | ✗ | 71 | 95 | 100 | 13% (✗) |
| USDe | 86 | 36 / ✗ / ✗ | Aave 92 | ✗ | 96 | 94 | 100 | 73% (nhưng chỉ 2 bài quanh 10/2025) |
| UST | 94 | 43 / ✗ / ✗ | ✗ | ✗ | ✗ | 95 | 100 | 100% (chỉ trong cửa sổ 12/2021–05/2022) |

Hệ quả cho SPEC:
- **S3 (chỉ C)** không chạy được cho UST. Nhóm C của LUSD/FRAX/DAI là nguồn **riêng của từng coin** (Liquity/Frax/Maker), không so sánh chéo được; chỉ Aave dùng chung cho USDC/USDT/DAI/USDe.
- **S4 (chỉ D reserve)** chỉ chạy cho USDC, USDT.
- **A giá của LUSD/FRAX rất mỏng (12–16%)**: kết quả RQ1 cho hai coin này phải ghi giới hạn này.
- Ô "E news" đo theo tỷ lệ hàng có ít nhất một bài, không phải "có cột": cột tin luôn tồn tại cho hàng 2021+, nhưng LUSD/FRAX gần như toàn 0.

### 19.2. Phủ sự kiện

6 cụm sự kiện 2021+ (chốt ở nhãn V5):
- F2 Terra/UST + USDT (05/2022): A, B, D (USDT), E_news. OK.
- F3 USDT wobble (05/2022, chồng F2): gộp.
- F4 USDC-SVB kéo DAI/FRAX (03/2023): A, B, C, D (USDC), E_news (USDC+DAI). OK.
- F5 USDe-Binance (10/2025): A (venue), E_news (yếu, chỉ 2 bài). Venue depeg, không global.
- F6 USDe wick (09/2026): A (venue), E_news (chưa đo). Venue depeg.
- (F1 DAI Black Thursday 03/2020 ngoài phạm vi tin, có A+B.)

**Kết luận:** phủ sự kiện cho RQ2 ablation có tin dày là **2 cụm (Terra, SVB)**. Dưới MDE ở MDE 5 cụm.

### 19.3. Dữ liệu đã tìm hết sức có thể trong phạm vi đề chưa?

Có, trong phạm vi đề và tài nguyên hiện có.

Những thứ đã có:
- A giá: Kraken OHLCVT (CEX chuẩn), Binance (bổ sung USDe/UST), DEX Uniswap v3.
- B on-chain: supply, Curve pool balance, swap flow (bản MSCA-DN).
- C DeFi: Aave utilization/supply/APR (USDC, USDT, DAI, USDe), MakerDAO collateral (DAI), Liquity (LUSD), Frax Finance (FRAX). UST không có.
- D: USDC/USDT/DAI attestation; USDe/UST không có public attestation theo cùng dạng.
- E_macro: FRED (ETH/BTC/USD index, DXY, VIX, T-Bill).
- E_news: GDELT GKG v2, 66 tháng, 169k dòng raw.

Những thứ đã cố thu nhưng không thành:
- L2 order book history (độ sâu sổ lệnh của đề nhóm A): phải mua, không có nguồn public → ghi LIMITATION.
- Whale flow / exchange flow granular: không có → ghi LIMITATION.
- Reserve/attestation cho USDe và UST: không công bố theo dạng dùng được → ghi LIMITATION.
- JOB_LOG nhóm C: không có log; người thu thập xác nhận số dòng → ghi trong báo cáo.

**Trong phạm vi đề, không còn nguồn public nào tôi biết mà chưa thu.** Việc bổ sung thêm nếu cần, phải mua dữ liệu hoặc đổi phạm vi.

### 19.4. Rủi ro lớn nhất khi train

1. **Power yếu cho L6−L5:** 2 cụm event có tin dày < MDE 5. Kết luận news nhiều khả năng là `INSUFFICIENT_POWER`. Đây là kết quả hợp lệ, không phải lỗi.
2. **LUSD/FRAX thiếu D và E_news:** RQ1 "đủ 5 nhóm" chỉ áp được cho USDC, USDT (G7 scope honesty).
3. **USDe/UST thiếu D:** không so sánh được reserve-only (S4) cho hai coin này.
4. **DAI Black Thursday 2020 ngoài phạm vi tin:** phân tích event-study cho DAI phải ghi "không có E_news".
5. **Codex chưa kiểm v1.2/v4.10:** còn một vòng kiểm tra bắt buộc trước GOLD.

### 19.5. Dự kiến kết quả báo cáo (không phải pre-registered)

- RQ1: A sẽ mạnh nhất về PR-AUC (vì nhãn sinh từ giá). B/C/D sẽ tăng lead time ở coin có cơ chế.
- RQ2 fusion: Late ≥ Early là xác suất cao; cả hai thắng single-source về PR-AUC nhưng không chắc thắng về lead time.
- RQ2 news: `INSUFFICIENT_POWER` hoặc `WEAK_EVIDENCE` ở aggregate; có thể có tín hiệu dương ở riêng SVB.
- RQ3: GNN có thể overfit; event-study là bản ghi chính.

Đây là dự đoán, không phải cam kết. Bất kỳ kết quả nào, báo trung thực.

---

## 20. Dependencies trước khi chạy

- [x] E_news v1.2 build + QA 26/26 + perturbation 3/3 (2026-11-02).
- [x] XY v4.10 build + QA 13/13 (2026-11-02).
- [ ] Codex kiểm lại E_news v1.2 và XY v4.10.
- [ ] G1–G8 gates PASS trên v4.10 (code `scripts/evaluation/g_gates_v2/`, 50 unit test; Minh chạy `run_gates_v410.py --deep` và gửi `g_gates_report.md`). Kiểm toàn bộ nhóm A–E, 27 cột tin, nhãn tính lại từ `ev_onset`, và bảng §19.1 so với dữ liệu.
- [x] JOB_LOG nhóm C: chấp nhận không có log; người thu thập xác nhận số dòng. Ghi trong mọi báo cáo.
- [x] Phạm vi 2021–2026 xác nhận, bỏ nhánh 2017–2020.
- [ ] Minh duyệt SPEC r2 (ký `# APPROVED` ở cuối file).
- [ ] FINAL SPEC điền tên cột cụ thể + hash config.
- [ ] Codex cross-check SPEC r2.

---

## Appendix A — So sánh SPEC r2 với ma trận đề bài

| Experiment đề bài | SPEC r2 | Vị trí |
|---|---|---|
| RQ1-E1 Single-source M1…M6 | ✓ S1…S6, S_FULL | §5A |
| RQ1-E2 Leave-one-group-out ablation | ✓ FULL vs FULL_MINUS_X | §5B |
| RQ1-E3 SHAP + permutation (block-time) | ✓ | §5C, §11 |
| RQ1-E4 Stablecoin-type heterogeneity | ✓ bảng type × source | §5D |
| RQ2-E1 Rule/Logistic/LGBM/XGB | ✓ M0, M1, M2, M2′ | §4, §6A |
| RQ2-E2 Early Fusion | ✓ M4a LightGBM | §6B |
| RQ2-E3 Late Fusion | ✓ M4b stacking | §6C |
| RQ2-E4 Calibration (Brier/ECE/reliability) | ✓ bảng + biểu đồ | §6D, §7.4 |
| RQ2-E5 LOEO + LOSO + walk-forward | ✓ | §6E, §13 |
| RQ3-E0 Graph scope tối thiểu | ✓ 3 loại edge | §12.1 |
| RQ3-E1 Independent baseline | ✓ XGBoost per-coin | §12.2 |
| RQ3-E2 Static GraphSAGE/GAT | ✓ M5a, M5b | §4A, §12.3 |
| RQ3-E3 Contagion event (Terra, SVB) | ✓ metrics cụ thể | §12.4 |
| RQ3-E4 Dynamic graph (Stretch) | ✓ M5c optional | §12.5 |
| RQ3-E5 Explainability | ✓ GNNExplainer + attention | §12.6 |
| Recall@FPR 1%/5% | ✓ | §7.2 |
| False alerts/month | ✓ | §7.2 |
| Median/p25/p75 lead time | ✓ | §7.3 |
| Reliability diagram | ✓ | §7.4 |
| Event detection rate | ✓ | §7.5 |
| Sensitivity threshold × duration | ✓ 27 cell | §7A |
| Operating point fit trên validation | ✓ | §8A |

Tất cả 21 mục đề yêu cầu đều có vị trí cụ thể trong SPEC r2.
