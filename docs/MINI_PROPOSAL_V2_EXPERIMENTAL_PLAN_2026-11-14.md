---
title: "DepegGuard — Experimental Plan & Preliminary Results"
subtitle: "Mini Proposal version 2 — Bài tập 10: Dự báo depeg của stablecoin bằng dữ liệu đa nguồn"
---

**Môn học:** Công nghệ Blockchain · **Giảng viên hướng dẫn:** Trần Hưng Nghiệp (nghiepth@uit.edu.vn)
**Ngày lập:** 2026-11-14 · **Phạm vi tài liệu:** Appendix mục 3 (Experimental plan) + kết quả baseline + kết quả ban đầu của proposed method + so sánh.

> **Trạng thái trung thực của tài liệu này.** Mọi số trong tài liệu đến từ lần chạy thật `run1` trên dữ liệu XY v4.10 (seed 20261103, `code_tree_sha256` = `faa404cf…00d5f7d1`) và các thí nghiệm hậu kiểm đã chạy, không có số mô phỏng và không có số từ các lần chạy trên dữ liệu giả. Toàn bộ giao thức được đăng ký trước (`TRAIN_V2_SPEC_PREREG` r2 + quyết định D1–D14) và đóng băng trước khi chạm dữ liệu thật. Việc rà soát do chính nhóm và một phiên AI với ngữ cảnh sạch thực hiện, **không phải rà soát độc lập theo nghĩa học thuật**.

---

# A. Experimental plan (chi tiết)

## A.1 Dataset

### A.1.1 Tổng quan bộ dữ liệu

| Hạng mục | Giá trị |
|---|---|
| Tên artifact | `xy_1h_candidate_v4_10_news_v1_2.parquet` |
| SHA256 | `6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396` |
| Số hàng | 312.396 (lưới 1 giờ) |
| Khoảng thời gian | 2017-03-29 → 2026-06-30 |
| Số stablecoin | 7 |
| Đặc trưng số | 164 (+ 14 cờ thiếu `*_missing`) |
| Nhãn | 6 ô chính = 2 chiều × 3 horizon |
| NaN trung bình | 54,6 % (58/164 cột có NaN > 80 %) |
| Giấy phép / nguồn | Dữ liệu công khai tự thu thập (Kraken, Binance, Coinbase, The Graph/Uniswap, Curve, Aave, Maker, Chainlink, DeFiLlama, báo cáo dự trữ Circle/Tether, GDELT, FRED) |
| Trạng thái | Đã ký `GOLD_V1_APPROVED.md`, đóng băng, không sửa sau khi chạy |

### A.1.2 Số hàng theo stablecoin

| Stablecoin | Phân loại | Số hàng | Ghi chú độ phủ |
|---|---|---|---|
| USDT | Fiat-backed | 81.127 | đủ A/B/C/D |
| DAI | Crypto-collateralized | 59.288 | đủ A/B/C/D |
| USDC | Fiat-backed | 56.769 | đủ A/B/C/D |
| FRAX | Hybrid | 46.456 | nhóm A rất mỏng (10–16 %), gần như không có tin |
| LUSD | Crypto-collateralized | 45.665 | nhóm A rất mỏng, không có B/D |
| USDe | Synthetic | 19.738 | không có dự trữ (D) |
| UST | Failed algorithmic | 3.353 | không có C, D; **không có pool 3CRV** → cô lập trong đồ thị |

### A.1.3 Nhóm nguồn dữ liệu (6 nhóm)

| Nhóm | Nội dung | Tần suất gốc |
|---|---|---|
| A | Giá, độ lệch khỏi 1 USD, spread, CEX–DEX, mất cân bằng mua/bán | 1 giờ |
| B | On-chain: supply/mint-burn, dòng tiền, mất cân bằng Curve 3pool | 1 giờ – 1 ngày |
| C | DeFi: Aave, Maker, Liquity, Frax | 1 giờ – 1 ngày |
| D | Dự trữ và oracle (Chainlink, báo cáo attestation) | tháng/quý (forward-fill, có `available_time`) |
| E_macro | FRED (ETH/BTC/USD index, lãi suất) | ngày |
| E_news | GDELT (số bài, tone, tỉ lệ tin xấu) | 1 giờ, **chỉ từ 2021** |

Hai cột `A_cexdex_now_gap` và `A_cexdex_now_dev_abs` **bị loại khỏi allowlist** vì thời điểm khả dụng muộn hơn thời điểm dự báo. Độ phủ tin: `OK` 257.266 hàng · `OUTSIDE_NEWS_COVERAGE` 52.682 · `SOURCE_UNVERIFIED_GAP` 2.448.

### A.1.4 Thống kê nhãn và chia train / validation / test

Nhãn: `y = 1` nếu có onset vượt 1 % trong `(t, t+h]`. Chỉ dùng hàng đủ điều kiện (`main_eligible`, `elig_*`, `y ≠ −1`, không `ev_state`). Phạm vi kết luận chính: **từ 2021-01-01** (vì tin chỉ có từ 2021).

| Ô nhãn | Hàng đủ điều kiện | Dương toàn kỳ | Dương từ 2021 | **Cụm dương từ 2021** | Tần suất nền |
|---|---|---|---|---|---|
| down 1h | 209.739 | 37 | 14 | 8 | — |
| down 6h | 199.441 | 209 | 70 | 8 | 0,007 |
| down 24h | 188.011 | 803 | 244 | 8 | 0,024 |
| up 1h | 207.896 | 69 | 15 | 10 | — |
| up 6h | 199.062 | 396 | 60 | 15 | 0,0009 |
| up 24h | 189.104 | 1.485 | 254 | 25 | 0,004 |

**Cụm là đơn vị thống kê, không phải hàng.** 8 cụm chiều down từ 2021: Terra 05/2022 (FRAX, LUSD, USDT, UST), SVB 03/2023 (DAI, FRAX, LUSD, USDC), và 6 cụm một-coin (LUSD × 4, USDT 11/2022, USDe 10/2025). **LUSD chiếm 8/16 onset** → phạm vi `all` (7 coin) bị LUSD/FRAX chi phối, nên phạm vi kết luận chính là **5coin** (DAI, USDC, USDT, USDe, UST).

Chia dữ liệu (không có tập test khóa kín; mọi đánh giá là cross-validation theo cụm):

| Thành phần | Định nghĩa | Số fold |
|---|---|---|
| **Test (LOEO — chính)** | Mỗi fold = một cụm hệ thống xuyên coin (cụm 72 h). Test = mọi coin trong `[onset đầu − 7 ngày, onset cuối + 7 ngày]` | 8 (down, từ 2021) |
| **Train** | Toàn bộ phần còn lại, **loại vùng test + purge 24 h + embargo 24 h** | — |
| **Validation** | Các khối 30 ngày chọn ngẫu nhiên ≈ 20 % phần train, phân tầng để có hàng dương. Dùng để chọn `θ_alert` tại FPR ≤ 1 % và hiệu chỉnh Platt; đóng băng trước khi chạm test | — |
| Walk-forward (mô tả, D4) | Test 90 ngày liên tiếp, train mở rộng tối thiểu 365 ngày, bước 90 ngày | — |
| LOSO (D5) | Test = một coin, train loại hàng dương cùng cụm hệ thống | 7 |

Mọi scaler, imputer, hiệu chỉnh và `θ_alert` **chỉ fit trên train của fold**. Kết quả chính = dự đoán out-of-fold gộp + bootstrap theo cụm (D3).

### A.1.5 Data pipeline

1. **Thu thập** từng nguồn vào `data/raw/<nguồn>/`, kèm manifest SHA256 và QA script riêng cho mỗi nguồn.
2. **Chuẩn hóa về lưới 1 giờ**, mỗi cột mang theo `available_time` (thời điểm dữ liệu thực sự công khai), không điền 0 cho giá trị thiếu.
3. **ASOF JOIN** theo `available_time ≤ prediction_time` để chống rò rỉ thời điểm; dữ liệu tần suất thấp (dự trữ) forward-fill kèm cờ tuổi dữ liệu.
4. **Gán nhãn** từ `ev_onset`/`ev_state`, sinh 6 ô nhãn và mask `elig_*`.
5. **Cổng kiểm tra G1–G8** (thời điểm khả dụng, trùng hàng, khoảng trống, tính lại nhãn độc lập, sàng lọc rò rỉ bằng AUC đơn biến).
6. **Ký GOLD** (`GOLD_V1_APPROVED.md` chứa SHA của XY) → chỉ sau bước này mới được chạy thật.
7. **Huấn luyện tuần tự S0 → S7** qua `scripts/run_train_v2.py --mode real --stage <S> --run-id run1`; pipeline băm cây mã `.py` và **từ chối chạy nếu mã đổi giữa chừng**, không ghi đè kết quả cũ.

Kiểm tra chất lượng đã chạy: 0 hàng trùng, 0 khoảng trống > 1 giờ trong từng coin, **0 hàng lệch nhãn** khi tính lại độc lập ở cả 6 ô, 262 test nhanh + 11 test chậm đạt trước khi chạy thật.

## A.2 Evaluation Protocol

### A.2.1 Metric

| Metric | Vai trò | Ghi chú |
|---|---|---|
| **PR-AUC** | **Chính** | Lớp dương cực hiếm (0,0009–0,024) nên PR-AUC phù hợp hơn ROC-AUC |
| ROC-AUC | Phụ | — |
| Recall @ FPR 1 % và 5 % | Vận hành | `θ` chọn trên validation → **FPR là danh nghĩa**, không phải FPR thực trên test |
| Precision, F1 @ FPR 1 % | Vận hành | Đọc kèm FPR thực |
| Thời gian báo trước (lead time) | Vận hành | Trung vị, p25, p75; chỉ tính sự kiện được phát hiện sớm |
| Tỉ lệ phát hiện sự kiện | Vận hành | Có bao nhiêu cụm được cảnh báo ít nhất 1 lần |
| Brier, ECE (10 bin), reliability diagram | Hiệu chỉnh xác suất | Kèm BSS = 1 − Brier / (p(1−p)) |
| Cảnh báo giả / tháng | Vận hành | Theo SPEC §7.2 phải tính trên walk-forward; **chưa có số thật** (xem A.6) |

### A.2.2 Khoảng tin cậy và sức mạnh thống kê

- **Bootstrap theo cụm** (1.000 lần, ghép cặp khi so sánh hai mô hình), **không** bootstrap theo hàng — vì các hàng trong cùng một cụm khủng hoảng không độc lập.
- **MDE** (hiệu tối thiểu phát hiện được), với độ lệch chuẩn ΔAUC theo cụm = 0,143:

| Số cụm dương | 6 | 7 | 8 | 15 | 25 |
|---|---|---|---|---|---|
| MDE (ΔPR-AUC) | 0,163 | 0,151 | **0,142** | 0,103 | 0,080 |

- **Để phát hiện một cải thiện cỡ 0,1 PR-AUC cần ≈ 55 cụm.** Bộ dữ liệu có 8 ở `all` và 4 ở 5coin (nhãn 1 %). Con số này được tính trước khi chạy và là một kết quả của đề tài, không phải lời biện hộ.

### A.2.3 Quy tắc phán quyết (đăng ký trước)

"Tam giác bằng chứng" — cần đạt ≥ 2/3 tiêu chí:
(a) ΔPR-AUC trung vị theo cụm > 0; (b) CI95 bootstrap theo cụm không chứa 0; (c) lead time tăng ≥ 1 h **hoặc** PR-AUC tăng ≥ 0,02 **hoặc** ECE giảm ≥ 0,02.

| Nhãn verdict | Điều kiện |
|---|---|
| `CONTRIBUTES` | đạt ≥ 2/3 tiêu chí **và** \|Δ\| vượt MDE |
| `WEAK_EVIDENCE` | chỉ 1 tiêu chí đạt ở mức đáng kể |
| `NO_EVIDENCE` | không tiêu chí nào đạt |
| `NEGATIVE` | hiệu âm có ý nghĩa |
| `INSUFFICIENT_POWER` | \|Δ\| < MDE, **hoặc** < 30 hàng dương, **hoặc** < 5 cụm dương (ô 1h mặc định thuộc loại này) |

"Đủ lực" có hai định nghĩa cùng tồn tại: (i) quy tắc dự án ≥ 30 hàng dương **và** ≥ 5 cụm dương; (ii) pipeline bổ sung cổng MDE. Vì vậy một ô có thể thỏa (i) mà vẫn bị ghi `INSUFFICIENT_POWER`.

### A.2.4 Dữ liệu dùng để đánh giá

Cohort `all` (mọi hàng đủ điều kiện) và `dev_notna` (hàng có `A_dev_signed`, để so công bằng với luật). Phân tích đơn nguồn dùng cohort `own` và `common`; **kết luận lấy từ `common`** (D10). Phạm vi coin: `all` (7 coin, chỉ tham khảo), **`5coin` (chính)**, `4conn` (4 coin có cạnh trong đồ thị).

## A.3 Baselines

| Mã | Mô tả | Vai trò |
|---|---|---|
| **M0** | Luật ngưỡng `\|A_dev_signed\| ≥ θ`; thiếu dữ liệu → điểm −1 | Baseline bắt buộc (SPEC §4) |
| **M0_dir** | Luật có hướng: `−A_dev_signed ≥ θ` cho chiều down, `+` cho up | **Baseline phụ đăng ký ở D7 — baseline mạnh nhất** |
| **M1** | Logistic Regression (C = 1, cắt đuôi 0,1–99,9 %, mean-impute + cột `__isna`, chuẩn hóa theo fold) | Mô hình giải thích cơ sở theo đề |
| **M5x** | XGBoost huấn luyện riêng từng coin, **không dùng thông tin láng giềng** | Baseline độc lập cho RQ3 (RQ3-E1) |
| **S1…S6 đơn nguồn** | M2p chỉ trên một nhóm nguồn (A / B / C / D / E_macro / E_news) | Baseline đơn nguồn cho RQ2 |

## A.4 Proposed Method

**Ý tưởng chính.** DepegGuard là hệ cảnh báo sớm **đa nguồn có cấu trúc**, gồm ba tầng, mỗi tầng ứng với một giả thuyết của đề bài:

1. **Hợp nhất đa nguồn** — gộp 164 đặc trưng từ 6 nhóm nguồn khác tần suất, khác độ trễ, khác mức thiếu dữ liệu. Lý do kỳ vọng hiệu quả: mỗi nhóm nguồn quan sát một kênh khác nhau của cùng một cơ chế mất neo (giá phản ánh áp lực thị trường, on-chain phản ánh dòng rút, DeFi phản ánh rủi ro thanh lý, dự trữ phản ánh khả năng quy đổi, tin tức phản ánh cú sốc niềm tin), nên tổ hợp lẽ ra phải bắt được sự kiện mà một kênh đơn lẻ bỏ sót.
2. **Mô hình chuỗi thời gian** — TCN và LSTM trên cửa sổ 24 giờ cùng coin, để bắt quan hệ **trễ** giữa dòng tiền, thanh khoản và giá mà mô hình bảng không thấy.
3. **Mô hình đồ thị** — stablecoin là node, cạnh có nghĩa kinh tế DeFi, để tín hiệu **lan truyền** từ coin đã mất neo sang coin liên quan.

| Mã | Thành phần | Cấu hình (đóng băng trước) |
|---|---|---|
| **M2** | LightGBM trên toàn bộ cột | 200 cây, lr 0,05, 15 lá, min_child 50, subsample/colsample 0,8, giữ NaN, không early stopping |
| **M2p** | XGBoost trên toàn bộ cột | 200 cây, lr 0,05, depth 4, subsample/colsample 0,8, giữ NaN |
| **M4a** | Early fusion | M2 trên toàn bộ cột + cột chỉ báo `EF_has_<nhóm>` |
| **M4b** | Late fusion | M2 theo từng nhóm → meta-learner M1 trên logit OOF (CV nội bộ 4 phần, purge/embargo 24 h), thiếu modality → mean-impute + `__isna` (D12) |
| **M3a / M3b** | TCN / LSTM | Cửa sổ 24 h cùng coin, 8 epoch cố định, lr 1e-3, batch 512, dropout 0,1, hidden 32, **không early stopping** (D13) |
| **M5a / M5b** | GraphSAGE / GAT | 2 lớp, hidden 32, 2 head, dropout 0,2, 8 epoch cố định; đồ thị chính gồm cả cạnh gián tiếp (D14) |
| **M5a_dyn / M5b_dyn** | GNN tĩnh có **trọng số cạnh theo thời gian** (R5, thăm dò) | `w_t = clip(x_t / median_train(x), 0,25; 4)`; GraphSAGE: trung bình láng giềng có trọng số; GAT: `log(w_t)` cộng vào logit attention |

**Đồ thị (7 node, 3 họ cạnh).** `shared_pool` DAI–USDC–USDT (Curve 3pool, Uniswap v3) + LUSD/FRAX qua metapool 3CRV (cạnh gián tiếp); `collateral_exposure` USDC → DAI (một chiều, Maker PSM); `lending_link` giữa DAI/USDC/USDT/USDe (Aave, USDe từ 2024-06-06). **UST là node cô lập** vì chưa thu được pool UST-3CRV.
Hai họ cạnh có trọng số động trong R5: `shared_pool` theo `|B_curve_imbal_3pool|`, `collateral_exposure` theo `C_maker_usdc_share`.

**Khai báo lệch so với đặc tả đồ thị của đề:** đề nêu 6 loại node và 6 loại cạnh. Đề tài thực hiện **phép chiếu về đồ thị đồng nhất 7 node**, các thực thể trung gian trở thành họ cạnh hoặc đặc trưng tại node. **Không dựng được:** node/cạnh *bridge* và cạnh *nhóm holder lớn giống nhau* (không có dữ liệu); cạnh *dòng swap* (đã nằm ở đặc trưng A/B). **Không làm:** GCN, R-GCN (mã run1 dùng ma trận kề nhị phân đồng nhất), TFT (`M3c`), T-GNN/TGN (`M5c`) — cả hai gắn nhãn `SKIPPED_INSUFFICIENT_POWER` ở D13 **trước khi** chạy.

## A.5 Ablation

| ID | Ablation | Thiết kế |
|---|---|---|
| **AB1** | Đơn nguồn (S2) | M2p chỉ trên một nhóm nguồn, 2 cohort × 8 bộ |
| **AB2** | Bỏ-từng-nhóm LOGO (S3) | `FULL − FULL_MINUS_nhóm`, Δ dương = nhóm đó đóng góp |
| **AB3** | Thang cộng dồn ladder (S3) | L0 luật → L1 +A → L2 +B → … → L6 +tin |
| **AB4** | Đồ thị trực tiếp vs gián tiếp (S6) | `M5a_direct`, `M5b_direct` (bỏ cạnh metapool) |
| **AB5** | **Cách chia dữ liệu** (split ablation) | Cùng dữ liệu, cùng M2: LOEO vs khối 14 ngày vs **ngẫu nhiên theo dòng** (giống hai bài tham khảo), chấm trên cùng tập hàng; đo `same_event_leak_frac` |
| **AB6** | Độ nhạy ngưỡng | 1 % → 0,5 % (3 % không kiểm được: < 5 cụm, và 0 hàng dương chiều up ở 5coin) |
| **AB7** | Độ nhạy độ dài sự kiện | n = 1 h → n = 2 h (n = 4 h: XY không có nhãn) |
| **AB8** | Phạm vi coin | `all` (7) vs `5coin` vs `4conn` — để tách artifact LUSD/FRAX |
| **AB9** | **Ồn giữa seed** (R1) | 6 seed × 3 mô hình đồ thị; seed k = 0 phải tái lập OOF run1 với `max\|Δ\| = 0` |
| **AB10** | Trọng số cạnh động (R5) | M5a_dyn/M5b_dyn vs chính nó với trọng số cố định, **cùng seed** |
| **AB11** | Giải thích | TreeSHAP (M2) + permutation importance theo khối 24 h, 10 lần lặp; attention của GAT |

## A.6 Experiment specifications

Toàn bộ chạy trên PC của nhóm (RTX 5050, Ryzen 7800X3D, 16 GB RAM), tuần tự, không chạy lại sau khi thấy kết quả.

| # | Thí nghiệm | Nội dung | Số tập / phép so sánh | Thời gian | Trạng thái |
|---|---|---|---|---|---|
| S0 | Luật cơ sở | M0, M0_dir × 6 ô | 6 ô | 561 s | OK |
| S1 | Baselines | M1, M2, M2p × 6 ô | 6 ô | 10.884 s (≈3,0 h) | OK |
| S2 | Đơn nguồn (AB1) | 3 mô hình × 2 cohort × 8 bộ | 288/288 OK | 35.650 s (≈9,9 h) | OK |
| S3 | LOGO + ladder (AB2, AB3) | 216 phép so sánh | 324/324 OK | 28.618 s (≈7,9 h) | OK |
| S4 | Fusion | M4a, M4b | 30 tập, 42 so sánh | 9.325 s (≈2,6 h) | OK |
| S5 | Chuỗi thời gian | M3a, M3b | 24 tập, 30 so sánh | 11.272 s (≈3,1 h) | OK |
| S6 | Đồ thị (AB4) | M5a, M5b, M5x, biến thể trực tiếp | 36 tập, 54 so sánh | 18.115 s (≈5,0 h) | OK |
| S7 | Khái quát hóa | LOEO vs walk-forward vs LOSO | 36 tập, 18 so sánh | 1.972 s (≈33 phút) | OK |
| | **Tổng run1** | | | **≈ 32,3 giờ** | **8/8 stage OK** |
| R1 | Đa seed (AB9) | 6 seed, down + up | — | — | OK, tái lập đạt |
| R2 | Độ dài n = 2 h (AB7) | 4 ô 5coin | — | — | OK |
| R3 | SHAP + hoán vị (AB11) | M2, ô down 24h và down 6h | 2 ô | ≈2 phút + 10.320 s | OK |
| R4 | Attention GAT (AB11) | Terra, SVB | 2 sự kiện | — | OK |
| R5 | Trọng số cạnh động (AB10) | **48 lần huấn luyện**, 4 cổng G1–G4 | 8 ô `all` đủ lực | ≈8,0 h (giai đoạn 2) | OK, G1–G4 đạt |
| AB5 | Split ablation | 3 cách chia × 2 mô hình × 2 ô | — | — | OK, 3 cổng đạt |
| AB6 | Độ nhạy ngưỡng | 0,5 % (3 % bỏ) | 4 ô | — | OK |
| — | Cảnh báo giả/tháng | SPEC §7.2 cần walk-forward | — | — | **CHƯA HOÀN THÀNH**: `sets.csv` của S7 không có cột này và S7 không lưu OOF |

---

# B. Kết quả thí nghiệm với baseline method

## B.1 S0 — Luật cơ sở (M0, M0_dir), cohort `all`

| Ô | M0 `\|lệch\|` | **M0_dir (có hướng)** | CI95 của M0 | Phát hiện sự kiện @FPR1% | Lead trung vị M0 / M0_dir |
|---|---|---|---|---|---|
| down 1h | 0,042 | **0,256** | [0,021; 0,214] | 0,93 | 10 h / 10 h |
| down 6h | 0,130 | **0,341** | [0,060; 0,761] | 0,94 | 6 h / 5 h |
| down 24h | 0,285 | **0,424** | [0,167; 0,767] | 0,94 | 14 h / 19 h |
| up 1h | 0,029 | **0,112** | [0,012; 0,197] | 0,91 | 9,5 h / 14 h |
| up 6h | 0,091 | **0,318** | [0,029; 0,606] | 0,94 | 5 h / 5 h |
| up 24h | 0,240 | **0,501** | [0,080; 0,806] | 0,96 | 19 h / 19 h |

**Phát hiện quan trọng nhất của phần baseline:** một luật ngưỡng trên độ lệch giá đã phát hiện **91–96 % số cụm sự kiện** ở FPR 1 % danh nghĩa, với thời gian báo trước trung vị 5–19 giờ. Biến thể có hướng `M0_dir` gần **gấp đôi** M0 về PR-AUC ở mọi ô. Vì vậy mọi nhận định "hơn luật" ở phần C **phải đọc cùng cột M0_dir**, không chỉ so với M0.

## B.2 S1 — Baseline mô hình học đơn giản (M1) và baseline đồ thị (M5x)

| Ô | M0_dir (luật) | M1 (Logistic) | M5x (XGBoost từng coin) |
|---|---|---|---|
| down 1h | 0,256 | 0,162 | — |
| down 6h | 0,341 | 0,088 | 0,187 |
| down 24h | 0,424 | 0,190 | 0,351 |
| up 1h | 0,112 | 0,052 | — |
| up 6h | 0,318 | 0,422 | 0,348 |
| up 24h | 0,501 | 0,609 | 0,658 |

**Đọc:** M1 **thua cả M0_dir** ở toàn bộ chiều down (0,088 vs 0,341 ở 6 h; 0,190 vs 0,424 ở 24 h) nhưng vượt M0_dir ở chiều up (0,422 vs 0,318; 0,609 vs 0,501) — quan hệ phi tuyến giữa độ lệch giá và nhãn ở chiều down là chỗ mô hình tuyến tính thất bại. M5x (baseline cho RQ3) ngang hoặc hơn M0_dir ở chiều up.

## B.3 AB1 — Baseline đơn nguồn (S2, M2p, cohort `common`, 6 coin)

| Nguồn đơn | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| A (giá, mất cân bằng, CEX–DEX) | 0,281 | **0,457** | 0,354 | **0,683** |
| B (on-chain, dòng tiền, Curve3) | **0,447** | **0,481** | 0,309 | 0,577 |
| C (Aave, Maker, Liquity, Frax) | 0,091 | 0,205 | 0,220 | 0,634 |
| D (oracle, dự trữ) | 0,063 | 0,094 | 0,036 | 0,130 |
| E_macro | 0,009 | 0,019 | 0,002 | 0,007 |
| E_news | 0,005 | 0,021 | 0,289 | 0,460 |
| **S_FULL (178 cột)** | 0,405 | 0,432 | **0,460** | 0,703 |
| Tần suất nền | 0,007 | 0,024 | 0,0009 | 0,004 |

**Đọc:** ở 24 h, **một nhóm đơn lẻ đã ngang hoặc hơn toàn bộ**: A (0,457) và B (0,481) ≥ S_FULL (0,432) ở down; A (0,683) ≈ S_FULL (0,703) ở up. CI chồng lấn hoàn toàn. E_macro ngang tần suất nền → không có tín hiệu riêng. **Đây là dấu hiệu đầu tiên cho thấy hợp nhất đa nguồn không chắc có lợi**, và nó xuất hiện ngay ở tầng baseline trước khi chạy proposed method.

---

# C. Kết quả thí nghiệm ban đầu (preliminary results) với proposed method

Mọi số dưới đây là PR-AUC gộp out-of-fold theo cụm, cohort `all` (7 coin) nếu không ghi khác. **Phạm vi `all` bị artifact LUSD/FRAX**, nên các con số này là *dấu hiệu*, phần kết luận ở mục D dùng 5coin.

## C.1 Tầng 1 — Hợp nhất đa nguồn (M2, M2p, M4a, M4b)

| Mô hình | down 1h | down 6h | down 24h | up 1h | up 6h | up 24h |
|---|---|---|---|---|---|---|
| M0_dir (baseline) | 0,256 | 0,341 | 0,424 | 0,112 | 0,318 | 0,501 |
| **M2 (LightGBM)** | 0,114 | 0,386 | 0,423 | 0,056 | 0,352 | 0,641 |
| **M2p (XGBoost)** | 0,141 | 0,388 | **0,455** | 0,074 | 0,399 | **0,670** |
| M4a (Early fusion) | — | 0,374 | 0,407 | — | 0,336 | 0,642 |
| M4b (Late fusion) | — | 0,246 | 0,288 | — | 0,362 | 0,652 |

Verdict đã đăng ký (so với M0, baseline bắt buộc):

| Ô | Verdict nổi bật |
|---|---|
| down 6h | M2 / M2p: `WEAK_EVIDENCE`; M1: `NO_EVIDENCE` + `NO_LIFT_OVER_RULE` |
| down 24h | M2p: `CONTRIBUTES` (Δ 0,170; CI [−0,148; 0,282] — đạt qua tiêu chí (a)+(c), không qua (b)); M2: `INSUFFICIENT_POWER` |
| up 24h | M2: Δ **+0,401** [0,063; 0,526]; M2p: Δ **+0,430** [0,072; 0,554] → **`CONTRIBUTES`** |
| 1h (cả 2 chiều) | `INSUFFICIENT_POWER` (14–15 hàng dương) |

**Kết quả dương duy nhất của đề tài nằm ở đây:** ô **up 24 h**, mô hình cây hơn cả M0 và M0_dir (0,641–0,670 vs 0,501), CI không chứa 0, và lift này **còn tồn tại trong walk-forward** (xem C.4).

Fusion: M4a vs M2 là `NO_EVIDENCE` ở mọi ô (chênh −0,017 … +0,001). M4b − M2 = **−0,135** [−0,236; +0,006] (down 24 h) và **−0,140** [−0,253; +0,011] (down 6 h): CI chạm 0, \|Δ\| < MDE 0,142 → `NO_EVIDENCE`, **chưa kết luận được hướng**.

## C.2 Tầng 2 — Chuỗi thời gian (M3a TCN, M3b LSTM)

| Mô hình | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| M2 (tham chiếu) | 0,386 | 0,423 | 0,352 | 0,641 |
| M3a (TCN) | **0,078** | 0,335 | 0,362 | 0,576 |
| M3b (LSTM) | **0,171** | 0,405 | 0,314 | 0,607 |

Verdict: ở down 6 h cả hai **thua M2 rõ** — TCN Δ **−0,308**, LSTM Δ **−0,215**, cả hai `NEGATIVE`; TCN còn không hơn luật (−0,051, `NO_LIFT_OVER_RULE`). Chỉ LSTM so với M0 ở up 24 h đạt `CONTRIBUTES` (+0,367) — nhưng đó là so với baseline yếu M0, không phải M2.

**Giới hạn phải nêu:** cấu hình cố định 8 epoch, không early stopping (D13), và số hàng dương ít **có thể là nguyên nhân** thay vì bản chất kiến trúc. Chỉ được báo là "dưới cấu hình đã đăng ký".

## C.3 Tầng 3 — Đồ thị (M5a, M5b) và trọng số cạnh động (R5)

| Mô hình | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| M5x (baseline, không láng giềng) | 0,187 | 0,351 | 0,348 | 0,658 |
| M5a (GraphSAGE) | 0,107 | 0,312 | 0,236 | 0,647 |
| M5b (GAT) | 0,055 | 0,108 | 0,096 | 0,155 |
| M5a_direct (chỉ cạnh trực tiếp) | 0,068 | 0,302 | 0,358 | 0,506 |
| M5b_direct | 0,080 | 0,274 | 0,313 | 0,614 |

**AB9 — ồn giữa seed (R1, 6 seed).** Khoảng ồn PR-AUC của M5a: 0,106 (down 24h), 0,129 (down 6h), 0,041 (up 24h), 0,086 (up 6h). Tái lập đạt: seed k = 0 khớp OOF run1 từng hàng, `max|Δ| = 0`.

| So sánh (6 seed, ô đủ lực ở `all`) | down 24h | down 6h | up 24h | up 6h | Số CONTRIBUTES |
|---|---|---|---|---|---|
| M5a − M5x | −0,085 | −0,045 | −0,005 | −0,080 | **0 / 24** |
| M5b − M5x | −0,215 | −0,146 | −0,487 | −0,255 | 0 / 24 (ỔN ĐỊNH_CÓ_HẠI 3/4 ô) |

**AB10 — trọng số cạnh động (R5, 48 lần huấn luyện).** ΔPR-AUC (bản động − bản trọng số cố định, **cùng seed**) nằm trong **−0,022 … +0,020** ở cả 8 ô `all` đủ lực, so với khoảng ồn seed 0,041–0,129 → **0 CONTRIBUTES, 0 NEGATIVE**; ở 5coin và 4conn **16/16 ô KHÔNG ĐỦ LỰC**; không hơn M5x. Ở ô up 6 h trung bình 6 seed đạt +0,0198 (M5b_dyn) và +0,0200 (M5a_dyn) — chạm ngưỡng thực tiễn 0,02 của tiêu chí (c), nhưng theo **từng seed** chỉ 1/6 và 2/6 seed đạt ≥ 0,02, và cổng MDE hạ tất cả xuống `INSUFFICIENT_POWER`.

**Kiểm lan truyền thật (Terra → USDT, down 24 h, FPR 1 %):** M5a bắt **0/24** hàng dương của USDT ở cả 6 seed; M5b 10–17/24; **M5x 15–17/24; M2 16/24; M0_dir 14/24** → mô hình đồ thị không bắt được điều mà mô hình không-đồ-thị và luật đã bắt.

**Attention (R4):** trọng số attention của M5b gần đều ≈ 1/3 giữa DAI/USDC/USDT; hiệu "sự kiện − nền" là **−0,014 … −0,024** → không tập trung vào cạnh có nghĩa kinh tế như giả thuyết.

## C.4 Khái quát hóa (S7, M2) — kiểm chứng quan trọng nhất của proposed method

| Ô | LOEO (chính) | Walk-forward | LOSO | Verdict M2 vs M0 (LOEO / WF / LOSO) |
|---|---|---|---|---|
| down 6h | 0,386 | 0,218 | 0,068 | WEAK / **CONTRIBUTES (+0,177)** / INSUFF. |
| down 24h | 0,423 | 0,149 | **0,008** | INSUFF. / INSUFF. / **NEGATIVE (−0,147)** |
| up 6h | 0,352 | 0,228 | 0,003 | WEAK / WEAK / INSUFF. |
| up 24h | 0,641 | 0,356 | **0,001** | **CONTRIBUTES (+0,401)** / **CONTRIBUTES (+0,300)** / INSUFF. |

Phát hiện sự kiện của M2 (LOEO / WF / LOSO): down 24 h 0,94 / 0,92 / 0,44; up 24 h 0,93 / 0,89 / **0**.

**Hai kết luận:** (1) walk-forward thấp hơn LOEO **0,124–0,285** PR-AUC → LOEO lạc quan hơn triển khai thật, con số nên dùng khi nói về hiệu năng vận hành là walk-forward; (2) **LOSO sụp về tần suất nền** → mô hình học đặc điểm riêng từng coin và **không khái quát sang stablecoin chưa thấy**.

## C.5 AB5 — Split ablation: kết quả mạnh nhất của đề tài

| Cách chia (cùng M2, cùng dữ liệu, chấm trên cùng tập hàng) | PR-AUC down 24h | PR-AUC down 6h | `same_event_leak_frac` |
|---|---|---|---|
| **Ngẫu nhiên theo dòng** (giống hai bài tham khảo) | **0,992** [0,977; 0,999] | **0,918** | **99,6 %** (94,3 % ở 6 h) |
| Khối 14 ngày, purge + embargo | ≈ mức LOEO | ≈ mức LOEO | thấp |
| **LOEO** (giao thức chính) | **0,423** [0,153; 0,765] | **0,386** | **0** |
| LOSO | 0,008 | 0,068 | 0 |

Quy tắc đọc đặt trước: "cận dưới CI95 của ngẫu nhiên > cận trên CI95 của LOEO → CLEAR; CLEAR cả hai ô → SUPPORTED". Kết quả: **CLEAR ở cả hai ô → SUPPORTED**.

**Hai điều kiểm soát làm kết quả này đáng tin:** (i) khối 14 ngày dùng **cỡ train tương đương** chia ngẫu nhiên nhưng PR-AUC vẫn ở mức LOEO → cỡ tập train không giải thích được khác biệt; (ii) M0_dir là luật không học nên PR-AUC phải giống nhau giữa các cách chia — đã kiểm, lệch < 1e-3.

**Diễn giải được phép:** trên dữ liệu và mô hình của đề tài, chia ngẫu nhiên theo dòng cho PR-AUC cao hơn hẳn, **đi cùng** việc 99,6 % hàng dương của test có hàng dương cùng (coin, onset) nằm trong train. **Không được nói** "Lee et al. bị rò rỉ" — nhóm không có dữ liệu của họ để kiểm.

## C.6 Hiệu chỉnh xác suất (RQ2-E4)

| Ô | Phạm vi | N | dương | Brier | **BSS** | ECE |
|---|---|---|---|---|---|---|
| down 24h | `all` | 9.446 | 244 | 0,0195 | +0,22 | 0,0200 |
| down 24h | **5coin** | 9.318 | 144 | 0,0154 | **−0,01** | 0,0149 |
| down 6h | **5coin** | 9.336 | 36 | 0,0038 | **+0,01** | 0,0037 |
| up 24h | **5coin** | 69.522 | 71 | 0,001070 | **−0,049** | 0,000429 |
| up 6h | **5coin** | 70.274 | 18 | 0,000256 | **+0,0009** | 0,000103 |

**Đọc:** ở phạm vi chính 5coin, **xác suất do M1/M2/M2p trả ra không tốt hơn dự báo bằng tần suất nền** (BSS −0,25 … +0,03). Nguyên nhân cụ thể đã định lượng: mô hình **dự báo thấp hơn thực tế ~30 lần** (5coin down 24 h: xác suất trung bình 0,00052 so với tần suất thật 0,01545). Đã dựng 4 biểu đồ reliability (bin đều số lượng, trục log) trong `docs/figures/`.

---

# D. So sánh cơ bản giữa baseline method và proposed method

## D.1 So sánh trực tiếp ở phạm vi `all` (7 coin — chỉ là dấu hiệu)

| Tầng của proposed method | Đối thủ baseline | ΔPR-AUC (tốt nhất → xấu nhất theo ô) | Verdict |
|---|---|---|---|
| M2p vs luật M0 | M0 | +0,430 (up 24h) … +0,170 (down 24h) | `CONTRIBUTES` ở up 24h và down 24h |
| M2 vs **luật có hướng M0_dir** | **M0_dir** | +0,140 (up 24h); **−0,001 … +0,045** ở 3 ô còn lại | Chưa kiểm định thống kê trong S1 (chỉ điểm ước lượng) |
| M4a (early fusion) vs M2 | M2 | −0,017 … +0,001 | `NO_EVIDENCE` mọi ô |
| M4b (late fusion) vs M2 | M2 | −0,140 … +0,011 | `NO_EVIDENCE` (CI chạm 0) |
| M3a/M3b (TCN/LSTM) vs M2 | M2 | **−0,308** (TCN down 6h), −0,215 (LSTM down 6h) | **`NEGATIVE`** |
| M5a (GraphSAGE) vs M5x | M5x | −0,005 … −0,085 (6 seed) | **0/24 `CONTRIBUTES`** |
| M5b (GAT) vs M5x | M5x | −0,146 … −0,487 | `NEGATIVE` 3/4 ô |
| M5a_dyn/M5b_dyn vs bản tĩnh | chính nó | −0,022 … +0,020 (ồn seed 0,041–0,129) | 0 `CONTRIBUTES`, 0 `NEGATIVE` |

## D.2 So sánh ở phạm vi chính 5coin — câu trả lời thật

| Nhãn / cấu hình | Số ô đủ lực | ΔPR-AUC (M2 − M0_dir) | Verdict |
|---|---|---|---|
| 5coin, nhãn 1 % | **0/4** (mỗi ô chỉ 3–4 cụm dương) | — | `KHÔNG ĐỦ LỰC` |
| 5coin, nhãn 0,5 % | **4/4** (7–8 cụm: 67/8, 275/8, 81/7, 300/7 hàng dương/cụm) | **âm ở cả 4 ô: −0,052 … −0,091**; cận trên CI ≤ 0,043 | `NO_EVIDENCE` × 3, `INSUFFICIENT_POWER` × 1 |
| 5coin, sự kiện dài ≥ 2 h (AB7) | 4/4 (6 cụm, MDE 0,163) | 0 `CONTRIBUTES` | không đổi |
| 5coin, LOGO nhóm A (AB2) | 4 ô | +0,015 … +0,126, **dưới MDE 0,142–0,151** | không `CONTRIBUTES` |
| 5coin, LOGO nhóm B (AB2) | 4 ô | −0,042 (down 24h), +0,075 (down 6h) | không `CONTRIBUTES` |
| 5coin, GNN (AB9, AB10) | 0 ô ở R5 | — | 16/16 `KHÔNG ĐỦ LỰC` |

**So sánh ở điểm vận hành (5coin, down 24 h, "FPR 1 %" danh nghĩa):**

| Mô hình | Recall hàng | **FPR thực đo** | F1 | Đọc |
|---|---|---|---|---|
| **M0_dir (baseline)** | 0,444 | **2,08 %** | **0,321** | Ít cảnh báo giả nhất, F1 cao nhất |
| M2 (proposed) | 0,479 | **4,85 %** | 0,210 | +0,035 recall nhưng **2,3× cảnh báo giả** |
| M2p (proposed) | 0,493 | 3,65 % | 0,258 | — |

"FPR 1 %" là **danh nghĩa** (θ chọn trên validation). FPR thực trên tập chấm `matchedU` (toàn hàng âm "khó" trong vùng ±7 ngày quanh sự kiện) là **1,8–6 %**. Hệ quả: so recall giữa luật và M2 ở "FPR 1 %" **không phải so ở cùng FPR**.

## D.3 Bảng tổng hợp: proposed method hơn baseline ở đâu?

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Hơn ở phạm vi `all`? | **Có, một ô: up 24 h** | M2 0,641 / M2p 0,670 vs M0_dir 0,501; CI không chứa 0; còn giữ trong walk-forward (+0,300) |
| Hơn ở phạm vi chính 5coin? | **Không** | Δ âm ở 4/4 ô đủ lực (nhãn 0,5 %), F1 thấp hơn luật, FPR thực cao hơn 2,3× |
| Hợp nhất đa nguồn hơn đơn nguồn? | **Không chứng minh được** | Một nhóm đơn (A hoặc B) ≥ S_FULL ở 24 h; M4a ≈ M2; M4b ≤ M2 |
| Chuỗi thời gian bắt quan hệ trễ? | **Không, dưới cấu hình đã đăng ký** | TCN/LSTM `NEGATIVE` ở down 6 h |
| Đồ thị giúp dự báo lan truyền? | **Không có bằng chứng** | 0/24 `CONTRIBUTES`; Terra→USDT M5a bắt 0/24 |
| Trọng số cạnh động giúp? | **Không phân biệt được với ồn seed** | Δ trong −0,022…+0,020 vs ồn 0,041–0,129 |
| Xác suất hiệu chỉnh tốt hơn? | **Không** | BSS ≈ 0 ở 5coin; dự báo thấp hơn thực tế ~30× |
| Khái quát sang coin chưa thấy? | **Không** | LOSO về tần suất nền (0,001–0,008 ở 24 h) |

## D.4 Kết luận của giai đoạn này và nguyên nhân gốc

**Kết luận.** Proposed method (đa nguồn + chuỗi + đồ thị) **không vượt được baseline luật `M0_dir`** ở phạm vi kết luận chính, và không có bằng chứng rằng thêm nguồn, thêm cấu trúc thời gian hay thêm cấu trúc đồ thị cải thiện dự báo. Kết quả dương duy nhất là ô up 24 h ở phạm vi `all`, và phạm vi đó bị artifact LUSD/FRAX (183/254 hàng dương up 24 h thuộc LUSD).

**Nguyên nhân gốc đã định lượng, không phải phỏng đoán:** cần ≈ **55 cụm khủng hoảng** để phát hiện hiệu ứng cỡ 0,1 PR-AUC; bộ dữ liệu có **8** ở `all` và **4** ở 5coin. Đây là trần dữ liệu của bài toán (depeg là sự kiện hiếm), không phải lỗi cấu hình mô hình. Phần lớn verdict `INSUFFICIENT_POWER` là hệ quả trực tiếp của con số đó.

**Giá trị của giai đoạn này nằm ở ba điểm, không nằm ở một bộ dự báo chạy được:**

| # | Đóng góp | Giới hạn kèm theo |
|---|---|---|
| 1 | **Đo được mức thổi phồng do cách chia dữ liệu**: cùng mô hình và dữ liệu, chia ngẫu nhiên theo dòng cho PR-AUC 0,992 còn chia theo cụm sự kiện cho 0,423, kèm `same_event_leak_frac` = 99,6 % | Một seed, phạm vi `all`; 5coin cùng hướng nhưng không đủ lực. Không kết luận về các nghiên cứu khác |
| 2 | **Phát hiện hai bẫy trong dữ liệu**: (a) LUSD/FRAX có nhóm A rất mỏng và tỉ lệ dương cao bất thường → làm sai lệch mọi số ở `all`; (b) `C_aave_supply_chg_24h` đứng đầu SHAP nhưng hoán vị ≈ 0, vì FRAX/LUSD/UST thiếu 100 % cột Aave nên **mô hình dùng "thiếu dữ liệu" để nhận ra coin hay sập** (tỉ lệ dương 0,449 % khi NaN vs 0,019 % khi có giá trị) | Hoán vị chỉ đo được ở 2 fold (down 6 h) và 5 fold (down 24 h) |
| 3 | **Định lượng được giới hạn thống kê của bài toán** (8 cụm vs ≈ 55 cần thiết), biến "không kết luận được" từ một lời bào chữa thành một con số kiểm chứng được | Tính với sd ΔAUC theo cụm = 0,143, cố định trước khi chạy |

## D.5 Backup plan đã kích hoạt (theo mục 7 của Mini Proposal gốc)

Kết quả âm đã được dự liệu. Các hành động đã thực hiện thay vì đổi mô hình để lấy số đẹp:

| Tình huống | Hành động đã làm |
|---|---|
| Proposed method không hơn baseline | Giữ nguyên kết luận, báo cáo verdict thật; **không** chỉnh siêu tham số sau khi thấy kết quả (SPEC §15) |
| Nghi mô hình thua vì cấu hình, không vì kiến trúc | Khai báo rõ D13 (8 epoch, không early stopping) trong mọi kết luận về TCN/LSTM/GAT; chỉ báo "dưới cấu hình đã đăng ký" |
| Nghi kết quả GNN do may/rủi seed | Chạy AB9 (6 seed) → đo được khoảng ồn 0,041–0,129 và đặt nó làm ngưỡng diễn giải |
| Nghi kết quả phụ thuộc ngưỡng/định nghĩa nhãn | Chạy AB6 (0,5 %) và AB7 (n = 2 h) → kết luận không đổi |
| Nghi phạm vi `all` bị artifact | Chạy AB8 → tách 5coin làm phạm vi chính, `all` chỉ tham khảo |
| Cần một kết quả có giá trị để báo cáo | Chuyển trọng tâm sang AB5 (split ablation) và phân tích sức mạnh thống kê — cả hai đều cho kết quả kiểm chứng được |

## D.6 Việc còn lại

| Việc | Trạng thái |
|---|---|
| Cảnh báo giả/tháng (cột đã đăng ký của bảng RQ2-E4) | **Chưa hoàn thành**: cần walk-forward, nhưng `sets.csv` của S7 không ghi cột này và S7 không lưu OOF. Là phần duy nhất của bảng đó không hoàn thành |
| LOSO cho mô hình đồ thị | Chưa chạy (LOSO chỉ cho M2) → hướng mở rộng |
| R-GCN trên đồ thị đã có | Không làm; mã run1 dùng ma trận kề đồng nhất → hướng mở rộng |
| Bridge, nhóm holder trong đồ thị | Không có dữ liệu → khai báo là giới hạn |
| Đóng băng thí nghiệm | Tag `freeze-ai-ml-2026-11-24` trên repo `depegguard-ml` |

---

## Nguồn số (truy xuất được)

Kết quả: `data/evaluation/train_v2/run1/S0_rule` … `S7_generalization` (mỗi stage có `report.md`, `sets.csv`, `comparisons.csv`, `calibration.csv`, `reliability.csv`, `per_fold.csv`, `per_coin.csv`, `per_type.csv`, `operating_points.csv`, `STAGE_DONE.json` với SHA256 từng CSV). Hậu kiểm: `research/s6_multiseed/`, `research/s6_dyn/out_score{,_up}/`, `research/split_ablation/out/`, `research/threshold_sensitivity/`, `research/duration_sensitivity/`, `research/explain_s8/`, `research/post_hoc_tables/out/`, `docs/post_hoc/`.
Tài liệu: `TRAIN_V2_SPEC_PREREG_2026-11-02`, `SPEC_DECISIONS_2026-11-04`, `BAO_CAO_KET_QUA_TRAIN_V2_S0_S7_2026-11-07`, `KET_QUA_SPLIT_ABLATION_2026-11-09`, `BAO_CAO_S6_DA_SEED_2026-11-11`, `BAO_CAO_DYN_GNN_R5_2026-11-13`, `BANG_DIEM_GIA_THUYET_2026-11-13_FINAL`, `BANG_DOI_CHIEU_DO_THI_VOI_DE_2026-11-14`.
