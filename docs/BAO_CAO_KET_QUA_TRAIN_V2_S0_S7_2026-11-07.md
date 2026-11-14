# Báo cáo kết quả huấn luyện và đánh giá TRAIN v2 (S0 → S7) trên dữ liệu thật XY v4.10

> **ĐÍNH CHÍNH 2026-11-11 (đọc trước):** số liệu trong báo cáo này đúng với nguồn run1, nhưng một số **diễn giải** và danh sách "chưa làm" đã lỗi thời sau các phân tích post-hoc (S8, split ablation, độ nhạy ngưỡng, LOGO 5coin, P3, S6 cạnh UST). Đáng chú ý: "up 24h là lift rõ" và "A, B mang thông tin" chỉ đúng ở phạm vi `all` (bị artifact LUSD/FRAX); ở 5coin không có bằng chứng. Xem `claude/dinh_chinh_cac_bao_cao_cu_2026-11-11.md` và `bang_diem_gia_thuyet_2026-11-11.md`.

**Dự án:** DepegGuard — cảnh báo sớm mất neo stablecoin đa nguồn (Bài tập 10)
**Run:** `run1` · chế độ `real` · seed `20261103` · n_boot = 1000
**Ngày lập báo cáo:** 2026-11-07
**Người thực hiện:** Claude (thực hiện + tự rà soát) theo ủy quyền của Minh (Nguyễn Nhật Minh, UIT). Minh chạy các lệnh trên PC của mình.
**Dữ liệu:** `xy_1h_candidate_v4_10_news_v1_2.parquet`, SHA256 `6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396`
**Giao thức:** `TRAIN_V2_SPEC_PREREG` r2 (đăng ký trước) + Addendum quyết định D1–D14.

> **Lưu ý trung thực đặt lên đầu:** Codex cross-check đã bị bỏ (waived). Mọi bước rà soát (mã nguồn, pipeline, dữ liệu, GOLD) do chính Claude thực hiện, **không độc lập**. GOLD được ký theo ủy quyền của Minh *trước* khi chạy kiểm tra nội dung dữ liệu (thứ tự này đã được ghi nhận, kiểm tra sau đó không phát hiện lý do thu hồi). Báo cáo này không phải kết quả đã được kiểm chứng độc lập.

---

## 0. Tóm tắt điều hành

**Việc đã làm.** Chạy đủ 8 giai đoạn S0→S7 trên dữ liệu thật (6 ô nhãn chính × 7 stablecoin × 164 đặc trưng + 14 cờ thiếu), gồm luật cơ sở, hồi quy logistic, LightGBM, XGBoost, đặc trưng từng nguồn, bỏ-từng-nhóm và thang cộng dồn, hợp nhất sớm/muộn, TCN/LSTM, GraphSAGE/GAT, và các kiểu chia khác (walk-forward, leave-one-stablecoin-out). Tổng thời gian tính ≈ 32,3 giờ trên PC của Minh (RTX 5050, Ryzen 7800X3D). Không có lỗi, không có tập nào bị bỏ (S0–S7: mọi tập `OK`).

**Kết quả chính (một đoạn).** Mô hình cây (LightGBM `M2`, XGBoost `M2p`) có lift rõ so với luật cơ sở `|độ lệch giá|` ở **một ô duy nhất: tăng giá (`up`) sau 24 giờ** (PR-AUC ≈ 0,64–0,67 so với 0,24; khoảng tin cậy không chứa 0), và lift này còn tồn tại khi đánh giá bằng walk-forward. Ở các ô còn lại lift có hướng dương nhưng khoảng tin cậy rộng, và **so với luật có hướng (`M0_dir`) — baseline phụ đã đăng ký ở D7 — lift gần như biến mất ở 3 trong 4 ô 6h/24h**. Thông tin dự báo tập trung ở nhóm A (giá) và B (on-chain); hợp nhất đa nguồn, chuỗi thời gian và đồ thị **không** chứng minh được lợi ích thêm so với một mô hình cây trên toàn bộ cột. Mô hình **không khái quát hóa sang stablecoin chưa thấy** (LOSO: PR-AUC rơi về mức tần suất nền ở 24h). Ô 1 giờ không kết luận được ở mọi stage.

**Mức độ kết quả (nói thẳng).** Đây là kết quả *trung thực, có phương pháp chặt, chủ yếu mang tính âm tính hoặc không kết luận được* — không phải kết quả "mô hình tốt". Giá trị của nó nằm ở: (1) tín hiệu có thật nhưng hẹp, (2) bằng chứng rằng thêm nguồn/độ phức tạp không giúp trong điều kiện dữ liệu hiếm sự kiện, (3) cảnh báo rằng cách chia LOEO lạc quan hơn walk-forward và LOSO. Chỉ có 8–25 cụm khủng hoảng được đánh giá, nên mọi kết luận có độ bất định lớn.

| Câu hỏi | Trả lời ngắn | Mức bằng chứng |
|---|---|---|
| RQ1: nguồn nào có tín hiệu cảnh báo sớm tốt nhất? | Nhóm A (giá/mất cân bằng/CEX–DEX) và B (on-chain/dòng tiền/Curve). C, D, E_macro, E_news không chứng minh được đóng góp riêng. | Trung bình (down 6h rõ; các ô khác không phân biệt được) |
| RQ2: đa nguồn có hơn đơn nguồn không? | Không chứng minh được. Hợp nhất sớm/muộn ≈ hoặc < M2; một nhóm đơn (A hoặc B) gần bằng toàn bộ. | Trung bình–thấp |
| RQ3: đồ thị/lan truyền và khái quát hóa | Đồ thị không giúp; mô hình không khái quát sang coin mới; khái quát theo thời gian chỉ giữ được một phần. | Trung bình (kết luận âm tính khá nhất quán), nhưng thiếu phân tích sự kiện Terra/SVB |

---

## 1. Mục tiêu và câu hỏi nghiên cứu

Xây dựng và đánh giá mô hình cảnh báo sớm mất neo (depeg) cho stablecoin ở ba tầm nhìn 1 giờ, 6 giờ, 24 giờ, cho hai chiều (giảm / tăng), bằng dữ liệu đa nguồn.

- **RQ1** — Nhóm nguồn dữ liệu nào đóng góp tín hiệu cảnh báo sớm tốt nhất? (đơn nguồn, bỏ-từng-nhóm, thang cộng dồn, khác biệt theo loại stablecoin).
- **RQ2** — Mô hình đa nguồn có tốt hơn đơn nguồn không? (hợp nhất sớm/muộn, hiệu chỉnh xác suất, khái quát hóa theo sự kiện / coin / thời gian).
- **RQ3** — Cấu trúc đồ thị (lan truyền giữa các coin) có cải thiện dự báo và cho phép diễn giải lan truyền không?

---

## 2. Dữ liệu

### 2.1 Bộ dữ liệu XY v4.10
- 312.396 hàng theo giờ, 7 stablecoin (DAI, FRAX, LUSD, USDC, USDT, USDe, UST), từ 2017-03-29 đến 2026-06-30.
- 164 đặc trưng số + 14 cờ thiếu (`*_missing`). Hai cột `A_cexdex_now_gap` và `A_cexdex_now_dev_abs` bị loại theo quy tắc (thời điểm khả dụng muộn hơn thời điểm dự báo).
- Sáu nhóm nguồn: **A** (giá, mất cân bằng, CEX–DEX), **B** (on-chain, dòng tiền, Curve 3pool), **C** (Aave, Maker, Liquity, Frax), **D** (oracle, dự trữ), **E_macro** (FRED), **E_news** (tin tức GDELT).
- Nhãn: `R_n1_1pct_{down,up}` × horizon {1h, 6h, 24h} = **6 ô chính**; nhãn = "có onset vượt ngưỡng 1% trong (t, t+h]". Chỉ dùng hàng đủ điều kiện (`main_eligible`, `elig_*`, y ≠ −1, không `ev_state`).
- Phạm vi kết luận chính: **từ 2021-01-01** (lý do: tin tức chỉ có từ 2021; trước 2021 phần lớn sự kiện là USDT chỉ có nhóm A).

### 2.2 Quy mô sự kiện (cấu trúc dữ liệu, không phải kết quả mô hình)

| Ô | Hàng đủ điều kiện (toàn kỳ) | Hàng dương toàn kỳ | Hàng dương từ 2021 | Cụm dương từ 2021 |
|---|---|---|---|---|
| down 1h | 209.739 | 37 | 14 | 8 |
| down 6h | 199.441 | 209 | 70 | 8 |
| down 24h | 188.011 | 803 | 244 | 8 |
| up 1h | 207.896 | 69 | 15 | 10 |
| up 6h | 199.062 | 396 | 60 | 15 |
| up 24h | 189.104 | 1.485 | 254 | 25 |

Số onset toàn kỳ: 42 (down), 172 (up). Từ 2021 chỉ có **8 cụm hệ thống** cho chiều down: Terra 05/2022 (FRAX, LUSD, USDT, UST), SVB 03/2023 (DAI, FRAX, LUSD, USDC) và 6 cụm một coin (LUSD ×4, USDT 11/2022, USDe 10/2025). LUSD chiếm 8/16 onset.

### 2.3 Kiểm tra chất lượng dữ liệu (2026-11-05, tự rà soát)
- Cấu trúc sạch: 0 hàng trùng, 0 khoảng trống > 1 giờ trong từng coin.
- Nhãn tính lại độc lập từ `ev_onset`: 0 hàng lệch ở cả 6 ô.
- Thiếu dữ liệu nhiều và có cấu trúc: NaN trung bình 54,6%; 58/164 cột NaN > 80%. Không điền 0.
- Cờ `B_curve_imbal_3pool_missing` bị null ở 13.598 hàng (USDe, UST) thay vì 1 — không rò rỉ, đã thử với mô hình, ghi nhận là giới hạn.
- Sàng lọc rò rỉ (AUC đơn biến cực đoan): 36 cặp cột×ô bị gắn cờ, đều giải thích được (độ lệch giá hiện tại là cơ sở của nhãn; B_flow tập trung ở 1–2 đợt căng thẳng; C_maker là đại diện thời kỳ). Không thấy bằng chứng rò rỉ thời điểm. Không dùng để loại/thêm đặc trưng.
- Giới hạn của kiểm tra: tự làm, không độc lập; không kiểm thời điểm khả dụng từng cột (dựa G1); AUC đơn biến không bắt rò rỉ đa biến.
- Phủ nguồn theo coin không đồng đều (ví dụ: UST không có nhóm C và D; LUSD/FRAX có nhóm A rất mỏng 12–16% và gần như không có tin; USDe/UST không có dự trữ).

### 2.4 Dữ liệu còn thiếu (đã biết)
- **Pool thanh khoản UST và USDe** (ví dụ UST–3CRV) chưa được thu thập (khoảng trống thu thập, không phải không tồn tại). Hệ quả: trong đồ thị lan truyền UST bị cô lập; cạnh gián tiếp qua metapool chỉ có cho LUSD/FRAX.
- Sổ lệnh L2, dòng tiền cá voi/sàn chi tiết, dự trữ USDe/UST: không có nguồn công khai dùng được → giới hạn.

---

## 3. Thiết kế thực nghiệm (cách thực hiện)

### 3.1 Nguyên tắc đăng ký trước (SPEC §15)
Đóng băng trước khi chạy: ô nhãn, ngưỡng, horizon, cách chia, danh sách đặc trưng (allowlist), siêu tham số, metric, `θ_alert`. **Cấm** thay đổi sau khi thấy kết quả; không chạy giai đoạn cao hơn trước khi đọc báo cáo giai đoạn thấp hơn. Mọi thay đổi (nếu có) phải gắn nhãn `exploratory`. Cấu hình lưu ở `configs/train_v2_config.json` (trạng thái `PRE_GOLD_FROZEN`) và có SHA/manifest.

### 3.2 Hai mô hình riêng cho hai chiều
`down` và `up` huấn luyện và đánh giá **riêng** (cơ chế khác nhau: flight-to-safety so với mất niềm tin). Không gộp `|lệch|`.

### 3.3 Chỉ tiêu đánh giá
- **PR-AUC** (chính, vì lớp dương cực hiếm); ROC-AUC phụ.
- Recall tại FPR 1% và 5%; precision; cảnh báo giả/tháng.
- **Thời gian báo trước** (trung vị, p25, p75; chỉ tính sự kiện phát hiện sớm).
- Brier, ECE (10 bin), biểu đồ độ tin cậy (reliability).
- Tỉ lệ phát hiện sự kiện (event detection rate).
- **Khoảng tin cậy:** bootstrap theo cụm (1.000 lần, ghép cặp khi so sánh), không bootstrap theo hàng.

### 3.4 Các mô hình (siêu tham số cố định trước)

| Mã | Mô hình | Ghi chú cấu hình |
|---|---|---|
| M0 | Luật `|A_dev_signed| ≥ θ` | Baseline bắt buộc, thiếu → điểm −1. Biến thể M0_dir_down (dấu −), M0_dir_up (dấu +) là baseline phụ (D7) |
| M1 | Logistic Regression | C = 1, cắt đuôi 0,1–99,9%, điền trung bình train + cột `__isna`, chuẩn hóa theo fold (D9) |
| M2 | LightGBM | 200 cây, lr 0,05, 15 lá, min_child 50, subsample/colsample 0,8, giữ NaN, không early stopping |
| M2p | XGBoost | 200 cây, lr 0,05, depth 4, subsample/colsample 0,8, giữ NaN, không early stopping |
| M4a | Early fusion | M2 trên toàn bộ cột + cột `EF_has_<nhóm>` |
| M4b | Late fusion | M2 theo từng nhóm → meta M1 trên logit OOF (CV nội bộ 4 phần, purge/embargo 24h); thiếu modality → điền trung bình + `__isna` (D12) |
| M3a / M3b | TCN / LSTM | Cửa sổ 24 giờ cùng coin, 8 epoch cố định, lr 1e-3, batch 512, dropout 0,1, hidden 32, không early stopping (D13) |
| M5a / M5b | GraphSAGE / GAT | 2 lớp, hidden 32, 2 head, dropout 0,2, 8 epoch cố định; đồ thị chính gồm cả cạnh gián tiếp (D14) |
| M5x | XGBoost từng coin | Baseline RQ3-E1, không dùng láng giềng |
| M5a_direct / M5b_direct | Đồ thị chỉ cạnh trực tiếp | Độ nhạy D14 |
| M3c, M5c | TFT / T-GNN | **Không làm** (`SKIPPED_INSUFFICIENT_POWER`, D13) |

### 3.5 Cách chia dữ liệu và chống rò rỉ
- **LOEO (chính):** mỗi fold = một cụm hệ thống xuyên coin (cụm 72 giờ). Test = mọi coin trong [onset đầu − 7 ngày, onset cuối + 7 ngày]; train loại vùng đó cộng **purge 24h + embargo 24h**. Từ 2021 có 8 fold (down).
- **Validation:** các khối 30 ngày chọn ngẫu nhiên (≈20% phần train), phân tầng để bảo đảm có hàng dương khi đủ cụm. Dùng để: (i) chọn ngưỡng `θ_alert` ở FPR ≤ 1% từ hàng âm của validation; (ii) hiệu chỉnh Platt (chỉ khi cần); (iii) đóng băng trước khi chạm test. Mô hình cây dùng số cây cố định, không early stopping.
- **Walk-forward:** test 90 ngày liên tiếp, train mở rộng tối thiểu 365 ngày, bước 90 ngày; vai trò chính là mô tả độ ổn định theo thời gian và gánh nặng cảnh báo (D4).
- **LOSO:** test = một coin, train loại hàng dương cùng cụm hệ thống (D5); kết luận về "khái quát hóa sang coin lạ" chỉ ở mức `WEAK_EVIDENCE` theo thiết kế.
- **Kết quả chính = dự đoán out-of-fold gộp từ mọi fold + bootstrap theo cụm (D3, sửa SPEC §13):** fold có < 10 hàng dương test vẫn được giữ (gắn `INSUFFICIENT_POS`), không bỏ sự kiện. Điểm số giữa các fold chưa chắc cùng thang → PR-AUC gộp phải đọc kèm ghi chú này.
- **Fit chỉ trên train của fold:** scaler, imputer, hiệu chỉnh, `θ_alert`.
- **Cohort:** `all` (mọi hàng đủ điều kiện) và `dev_notna` (hàng có `A_dev_signed`, D8). Phân tích đơn nguồn có hai cohort `own` (mọi coin có dữ liệu nhóm đó) và `common` (6 coin có đủ dữ liệu mọi nhóm, loại UST); **kết luận lấy từ `common`** (D10).

### 3.6 Quy tắc phán quyết (verdict)
Bootstrap theo cụm cho ΔPR-AUC. "Tam giác bằng chứng": (a) ΔPR-AUC trung vị theo cụm > 0; (b) CI95 không chứa 0; (c) lead time tăng ≥ 1h hoặc PR-AUC tăng ≥ 0,02 hoặc ECE giảm ≥ 0,02. MDE (hiệu tối thiểu phát hiện được, độ lệch chuẩn ΔAUC theo cụm = 0,143): 8 cụm ≈ 0,142; 15 cụm ≈ 0,104; 25 cụm ≈ 0,080. Nhãn:
- `CONTRIBUTES` — đủ ≥ 2/3 tiêu chí và hiệu vượt MDE.
- `WEAK_EVIDENCE` — chỉ 1 tiêu chí đạt ở mức đáng kể.
- `NO_EVIDENCE` — không tiêu chí nào đạt.
- `NEGATIVE` — hiệu âm có ý nghĩa.
- `INSUFFICIENT_POWER` — hiệu nhỏ hơn MDE hoặc quá ít cụm dương/hàng dương để kết luận (ô 1h mặc định thuộc loại này).
(Mô tả tóm tắt; quy tắc chính xác nằm trong mã `train_v2/metrics`.)

### 3.7 Cách chạy kỹ thuật (pipeline)
- Mã: `scripts/run_train_v2.py` + `train_v2/pipeline/` (bộ điều khiển, các stage `S0_rule` … `S7_generalization`). Lệnh chạy thật: `python scripts/run_train_v2.py --mode real --stage <STAGE> --run-id run1`.
- Cơ chế an toàn: kiểm tra trước khi chạy thật (dấu GOLD có SHA của XY, cấu hình khớp, manifest khớp); mỗi stage chỉ chạy khi stage trước đã xong (`STAGE_DONE.json`); không ghi đè; băm cây mã `.py` — nếu mã đổi giữa chừng thì các stage sau bị chặn; lưu từng ô (`CELL_DONE.json`) để chạy lại tiếp tục được; chế độ thật cấm các tham số rút gọn (`--quick`, `--n-boot`…).
- Kiểm thử: 262 test nhanh + 11 test chậm (chạy dữ liệu giả S0–S7) đều qua trước khi chạy dữ liệu thật; có test chống rò rỉ.
- Thời gian tính mỗi stage (PC của Minh):

| Stage | Nội dung | Thời gian |
|---|---|---|
| S0 | Luật M0 (+ M0_dir) | 561 s (≈ 9 phút) |
| S1 | M1, M2, M2p | 10.884 s (≈ 3,0 giờ) |
| S2 | Đơn nguồn (3 mô hình × 2 cohort × 8 bộ) | 35.650 s (≈ 9,9 giờ) |
| S3 | Bỏ-từng-nhóm + thang cộng dồn | 28.618 s (≈ 7,9 giờ) |
| S4 | Hợp nhất sớm/muộn | 9.325 s (≈ 2,6 giờ) |
| S5 | TCN, LSTM | 11.272 s (≈ 3,1 giờ) |
| S6 | GraphSAGE, GAT, M5x, biến thể trực tiếp | 18.115 s (≈ 5,0 giờ) |
| S7 | Walk-forward, LOSO | 1.972 s (≈ 33 phút) |
| **Tổng** | | **≈ 116.400 s ≈ 32,3 giờ** |

---

## 4. Kết quả theo giai đoạn

*Quy ước:* PR-AUC gộp theo cụm (cohort `all` nếu không ghi khác), `CI` = bootstrap theo cụm. Tần suất nền (prevalence) là mức PR-AUC của một dự báo ngẫu nhiên: down 6h ≈ 0,007; down 24h ≈ 0,024; up 6h ≈ 0,0009; up 24h ≈ 0,004.

### 4.1 S0 — Luật cơ sở

| Ô | M0 `|A_dev|` | M0_dir (có hướng) | CI95 M0 | Phát hiện sự kiện @FPR1% | Lead trung vị (giờ) M0 / M0_dir |
|---|---|---|---|---|---|
| down 1h | 0,042 | 0,256 | [0,021; 0,214] | 0,93 | 10 / 10 |
| down 6h | 0,130 | 0,341 | [0,060; 0,761] | 0,94 | 6 / 5 |
| down 24h | 0,285 | 0,424 | [0,167; 0,767] | 0,94 | 14 / 19 |
| up 1h | 0,029 | 0,112 | [0,012; 0,197] | 0,91 | 9,5 / 14 |
| up 6h | 0,091 | 0,318 | [0,029; 0,606] | 0,94 | 5 / 5 |
| up 24h | 0,240 | 0,501 | [0,080; 0,806] | 0,96 | 19 / 19 |

**Nhận định.** Luật đơn giản theo độ lệch giá đã phát hiện ~91–96% sự kiện ở FPR 1% — đây là baseline *mạnh*, đặc biệt biến thể có hướng `M0_dir`, vốn gần gấp đôi M0 ở PR-AUC. **Mọi nhận định "hơn luật" bên dưới phải đọc cùng cột M0_dir.**

### 4.2 S1 — Baselines (M1, M2, M2p so với luật)

| Ô | M0 | M0_dir | M1 | M2 | M2p | Verdict nổi bật (so M0) |
|---|---|---|---|---|---|---|
| down 1h | 0,042 | 0,256 | 0,162 | 0,114 | 0,141 | INSUFFICIENT_POWER |
| down 6h | 0,130 | 0,341 | 0,088 | 0,386 | 0,388 | M2/M2p: WEAK_EVIDENCE; M1: NO_EVIDENCE + `NO_LIFT_OVER_RULE` |
| down 24h | 0,285 | 0,424 | 0,190 | 0,423 | 0,455 | M2p: CONTRIBUTES (Δ0,170; CI [−0,148; 0,282]); M2: INSUFFICIENT_POWER; M1 thua M0 |
| up 1h | 0,029 | 0,112 | 0,052 | 0,056 | 0,074 | INSUFFICIENT_POWER |
| up 6h | 0,091 | 0,318 | 0,422 | 0,352 | 0,399 | WEAK_EVIDENCE |
| up 24h | 0,240 | 0,501 | 0,609 | 0,641 | 0,670 | M2 Δ0,401 [0,063; 0,526], M2p Δ0,430 [0,072; 0,554]: **CONTRIBUTES** |

Phát hiện sự kiện @FPR1% / lead trung vị của M2 (24h): down 0,94 / 22 giờ; up 0,93 / 19,5 giờ (so luật: down 14 giờ, up 19 giờ).

**Nhận định.**
1. Tín hiệu mạnh nhất của dự án: **up 24h** — cây hơn luật M0 rõ, CI không chứa 0, và còn hơn M0_dir (0,641–0,670 so với 0,501).
2. **Down 6h, down 24h, up 6h: lift so với M0_dir rất nhỏ hoặc bằng 0** (M2: 0,386 vs 0,341; 0,423 vs 0,424; 0,352 vs 0,318). Phần lift lớn so với M0 phản ánh việc M0 (|lệch|) là baseline yếu hơn M0_dir. CI quá rộng để nói hơn/thua giữa mô hình cây và `M0_dir`; so sánh có kiểm định với `M0_dir` *chưa được tính* trong S1 (chỉ báo điểm ước lượng).
3. Lợi thế còn lại của cây ở down 24h là thời gian báo trước (22 giờ so với 14 giờ của M0; M0_dir 19 giờ).
4. M1 (logistic) yếu và không ổn định ở chiều down (thua cả M0 ở 6h/24h), nhưng gần bằng cây ở chiều up 6h/24h.
5. M2 và M2p không phân biệt được với nhau.
6. Hiệu chỉnh: Brier ≈ 0,001–0,024; ECE cùng cỡ và **không** trùng Brier (đã kiểm). Giá trị thấp phần lớn do tỉ lệ dương rất nhỏ; chưa xem biểu đồ độ tin cậy trực quan → không kết luận "hiệu chỉnh chuẩn".
7. Ô 1h: không kết luận (14–15 hàng dương). Lưu ý `M0_dir_down` ở 1h (0,256) cao hơn mọi mô hình học được, nhưng ô này vẫn INSUFFICIENT_POWER.

### 4.3 S2 — Đơn nguồn (M2p, cohort `common`, 6 coin)

| Nguồn | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| S1 = A (giá, mất cân bằng, CEX–DEX) | 0,281 | 0,457 | 0,354 | 0,683 |
| S2 = B (on-chain, dòng tiền, Curve3) | 0,447 | 0,481 | 0,309 | 0,577 |
| S3 = C (Aave, Maker, Liquity, Frax) | 0,091 | 0,205 | 0,220 | 0,634 |
| S4 = D (oracle, dự trữ) | 0,063 | 0,094 | 0,036 | 0,130 |
| S5 = E_macro | 0,009 | 0,019 | 0,002 | 0,007 |
| S6 = E_news (hàng tin OK) | 0,005 | 0,021 | 0,289 | 0,460 |
| S_FULL (178 cột) | 0,405 | 0,432 | 0,460 | 0,703 |
| Tần suất nền | 0,007 | 0,024 | 0,0009 | 0,004 |

288/288 tập OK; mọi tập ô 1h là INSUFFICIENT_POWER. Cohort `own` (có UST) cho kết quả tương tự (ví dụ M2p S_FULL down 24h 0,455; up 24h 0,670).

**Nhận định.**
1. **Một nhóm đơn gần bằng hoặc hơn toàn bộ**: ở 24h, A (0,457) và B (0,481) ≥ S_FULL (0,432) cho down; A (0,683) ≈ S_FULL (0,703) cho up. CI chồng lấn hoàn toàn → thêm nguồn chưa chứng minh được có ích.
2. E_macro (S5) ngang tần suất nền → không có tín hiệu riêng. D (S4) rất yếu.
3. E_news (S6) không có tín hiệu ở chiều down nhưng đạt 0,460 ở up 24h (gấp ~100 lần tần suất nền; CI [0,212; 0,724]). Chưa có bằng chứng đây là lỗi hay rò rỉ; có thể là hiệu ứng thời kỳ/độ phủ tin hoặc do vài cụm kéo điểm. S3 cho thấy tin dư thừa khi đã có nhóm khác.
4. Thời gian báo trước trung vị gần giới hạn horizon (≈ 20 giờ ở 24h), phù hợp với việc nhóm A chứa độ lệch giá hiện tại (tín hiệu "giá đang trôi"); cần đọc thang cộng dồn (S3) để tách phần đóng góp thêm.
5. S2 không có bảng kiểm định ΔPR-AUC; kiểm định đóng góp nằm ở S3.

### 4.4 S3 — Bỏ-từng-nhóm (LOGO) và thang cộng dồn (M2)

324/324 tập OK; 216 phép so sánh: 24 `CONTRIBUTES`, 7 `WEAK_EVIDENCE`, 90 `NO_EVIDENCE`, 95 `INSUFFICIENT_POWER`. Phạm vi chính = `from2021`, cohort `common`.

**LOGO (FULL − FULL_MINUS_nhóm), ΔPR-AUC [CI95]:**

| Nhóm bỏ | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| A | **+0,220 [0,082; 0,348] CONTRIBUTES** | +0,066 (INSUFF.) | +0,088 (INSUFF.) | +0,016 (NO_EVID.) |
| B | **+0,160 [0,070; 0,273] CONTRIBUTES** | +0,046 (INSUFF.) | +0,006 (NO_EVID.) | −0,002 (NO_EVID.) |
| C | +0,016 (NO_EVID.) | +0,019 (INSUFF.) | +0,050 (INSUFF.) | +0,010 (NO_EVID.) |
| D | +0,048 (INSUFF.) | +0,001 (NO_EVID.) | 0,000 (NO_EVID.) | +0,044 (INSUFF.) |
| E_macro | +0,126 (INSUFF.) | −0,013 (NO_EVID.) | +0,011 (NO_EVID.) | −0,002 (NO_EVID.) |
| E_news | −0,024 (NO_EVID.) | −0,030 (NO_EVID.) | +0,061 [0,014; 0,118] (INSUFF., < MDE 0,103) | −0,018 (NO_EVID.) |

**Thang cộng dồn (nổi bật):** L1 vs L0 (mô hình trên nhóm A so với luật) mạnh nhất ở up 24h (+0,426, CI [0,047; 0,506], CONTRIBUTES); thêm B ở down 6h có ích (L2 vs L1 +0,151, CONTRIBUTES); các bậc L4–L6 (thêm D, macro, tin) gần như không đóng góp ở ô chính (giá trị âm như −0,119 là nhiễu). Ở phạm vi `full` (gồm trước 2021), thêm C (L3 vs L2) đạt CONTRIBUTES ở up 6h (+0,06) và up 24h (+0,08–0,09) nhưng **không** xuất hiện ở `from2021`.

**Nhận định.**
1. Chỉ ô down 6h cho thấy A và B *cần thiết*. Ở 24h và chiều up hầu như không nhóm nào cần thiết → thông tin dư thừa giữa các nhóm.
2. Đóng góp của C chỉ xuất hiện khi gộp giai đoạn trước 2021, trùng với cảnh báo từ bước kiểm tra dữ liệu rằng C_maker là đại diện thời kỳ → **không khẳng định C có ích**; đọc là "có thể phản ánh hiệu ứng thời kỳ".
3. E_news đứng riêng có tín hiệu ở up (S2) nhưng gần như không thêm gì khi đã có các nhóm khác.
4. Ô 1h ở cohort `all` có vài `CONTRIBUTES` (ví dụ L1 vs L0 down 1h +0,214) nhưng chỉ dựa trên 14–15 hàng dương → không diễn giải.

### 4.5 S4 — Hợp nhất sớm / muộn

30/30 tập OK; 42 phép so sánh.

| Mô hình | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| M2 | 0,386 | 0,423 | 0,352 | 0,641 |
| M4a (early) | 0,374 | 0,407 | 0,336 | 0,642 |
| M4b (late) | 0,246 | 0,288 | 0,362 | 0,652 |

**Nhận định.** M4a vs M2 là `NO_EVIDENCE` ở mọi ô (chênh −0,017 … +0,001). M4b vs M2 ở chiều down thấp hơn (−0,140 ở 6h, −0,135 ở 24h; CI chạm 0, chưa chắc), ở chiều up tương đương. Hợp nhất **không** cải thiện so với một mô hình cây trên toàn bộ cột. Hiệu chỉnh (ECE) và lead time gần như giống M2. Các `CONTRIBUTES` của M4a/M4b so với M1 ở chiều down chỉ phản ánh M1 yếu. Chỉ up 24h hơn M0 rõ (+0,40; CONTRIBUTES), `NO_LIFT_OVER_RULE` là False ở mọi ô.

### 4.6 S5 — TCN và LSTM

24/24 tập OK; 30 phép so sánh (1 `CONTRIBUTES`, 3 `WEAK_EVIDENCE`, 2 `NEGATIVE`).

| Mô hình | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| M2 | 0,386 | 0,423 | 0,352 | 0,641 |
| M3a (TCN) | 0,078 | 0,335 | 0,362 | 0,576 |
| M3b (LSTM) | 0,171 | 0,405 | 0,314 | 0,607 |

**Nhận định.** Không mô hình chuỗi nào hơn M2. Ở down 6h cả hai thua M2 rõ (TCN −0,308, LSTM −0,215; `NEGATIVE`); TCN còn không hơn luật (−0,051, `NO_LIFT_OVER_RULE`). Chỉ LSTM so với M0 ở up 24h đạt `CONTRIBUTES` (+0,367). Lưu ý cấu hình cố định (8 epoch, không early stopping, D13) và ít hàng dương có thể là nguyên nhân kém hơn thay vì bản chất kiến trúc; không chỉnh sau khi thấy kết quả.

### 4.7 S6 — Đồ thị (RQ3)

36/36 tập OK; 54 phép so sánh (1 `CONTRIBUTES`, 1 `WEAK_EVIDENCE`, 20 `NO_EVIDENCE`, 20 `NEGATIVE`, 12 `INSUFFICIENT_POWER`).

| Mô hình | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| M2 (cây, mọi coin) | 0,386 | 0,423 | 0,352 | 0,641 |
| M5x (XGBoost từng coin) | 0,187 | 0,351 | 0,348 | 0,658 |
| M5a (GraphSAGE) | 0,107 | 0,312 | 0,236 | 0,647 |
| M5b (GAT) | 0,055 | 0,108 | 0,096 | 0,155 |
| M5a_direct | 0,068 | 0,302 | 0,358 | 0,506 |
| M5b_direct | 0,080 | 0,274 | 0,313 | 0,614 |

**Nhận định.**
1. **Đồ thị không giúp:** GraphSAGE so với M5x (không láng giềng) là `NO_EVIDENCE` ở hầu hết ô và `NEGATIVE` ở up 6h (−0,112); so với M2 cũng không hơn.
2. **GAT kém rõ rệt** (`NEGATIVE` so với M5x ở nhiều ô; up 24h chỉ 0,155). Khoảng cách quá lớn so với GraphSAGE gợi ý huấn luyện chưa hội tụ trong cấu hình cố định hơn là bản chất mô hình — *chưa kiểm chứng*, và SPEC §15 không cho chỉnh sau khi thấy kết quả. Phải báo là "dưới cấu hình đã đăng ký".
3. Đồ thị chính (có cạnh gián tiếp) so với chỉ cạnh trực tiếp: không phân biệt được ở hầu hết ô; chỉ up 24h nghiêng về đồ thị chính (+0,141, `WEAK_EVIDENCE`).
4. **Chưa làm:** phân tích sự kiện Terra/SVB (RQ3-E3) và attention (RQ3-E5). Vì UST bị cô lập (thiếu pool), mọi kết luận về lan truyền Terra đều kèm giới hạn này.

### 4.8 S7 — Khái quát hóa (M2): LOEO, walk-forward, LOSO

36/36 tập OK; 18 phép so sánh với M0.

| Ô | LOEO (chính) | Walk-forward | LOSO | M2 so M0 ở LOEO / WF / LOSO |
|---|---|---|---|---|
| down 1h | 0,114 | 0,087 | 0,047 | INSUFFICIENT_POWER (cả ba) |
| down 6h | 0,386 | 0,218 | 0,068 | WEAK_EVIDENCE / **CONTRIBUTES (+0,177)** / INSUFF. |
| down 24h | 0,423 | 0,149 | **0,008** | INSUFF. / INSUFF. / **NEGATIVE (−0,147)** |
| up 1h | 0,056 | 0,086 | 0,003 | INSUFF. / INSUFF. / NO_EVIDENCE |
| up 6h | 0,352 | 0,228 | 0,003 | WEAK_EVIDENCE / WEAK_EVIDENCE / INSUFF. |
| up 24h | 0,641 | 0,356 | **0,001** | **CONTRIBUTES (+0,401)** / **CONTRIBUTES (+0,300)** / INSUFF. |

Phát hiện sự kiện @FPR1% của M2 (LOEO / walk-forward / LOSO): down 24h 0,94 / 0,92 / 0,44; up 24h 0,93 / 0,89 / 0 (LOSO up 24h không phát hiện sự kiện nào).

**Nhận định.**
1. **Khái quát hóa theo coin thất bại:** LOSO đưa PR-AUC về mức tần suất nền ở 24h; ở down 24h M2 còn thua luật M0. Mô hình học đặc điểm theo từng coin và không chuyển sang coin khác. Theo thiết kế (D5) đây là kết luận mức `WEAK_EVIDENCE`; số cụm dương ở các ô up/LOSO chỉ còn 3 nên sức mạnh thấp, không diễn giải chi tiết từng coin.
2. **Walk-forward vẫn giữ một phần lift** (up 24h, down 6h hơn luật có ý nghĩa) nhưng thấp hơn LOEO khoảng 0,12–0,29 PR-AUC. **LOEO lạc quan hơn thực tế triển khai** vì huấn luyện trên dữ liệu cả trước và sau cụm bị bỏ; walk-forward là ước lượng thực tế hơn. Theo D4 walk-forward chỉ có vai trò mô tả; phép so sánh với M0 ở walk-forward chỉ nên coi là `WEAK_EVIDENCE` về diễn giải.
3. Ô 1h không kết luận.

---

## 5. Tổng hợp theo câu hỏi nghiên cứu

### RQ1 — Nguồn nào có tín hiệu tốt nhất?
- Giá/mất cân bằng/CEX–DEX (A) và on-chain/dòng tiền/Curve (B) là hai nhóm mang thông tin. Bỏ A hoặc B làm giảm rõ ở down 6h (+0,22 và +0,16); ở 24h và chiều up không nhóm nào cần thiết vì thông tin dư thừa.
- C, D, E_macro, E_news không chứng minh được đóng góp riêng. Đóng góp của C chỉ xuất hiện khi gộp trước 2021 và có thể là hiệu ứng thời kỳ.
- **Chưa làm:** SHAP/permutation (RQ1-E3), phân tích theo loại stablecoin đầy đủ (RQ1-E4: bảng `per_type` có ở S1/S2/S6 nhưng nhiều loại thiếu độ phủ).

### RQ2 — Đa nguồn có hơn đơn nguồn không?
- Hợp nhất sớm ≈ M2 (NO_EVIDENCE); hợp nhất muộn ≤ M2. Một nhóm đơn (A hoặc B) gần bằng toàn bộ. Không có bằng chứng "đa nguồn tốt hơn đơn nguồn".
- Hiệu chỉnh (Brier, ECE) gần như giống nhau giữa mô hình; chưa kiểm tra trực quan biểu đồ độ tin cậy.
- Khái quát hóa: LOEO > walk-forward >> LOSO. Corroboration rò rỉ bằng random split (SPEC §6E) **chưa làm**.

### RQ3 — Đồ thị và lan truyền
- Thông tin láng giềng không cải thiện dự báo (GraphSAGE ≈ XGBoost từng coin; GAT kém hơn dưới cấu hình cố định). Khái quát sang coin lạ thất bại.
- Phân tích lan truyền Terra→USDT và SVB→DAI/FRAX (E3) và diễn giải attention (E5) chưa làm; thiếu pool UST/USDe làm UST bị cô lập.

---

## 6. Đánh giá mức độ tin cậy của kết quả

| Kết luận | Độ tin cậy | Lý do |
|---|---|---|
| Cây hơn luật M0 và M0_dir ở **up 24h** | **Khá** | CI không chứa 0, còn trong walk-forward, nhất quán qua M2/M2p, LSTM |
| Cây hơn M0 (không phải M0_dir) ở down 6h/24h, up 6h | Thấp–trung bình | CI rộng; lift so với M0_dir ≈ 0 |
| A và B mang thông tin | Trung bình | Rõ ở down 6h; nhất quán S2 (một nhóm đơn gần bằng toàn bộ) |
| Đa nguồn / fusion / chuỗi / đồ thị không giúp | Trung bình | Nhất quán qua 4 stage, nhưng phần lớn dựa trên NO_EVIDENCE/INSUFF. (kết luận "không phát hiện hiệu ứng", chưa chứng minh không có hiệu ứng) |
| Không khái quát sang coin lạ | Trung bình | Rơi về tần suất nền rất nhất quán, nhưng chỉ ≈ 3–8 cụm và kết luận chỉ mức WEAK theo D5 |
| Ô 1h | Không kết luận | 14–15 hàng dương |
| Giá trị hiệu chỉnh xác suất | Chưa kết luận | Chưa xem biểu đồ độ tin cậy; Brier thấp do tần suất nền thấp |

Điểm mạnh phương pháp: đăng ký trước và đóng băng, chia theo cụm khủng hoảng với purge/embargo, bootstrap theo cụm, MDE và verdict nhiều mức (tránh khẳng định khi thiếu sức mạnh), cổng an toàn của pipeline (hash mã/cấu hình/dữ liệu, không ghi đè), toàn bộ 8 stage chạy trên cùng dữ liệu đã kiểm định.

---

## 7. Hạn chế và rủi ro (phải ghi trong bài)

1. **Rất ít sự kiện:** chỉ 8–25 cụm dương được đánh giá, LUSD chiếm một nửa onset, 4/8 fold down chỉ có LUSD → CI rộng; phần lớn so sánh là `NO_EVIDENCE` hoặc `INSUFFICIENT_POWER`.
2. **Ô 1 giờ:** không kết luận được ở mọi stage.
3. **Baseline:** lift so với `M0_dir` (luật có hướng, D7) gần như bằng 0 ở 3/4 ô 6h/24h; kiểm định thống kê với `M0_dir` chưa được tính (chỉ có điểm ước lượng).
4. **LOEO lạc quan:** walk-forward thấp hơn 0,12–0,29 PR-AUC; LOSO sụp đổ. Con số nên dùng khi nói về hiệu năng triển khai là walk-forward, và khi nói về khái quát hóa là LOSO.
5. **PR-AUC gộp qua fold** có thể lệch thang vì hiệu chỉnh theo từng fold.
6. **Dữ liệu thiếu cấu trúc** (NaN trung bình 54,6%; độ phủ nguồn khác nhau theo coin); nhóm C_maker và B_flow bị chi phối bởi thời kỳ/1–2 đợt khủng hoảng; E_news chỉ có từ 2021, LUSD/FRAX gần như không có tin.
7. **Thiếu pool UST và USDe** → UST cô lập trong đồ thị; kết luận lan truyền UST cần kèm giới hạn.
8. **Cấu hình mạng sâu cố định** (8 epoch, không early stopping, D13): kết quả TCN/LSTM/GNN, đặc biệt GAT, có thể phản ánh cấu hình hơn là kiến trúc.
9. **Không có tập test cuối cùng khóa kín;** mọi test là cross-validation theo cụm trên cùng bộ XY. Kiểm tra độc lập thật sự duy nhất còn lại cần dữ liệu mới sau 2026-06-30.
10. **Rà soát không độc lập** (Codex waived); GOLD ký trước khi kiểm tra nội dung dữ liệu (đã kiểm tra bù, không phát hiện lý do thu hồi).
11. Nội dung tin tức ước lượng chính xác 70–90% theo mẫu 499 bài, chưa kiểm bằng người.
12. Có vài điều chỉnh SPEC đã được duyệt/ủy quyền trước khi chạy: D3 sửa dòng cuối SPEC §13 (giữ fold ít dương trong OOF thay vì bỏ), D13 (không early stopping, bỏ M3c/M5c), D14 (đồ thị chính gồm cạnh gián tiếp), D7/D8 (thêm M0_dir và cohort `dev_notna`).

---

## 8. Việc chưa làm (ngoài phạm vi chạy `run1`)

- Ô độ nhạy ngưỡng (0,5% và 3%) và duration (SPEC §7A, 27 ô): chưa chạy.
- SHAP / permutation importance (SPEC §5C/§11).
- Random split theo hàng (đối chứng rò rỉ, §6E).
- Phân tích sự kiện Terra/SVB (RQ3-E3) và attention/GNNExplainer (RQ3-E5).
- Kiểm định thống kê cho M2 vs `M0_dir`.
- Test `L5(v4.10 bỏ E_news) == L5(v4.7)` và độ nhạy độ trễ tin (+0/+3/+6 giờ).
- Báo cáo tổng hợp theo cấu trúc SPEC §16 (bảng gộp `per_cluster_metrics.csv` …).
- Mở rộng thu thập pool UST/USDe (chỉ cân nhắc nếu kết luận lan truyền trở nên quan trọng; cần XY phiên bản mới, kiểm tra lại và ký lại GOLD, hoặc cách rẻ hơn là thêm cạnh UST–{DAI, USDC, USDT} qua metapool UST-3CRV).

Mọi phân tích bổ sung phải ghi nhãn "bổ sung sau kết quả", không được thay đổi cấu hình hay kết luận đã đăng ký.

---

## 9. Khả năng tái lập

- **Mã:** repo `depegguard-ml` (`scripts/run_train_v2.py`, `train_v2/`); cấu hình `configs/train_v2_config.json`; allowlist `configs/feature_allowlist.json` (SHA `a54602d7…`); manifest `configs/train_v2_manifest.json` (trạng thái GOLD_READY).
- **Dấu GOLD:** `data/GOLD_V1_APPROVED.md` (chứa SHA XY `6fb1e45f…`; tạo theo ủy quyền của Minh ngày 2026-11-05).
- **Kết quả:** `E:\BlockChains\depegguard-ml\data\evaluation\train_v2\run1\` — mỗi stage một thư mục (`S0_rule`, `S1_baselines`, `S2_single_source`, `S3_logo_ladder`, `S4_fusion`, `S5_sequence`, `S6_graph`, `S7_generalization`) với `report.md`, `sets.csv`, `comparisons.csv` (trừ S0), `calibration.csv`, `reliability.csv`, `per_fold.csv`, `per_coin.csv`, `per_type.csv` (tùy stage), `operating_points.csv`, `STAGE_DONE.json`. S7 có thêm `generalization_delta.csv`. Thư mục `data/` bị gitignore.
- **Lệnh:** `python scripts/run_train_v2.py --mode real --stage <STAGE> --run-id run1` (tuần tự S0→S7).
- **Tài liệu liên quan:** `TRAIN_V2_SPEC_PREREG_2026-11-02`, `SPEC_DECISIONS_2026-11-04`, `bao_cao_run_pipeline_2026-11-05`, `bao_cao_audit_data_xy_v4_10_2026-11-05`.

---

## 10. Kết luận

Toàn bộ giao thức đã đăng ký trước được chạy đầy đủ trên dữ liệu thật, không có lỗi kỹ thuật. Kết quả cho thấy một tín hiệu cảnh báo sớm *hẹp nhưng có thật* ở chiều tăng giá sau 24 giờ, thông tin tập trung ở dữ liệu giá và on-chain, và không có bằng chứng rằng hợp nhất đa nguồn, chuỗi thời gian hay đồ thị cải thiện dự báo; mô hình không chuyển sang coin chưa thấy. Với số cụm sự kiện rất ít, đây là kết quả khiêm tốn và chủ yếu âm tính/không kết luận được, báo cáo trung thực theo đúng giao thức. Khi trình bày: (1) nêu rõ baseline `M0_dir`, (2) dùng walk-forward và LOSO bên cạnh LOEO, (3) nêu đầy đủ mục hạn chế ở mục 7 và việc chưa làm ở mục 8, (4) ghi rõ rà soát do Claude thực hiện, không độc lập.
