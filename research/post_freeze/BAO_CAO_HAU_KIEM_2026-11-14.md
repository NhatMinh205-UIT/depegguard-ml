# BÁO CÁO HẬU KIỂM MỞ RỘNG SAU ĐÓNG BĂNG (Post-freeze Exploratory / Sensitivity Check) — 2026-11-14

Run1 (`code_tree_sha256` faa404cf…, seed 20261103, XY v4.10) giữ nguyên là kết quả chính. Báo cáo này không đổi bảng điểm giả thuyết, không dùng để chọn lại mô hình (SPEC §15). Quy tắc và đăng ký trước: `docs/PLAN_POST_FREEZE_2026-11-14.md`.

**Trạng thái:** script 1 và 2 đã chạy số thật. Script 3 (R-GCN) và 4 (LOSO GNN) đã viết và kiểm thử trên dữ liệu tổng hợp, **chưa chạy trên số thật** (cần torch/GPU trên máy nhóm).

## 1. Cảnh báo giả / tháng trên walk-forward (lấp ô RQ2-E4)

Cổng tái lập: PR-AUC walk-forward của M0, M0_dir, M2 khớp run1 ở cả 6 ô. Bảng đầy đủ: `wf_false_alarms/out/BANG_RQ2_E4_CANH_BAO_GIA.md`.

Hàng-giờ cảnh báo giả / tháng / coin, θ khoá trên validation ở FPR danh nghĩa 1%, phạm vi 5coin (điểm ước lượng):

| Ô | M0 | M0_dir | M2 |
|---|---|---|---|
| down 1h | 16.7 | 30.5 | 10.9 |
| down 6h | 19.3 | 32.2 | 27.3 |
| down 24h | 19.7 | 32.6 | 19.2 |
| up 1h | 17.1 | 19.9 | 12.5 |
| up 6h | 19.4 | 21.4 | 11.7 |
| up 24h | 19.7 | 21.9 | 19.0 |

Đọc kết quả:
- M2 không thắng đều. Thấp hơn M0 ở down 1h, up 1h và up 6h, ngang M0 ở down 24h và up 24h, **cao hơn ở down 6h** (27.3 so với 19.3).
- M0_dir (luật hướng) báo giả nhiều nhất ở mọi ô down (30–33 giờ/tháng/coin).
- **FPR thực đo trên walk-forward là 1.9–4.8%, không phải 1% danh nghĩa.** θ khoá trên validation đánh giá thấp tỉ lệ báo giả ngoài mẫu khoảng 2–5 lần. Đây là giới hạn của việc khoá ngưỡng, nên số "giờ/tháng" ở trên phải đọc cùng cột FPR thực.
- Số đợt (chuỗi giờ liên tiếp tính một lần) chỉ 3–6 đợt/tháng/coin, nghĩa là phần lớn "giờ báo giả" là các chuỗi liền nhau.
- Phạm vi `all` (7 coin) kém ổn định hơn vì LUSD/FRAX chỉ có vài chục giờ nền; kết luận đọc ở 5coin.

## 2. SHAP cục bộ cho Terra, SVB, USDe (SPEC §11)

M2, ô down 24h và down 6h. TreeSHAP trên log-odds trước Platt; đồng nhất thức cộng tính sai số ≤ 2e-16 (cột `identity_err`). Cổng tái lập: PR-AUC trùng run1 đến chữ số thứ 16, sai lệch điểm tối đa 2.5e-9 (24h) và 4.8e-9 (6h). Hình: `docs/figures/post_freeze_local_shap_*.png`; bảng: `local_shap/out/*/local_shap_{long,summary}.csv`.

Cảnh báo ở θ (FPR danh nghĩa 1%) theo mốc trước onset:

| Sự kiện | Ô | −24h | −12h | −6h | −3h | −1h |
|---|---|---|---|---|---|---|
| Terra (UST, 05/2022) | down 24h | có | có | có | có | có |
| Terra | down 6h | có | có | có | có | có |
| SVB (USDC, 03/2023) | down 24h | không | không | không | **có** | có |
| SVB | down 6h | không | không | không | có | có |
| USDe (10/2025) | down 24h | không | không | không | không | không |
| USDe | down 6h | không | không | không | không | không |

Đọc kết quả:
- **USDe không được báo ở bất kỳ mốc nào ở FPR 1%.** Ở ô down 6h chỉ qua ngưỡng 5% vào −3h và −1h. Điều này khớp với kết luận trước đó là USDe là ca khó.
- **SVB chỉ được báo từ −3h**; ở ô down 24h các mốc −24h đến −6h điểm gần bằng 0 dù nhãn đã dương.
- Với những dòng có cảnh báo (Terra, SVB −3h/−1h), đặc trưng đứng đầu là `A_dev_signed` (độ lệch giá). Nghĩa là mô hình báo khi độ lệch giá đã xuất hiện trong đặc trưng; điều này phù hợp với việc đọc nó như tín hiệu phản ứng hơn là cảnh báo sớm, nhưng 3 sự kiện không đủ để khẳng định.
- Với các dòng không báo, đặc trưng đứng đầu (`C_aave_supply_chg_24h`, `E_macro_*`, `B_flow_large_sell_cnt_6h`) đóng góp rất nhỏ quanh mức nền; đừng diễn giải như "nguyên nhân".
- Ghi nhớ bẫy đã biết: `C_aave_*` thiếu hoàn toàn ở FRAX/LUSD/UST nên có thể đóng vai trò "dấu hiệu coin" (S8).

## 3. R-GCN 3 họ cạnh — chưa chạy số thật

Thiết kế: 2 tầng, hidden 32, 8 epoch, 6 seed như R1/R5, 3 quan hệ (shared_pool, collateral_exposure, lending_link) tách ma trận kề, kèm cổng G1–G4. Đã kiểm trên dữ liệu tổng hợp: R-GCN một quan hệ trùng GraphSAGE từng bit (G1), hai lần chạy giống hệt (G2), R-GCN 3 quan hệ khác SAGE (0.103, như mong đợi). Cổng G4 đã kiểm trên dữ liệu thật. Lệnh chạy: xem `README.md`.

## 4. LOSO cho M5a/M5b — chưa chạy số thật

Thiết kế: seed 20261103, cell down 24h và 6h, cổng tái lập với S7 LOSO cho M0/M2 (đã đạt trên dữ liệu thật). Smoke test GNN trên dữ liệu tổng hợp chạy được cho 6 fold.

**Khai báo confound topology (bắt buộc đi kèm mọi số LOSO GNN):** rút một node khỏi đồ thị 7 node vừa kiểm khả năng khái quát hoá sang coin mới, vừa đổi cấu trúc liên kết đồ thị (số cạnh message bị mất theo từng fold sẽ nằm trong `KHAI_BAO_CONFOUND_TOPOLOGY.md` do script sinh ra trên số thật). Do đó chênh lệch với LOEO không quy được riêng cho một trong hai nguyên nhân. Bản chạy tuỳ chọn `--with-noedge` cho một đối chứng không có cạnh.

## 5. Giới hạn chung
- Script 1–2 chạy trước khi viết kế hoạch; điều này đã khai ở §0 của plan.
- Nhiều kiểm tra, không hiệu chỉnh đa kiểm; mọi phát hiện mang tính thăm dò.
- Đây không phải kết quả xác nhận và không đổi 14 kết luận giả thuyết của bản chốt.
