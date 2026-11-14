# Chuẩn bị họp nhóm: tiến độ DepegGuard – kết quả TRAIN v2 (S0–S7)

Ngày: 2026-11-07 (đính chính 2026-11-08 và 2026-11-11) · Người báo cáo: Minh · Phiên bản dữ liệu: XY v4.10 · Run: `run1` (real mode, thực hiện trên PC)

> **ĐÍNH CHÍNH 2026-11-11 (đọc trước, thay thế đính chính 08/11):**
> 1. **Phạm vi `all` bị artifact thành phần.** LUSD và FRAX chỉ có 161 hàng đủ điều kiện nhưng chiếm 100/244 hàng dương (down 24h); tỉ lệ dương 62–67% so với 0,05–0,7% ở các coin khác (S8, 08/11). Mọi số "gộp" dưới đây là phạm vi `all`; **phạm vi chính của kết luận là 5coin** (DAI, USDC, USDT, USDe, UST).
> 2. **"Up 24h là kết quả dương vững" không còn đúng.** Ở `all`, M2 hơn M0_dir ở up 24h (+0,126 [0,036; 0,205]), nhưng ~72% hàng dương thuộc LUSD/FRAX; ở 5coin M2 0,002 vs M0_dir 0,010, không đủ lực ở ngưỡng 1% (3 cụm), và ở ngưỡng 0,5% (7–8 cụm, đủ lực) M2 không hơn luật có hướng (độ nhạy ngưỡng 10/11: BỀN; báo cáo P3 11/11).
> 3. **"A và B mang thông tin" chỉ giữ ở `all`.** LOGO 5coin (11/11): không nhóm nào có bằng chứng đóng góp ở 4 ô đủ lực; A dương nhất quán nhưng dưới MDE.
> 4. Đã làm sau 07/11: SHAP/permutation down 24h (S8), split ablation (random split 0,92–0,99 vs LOEO ≈ 0,4), độ nhạy ngưỡng 0,5%/3%, độ dài sự kiện 2h, S6 đa seed, event study Terra/SVB/USDe, bảng lan truyền, S6 với cạnh UST (không bằng chứng đồ thị giúp; kết quả GNN nhạy với seed). Chưa làm: độ dài sự kiện 2h/4h, độ trễ tin, TFT, T-GNN, attention.
> 5. Bảng điểm hiện hành theo từng giả thuyết của thầy: `bang_diem_gia_thuyet_2026-11-11`. Kế hoạch đang theo: `ke_hoach_chot_aiml_2026-11-11`.
> Điểm còn dùng được từ tài liệu này: quy trình chặt, kết quả âm của fusion/chuỗi/đồ thị/LOSO, hạn chế cỡ mẫu. Nội dung bên dưới là bản gốc 07/11 đã sửa các chỗ lỗi thời, có đánh dấu **[sửa 11/11]**.
>
> Tài liệu này dùng để nói miệng trong buổi họp. Mọi con số lấy từ `run1` (S0–S7) và các phân tích bổ sung sau kết quả (post-hoc). Claude vừa là người triển khai vừa là người tự rà soát, **không phải kiểm tra độc lập** (Codex đã được miễn), cần nói rõ điều này với nhóm.

---

## 0. Nói trong 30 giây

1. Pipeline huấn luyện/đánh giá chạy **trọn vẹn S0–S7 trên dữ liệu thật**, không lỗi, quy trình đăng ký trước (pre-registered) và không chỉnh sau khi xem kết quả.
2. **[sửa 11/11] Kết quả dương duy nhất ở phạm vi `all` là up 24h**: mô hình cây hơn cả luật đơn giản lẫn luật có hướng, còn trong walk-forward. **Nhưng** phần lớn hàng dương của ô này thuộc LUSD/FRAX; ở 5 coin chính không có bằng chứng mô hình hơn luật có hướng.
3. **Dự báo giảm (down)** chỉ khá hơn luật đơn giản một cách mờ nhạt; so với luật *có hướng* khác biệt nhỏ, CI rộng. **[sửa 11/11]** Ở 5 coin, ở các ô đủ lực (ngưỡng 0,5%), M2 không hơn luật có hướng.
4. **Fusion, mô hình chuỗi (TCN/LSTM), mô hình đồ thị (GNN) không thêm giá trị** so với LightGBM đơn giản. Đây là kết quả âm, nhưng là kết quả nghiên cứu hợp lệ.
5. **Không khái quát hóa sang coin chưa thấy (LOSO)**; ô 1 giờ **không diễn giải được** (quá ít sự kiện).
6. Điểm mạnh được chứng minh rõ nhất: **chia ngẫu nhiên theo dòng làm PR-AUC tăng từ ≈0,4 lên 0,92–0,99** vì gần như mọi hàng dương test đã có cùng sự kiện trong train (split ablation, 09/11).
7. Đề tài **vẫn báo cáo được** nếu trình bày trung thực: trọng tâm là "nguồn dữ liệu nào mang thông tin, mô hình nào có chứng cứ, và giới hạn của chứng cứ", không phải "mô hình dự báo depeg chính xác".

---

## 1. Bối cảnh nhanh (để cả nhóm cùng hiểu)

| Mục | Nội dung |
|---|---|
| Bài toán | Cảnh báo sớm stablecoin **lệch neo (depeg)** >1% trong 1h / 6h / 24h tới, theo hai hướng: **down** (xuống dưới neo) và **up** (lên trên neo) |
| Dữ liệu (XY v4.10) | 312.396 hàng theo giờ, **7 coin** (DAI, FRAX, LUSD, USDC, USDT, USDe, UST), 2017-03-29 → 2026-06-30; 164 đặc trưng + 14 cờ `_missing` |
| Nhóm đặc trưng | **A** giá/mất cân bằng/CEX-DEX · **B** on-chain/dòng tiền/Curve3 · **C** Aave/Maker/Liquity/Frax · **D** oracle/reserve · **E_macro** FRED · **E_news** GDELT |
| 6 ô chính (cell) | {down, up} × {1h, 6h, 24h}; nhãn = "**onset** vượt 1% trong (t, t+h]"; phạm vi chính từ 2021; chỉ hàng đủ điều kiện (eligible) |
| Số mẫu dương (từ 2021) | down 14 / 70 / 244 (8 cụm sự kiện); up 15 / 60 / 254 (10 / 15 / 25 cụm) — **[sửa 11/11]** ở 5coin chỉ còn 4 cụm (down) và 3 cụm (up) ở ngưỡng 1% |
| Tỉ lệ dương (prevalence) | down 6h ≈ 0,007 · down 24h ≈ 0,024 · up 6h ≈ 0,0009 · up 24h ≈ 0,004 (cực hiếm) |
| Khóa dữ liệu | SHA256 `6fb1e45f…2a396`; dấu GOLD `data/GOLD_V1_APPROVED.md` (Claude ký theo ủy quyền của Minh *trước* khi kiểm nội dung dữ liệu; đã công khai) |

**Vì sao khó**: sự kiện cực hiếm, tập trung thành vài cụm (Terra, SVB, LUSD 01/2022…), nên "bao nhiêu hàng" không phải "bao nhiêu bằng chứng". Bằng chứng thật nằm ở **số cụm sự kiện** (8–25 ở `all`; 3–8 ở 5coin).

---

## 2. S0 → S7: mỗi giai đoạn làm gì, ra gì, nghĩa là gì

Tổng thời gian chạy ≈ 116.400 giây ≈ **32,3 giờ** (RTX 5050 / 7800X3D).

### S0 – Luật cơ sở (rule baseline) · 561 s
- **Làm gì**: không học. Dùng luật |A_dev_signed| (độ lệch giá so với neo) làm điểm cảnh báo = **M0**; thêm **M0_dir_down / M0_dir_up** (luật có hướng, D7).
- **Vì sao**: mọi mô hình học phải thắng được cái này mới có ý nghĩa. M0 phát hiện sự kiện rất tốt vì **nó nhìn vào chính độ lệch giá**.
- **Số chính** (PR-AUC M0 | M0_dir): down 1h .042|.256; 6h .130|.341; 24h .285|.424; up 1h .029|.112; 6h .091|.318; 24h .240|.501. Event detection ở FPR 1% ≈ 0,91–0,96.
- **Lead time trung vị M0**: down 10/6/14 giờ; up 9,5/5/19 giờ.
- **Ý nghĩa**: baseline rất mạnh về phát hiện sự kiện. Điều này làm mọi mô hình học khó chứng minh được giá trị gia tăng.

### S1 – Mô hình nền (M1, M2, M2p) · 10.884 s
- **Làm gì**: Logistic (**M1**), LightGBM (**M2**), XGBoost (**M2p**) trên toàn bộ đặc trưng; đánh giá LOEO; so với M0.
- **Số chính** (PR-AUC M0 / M1 / M2 / M2p):

| Ô | M0 | M1 | M2 | M2p |
|---|---|---|---|---|
| down 1h | .042 | .162 | .114 | .141 |
| down 6h | .130 | .088 | .386 | .388 |
| down 24h | .285 | .190 | .423 | .455 |
| up 1h | .029 | .052 | .056 | .074 |
| up 6h | .091 | .422 | .352 | .399 |
| up 24h | .240 | .609 | .641 | .670 |

- **CONTRIBUTES (so với M0)**: M2 và M2p ở up 24h (Δ = +.401 [.063; .526] và +.430 [.072; .554]); M2p ở down 24h có Δ = +.170 nhưng CI [−.148; .282] chứa 0 nên không kết luận.
- **Cảnh báo quan trọng**: "cây thắng luật" ở S1 là so với M0 **yếu**, và là phạm vi `all`. So sánh công bằng là với M0_dir (xem mục 3.1) và trên 5coin.

### S2 – Từng nguồn dữ liệu riêng lẻ · 35.650 s
- **Làm gì**: huấn luyện M2p chỉ với **một nhóm** đặc trưng (A, B, C, D, E_macro, E_news) và `S_FULL` (tất cả), cohort `common` (6 coin, bỏ UST).
- **Số chính** (PR-AUC: down6 / down24 / up6 / up24):

| Nhóm | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| A (giá) | .281 | .457 | .354 | .683 |
| B (on-chain) | .447 | .481 | .309 | .577 |
| C (lending) | .091 | .205 | .220 | .634 |
| D (oracle/reserve) | .063 | .094 | .036 | .130 |
| E_macro | .009 | .019 | .002 | .007 |
| E_news | .005 | .021 | .289 | .460 |
| S_FULL | .405 | .432 | .460 | .703 |

- **Ý nghĩa**: **A và B mang thông tin chính ở `all`** [sửa 11/11: chưa ủng hộ ở 5coin]. D yếu. E_macro gần như chỉ ngang ngẫu nhiên (≈ prevalence). E_news có tín hiệu ở up (đáng ngờ về cơ chế, cần kiểm lag/availability).

### S3 – Thang cộng dần và bỏ từng nhóm (ladder L0–L6, LOGO) · 28.618 s
- **Làm gì**: (i) **Ladder**: thêm nhóm dần L0 → L6; (ii) **LOGO** (leave-one-group-out, `FULL_MINUS_group`): bỏ một nhóm khỏi bộ đầy đủ để xem mất bao nhiêu.
- **Số chính** (cohort common, từ 2021): ở down 6h, **bỏ A làm mất −0,220** [.082; .348] và **bỏ B mất −0,160** [.070; .273], cả hai CONTRIBUTES (MDE .142). Các nhóm khác NO_EVIDENCE hoặc INSUFFICIENT_POWER.
- Ladder: L1 vs L0 ở up 24h +.426 [.047; .506]; L2 vs L1 ở down 6h +.151. C chỉ có ích ở phạm vi `full` (up 6h +.06, up 24h +.08–.09). E_news ở up 6h +.061 [.014; .118] nhưng **dưới MDE .103** nên không đủ để khẳng định.
- **Ý nghĩa**: đóng góp có thể phát hiện được chỉ đến từ **A và B** ở `all`/`common`; phần còn lại không đạt ngưỡng chứng cứ. **[sửa 11/11]** Chấm lại trên 5coin (LOGO 5coin): không nhóm nào có bằng chứng ở 4 ô đủ lực (đều ở ngưỡng 0,5%); A dương nhất quán nhưng dưới MDE 0,14–0,15.

### S4 – Fusion (M4a early, M4b late) · 9.325 s
- **Làm gì**: **M4a** nối đặc trưng sớm (early fusion); **M4b** huấn luyện M2 riêng từng nhóm rồi ghép bằng Logistic (late fusion, meta-learner).
- **Số chính** (PR-AUC M2 / M4a / M4b): down 6h .386/.374/.246; down 24h .423/.407/.288; up 6h .352/.336/.362; up 24h .641/.642/.652.
- **Kết quả**: M4a vs M2 **NO_EVIDENCE** mọi ô; M4b vs M2 **kém hơn** ở down (−.140 ở 6h, −.135 ở 24h).
- **Ý nghĩa**: kiến trúc fusion phức tạp **không** cải thiện so với LightGBM đơn.

### S5 – Mô hình chuỗi (M3a TCN, M3b LSTM) · 11.272 s
- **Làm gì**: cửa sổ 24 giờ, 8 epoch cố định (không early stopping, D13).
- **Số chính** (M2 / M3a / M3b): down 6h .386/.078/.171; down 24h .423/.335/.405; up 6h .352/.362/.314; up 24h .641/.576/.607.
- **Kết quả**: down 6h **cả hai NEGATIVE** so với M2 (−.308, −.215); TCN không vượt luật ở down 6h; LSTM vs M0 ở up 24h +.367 CONTRIBUTES (nhưng M2 vẫn tốt hơn).
- **Ý nghĩa**: đưa thêm cấu trúc thời gian bằng deep learning **không giúp**, nhiều khả năng do ít dương + dữ liệu nhỏ.

### S6 – Mô hình đồ thị (M5a GraphSAGE, M5b GAT, M5x per-coin) · 18.115 s
- **Làm gì**: đồ thị coin–coin với cạnh gián tiếp qua pool Curve 3CRV (D14); M5x là XGBoost từng coin làm đối chứng.
- **Số chính** (M2 / M5x / M5a / M5b): down 6h .386/.187/.107/.055; down 24h .423/.351/.312/.108; up 6h .352/.348/.236/.096; up 24h .641/.658/.647/.155.
- **Kết quả**: đồ thị **không giúp**; GAT kém rõ rệt (có thể chưa đủ huấn luyện, chưa kiểm chứng).
- **[sửa 11/11]** S6 chạy lại với 3 cạnh UST (thăm dò, 11/11): vẫn không có bằng chứng đồ thị giúp; chênh lệch cạnh mới − cũ nhỏ hơn dao động giữa seed (PR-AUC 0,08–0,13); M5a không bắt USDT ở Terra dù có cạnh UST.
- **Ý nghĩa**: giả thuyết "lan truyền giữa các coin qua đồ thị cải thiện dự báo" **không được ủng hộ** bởi dữ liệu hiện có (2 sự kiện lan truyền; cần ≈55 cụm để phát hiện ΔAUC≈0,054).

### S7 – Khái quát hóa (LOEO vs walk-forward vs LOSO) · 1.972 s
- **Làm gì**: kiểm cùng mô hình M2 theo 3 kiểu chia: LOEO (bỏ sự kiện), **walk-forward** (huấn luyện quá khứ, test tương lai), **LOSO** (bỏ cả coin).
- **Số chính** (PR-AUC M2: LOEO / walk-forward / LOSO): down 6h .386/.218/.068; down 24h .423/.149/.008; up 6h .352/.228/.003; up 24h .641/.356/.001.
- **Kết quả**: walk-forward vs M0: down 6h +.177 CONTRIBUTES, up 24h +.300 CONTRIBUTES; LOSO down 24h −.147 NEGATIVE. (Phạm vi `all`.)
- **Ý nghĩa**: **LOEO lạc quan**; walk-forward thấp hơn nhiều; **LOSO ≈ ngẫu nhiên**, tức mô hình **không chuyển sang coin chưa thấy**.

---

## 3. Phân tích bổ sung sau kết quả (post-hoc, dán nhãn "bổ sung sau kết quả")

Chạy từ OOF đã lưu hoặc script ngoài `train_v2/` (hash mã run1 không đổi), nằm ở `docs/post_hoc/` và `research/`. Chỉ dùng để diễn giải, không dùng để chọn lại mô hình (SPEC §15).

### 3.1 M2 vs M0_dir (so sánh công bằng) — **[sửa 11/11]**
- **Phạm vi `all`, up 24h**: M2 +.126 [.036; .205], M2p +.152 [.053; .242] → CONTRIBUTES. Là ô duy nhất; ~72% hàng dương của ô này thuộc LUSD/FRAX.
- **Down 6h / 24h, up 6h (`all`)**: Δ ≈ 0,01–0,07, CI rộng → WEAK_EVIDENCE.
- **Down 1h**: ước lượng điểm −.13 đến −.15 nhưng chỉ 14 hàng dương → INSUFFICIENT_POWER (không phải NEGATIVE).
- **5coin**: ngưỡng 1% không ô nào đủ lực (3–4 cụm); ngưỡng 0,5% (7–8 cụm): M2 − M0_dir từ −0,05 đến −0,09, không ô nào hơn luật (độ nhạy ngưỡng, BỀN). Báo cáo P3.

### 3.2 Từng sự kiện (Terra, SVB, USDe …)
Phân tích mô tả. Lưu ý khi nói: cột **FA/tháng không so sánh được với cảnh báo giả vận hành** (cửa sổ ±7 ngày dày sự kiện); **lead có thể lớn hơn horizon** (định nghĩa lỏng hơn pipeline chính); PR-AUC từng sự kiện dựa trên rất ít hàng dương. **[sửa 11/11]** Event study (10/11, 3 ca): không có bằng chứng M2 cảnh báo sớm hơn luật ổn định; ở Terra cả hai bắt 24/24 hàng dương, M2 nhiễu hơn (53 vs 21 cảnh báo giả trong 7 ngày).

### 3.3 Lan truyền (contagion) quanh Terra và SVB
Phân tích mô tả, không kết luận nhân quả. **[sửa 11/11]** DAI mất neo 2 giờ sau USDC, USDT 64 giờ sau UST: thứ tự thời gian phù hợp giả thuyết; M0_dir (chỉ dùng giá của chính coin) cũng cảnh báo trước onset, nên không chứng minh truyền tín hiệu.

### 3.4 Nhạy cảm LUSD
Loại cụm chỉ-LUSD (D6) chưa bắt được artifact ở mức hàng; **S8 (08/11)** chỉ ra LUSD/FRAX chi phối PR-AUC gộp và dẫn tới phạm vi 5coin. Cần nêu khi bị hỏi về độ vững.

### 3.5 Hiệu chỉnh và điểm vận hành
Reliability, ECE, operating points tổng hợp ở file 6_ và 7_. Bảng P/R/F1 ở 5coin (10/11): M0_dir F1 0,321, M2p 0,258, M2 0,210 (down 24h, FPR 1%).

### 3.6 Thêm sau 07/11 [mới 11/11]
- **S8 (08/11):** SHAP/permutation down 24h; E_macro có SHAP 29% nhưng permutation ≈ 0 (dấu thời kỳ).
- **Split ablation (09/11):** M2 PR-AUC 0,92–0,99 khi chia ngẫu nhiên theo dòng vs ≈0,4 LOEO; 99,6% hàng dương test có cùng sự kiện trong train.
- **Độ nhạy ngưỡng (10/11):** bền ở 0,5%; 3% không kiểm được.
- **Độ dài sự kiện (11/11):** n = 2 giờ ở 0,5%, 5coin, 4/4 ô đủ lực: BỀN (M2 không hơn M0_dir); n = 4 giờ không làm (XY không có nhãn).
- **S6 đa seed (11/11):** 6 seed; ồn PR-AUC ≈ 0,1; M5a không hơn M5x, M5b kém hơn ở `all`; 5coin không đủ lực.
- **LOGO 5coin, S6 cạnh UST, P3 (11/11).**

---

## 4. Từ khóa – giải thích ngắn (để cả nhóm cùng nói một ngôn ngữ)

### 4.1 Dữ liệu và nhãn
| Từ khóa | Nghĩa ngắn |
|---|---|
| **Depeg** | Giá stablecoin lệch khỏi neo (1 USD); ở đây ngưỡng 1% |
| **Onset** | Thời điểm *bắt đầu* vượt 1%; nhãn dương = có onset trong (t, t+h] |
| **Horizon 1h/6h/24h** | Khoảng nhìn trước cần cảnh báo |
| **down / up** | Lệch xuống / lệch lên so với neo |
| **Cell (ô)** | Một cặp (hướng × horizon); có 6 ô chính |
| **Eligible rows** | Hàng đủ điều kiện (đủ dữ liệu, không nằm trong sự kiện đang diễn ra) |
| **Prevalence** | Tỉ lệ hàng dương; PR-AUC của mô hình ngẫu nhiên ≈ prevalence |
| **Cluster (cụm sự kiện)** | Nhóm sự kiện liên quan, gom theo cửa sổ 72h; **đơn vị độc lập thật** |
| **Group A/B/C/D/E_macro/E_news** | Sáu nhóm đặc trưng (xem mục 1) |
| **`_missing` flags** | Cờ cho biết đặc trưng thiếu (14 cờ) |
| **XY v4.10** | Phiên bản bộ dữ liệu X (đặc trưng) và Y (nhãn) |
| **GOLD marker** | Dấu phê duyệt khóa dữ liệu trước khi chạy thật |
| **SHA256** | Mã băm xác nhận dữ liệu không bị đổi |
| **Cohorts**: all / dev_notna / own / common | Tập coin dùng để đánh giá; **common** = 6 coin không có UST, dùng để kết luận (D10) |
| **Phạm vi `all` / 5coin / 4conn** [mới 11/11] | `all` = 7 coin (artifact LUSD/FRAX); 5coin = bỏ LUSD, FRAX (phạm vi chính); 4conn = bỏ thêm UST |

### 4.2 Mô hình
| Mã | Mô hình | Vai trò |
|---|---|---|
| **M0** | Luật |A_dev_signed| | Baseline luật đơn giản |
| **M0_dir_down / up** | Luật có hướng | Baseline mạnh hơn (D7) |
| **M1** | Logistic Regression | Mô hình tuyến tính |
| **M2** | LightGBM (200 cây, lr 0,05, 15 lá) | Mô hình chính |
| **M2p** | XGBoost (200, depth 4) | Đối chứng cây |
| **M3a / M3b** | TCN / LSTM (cửa sổ 24h, 8 epoch) | Mô hình chuỗi |
| **M4a** | Early fusion | Ghép đặc trưng trước khi học |
| **M4b** | Late fusion | M2 từng nhóm → Logistic meta |
| **M5a / M5b** | GraphSAGE / GAT | Mô hình đồ thị |
| **M5x** | XGBoost từng coin | Đối chứng cho đồ thị |
| **`*_direct`** | Biến thể cạnh trực tiếp | Dùng đối chiếu cạnh gián tiếp |
| **Platt scaling** | Hiệu chỉnh xác suất | Học trên tập validation |

### 4.3 Chia dữ liệu và đánh giá
| Từ khóa | Nghĩa ngắn |
|---|---|
| **LOEO** (Leave-One-Event-Out) | Giữ lại **một cụm sự kiện** làm test (±7 ngày), huấn luyện phần còn lại; 8 fold. Đây là câu trả lời "giấu một sự kiện chưa từng thấy" |
| **Purge + embargo** | Bỏ 24h trước và sau cửa sổ test khỏi train để tránh rò rỉ thông tin |
| **Validation block** | Khối 30 ngày ngẫu nhiên để chỉnh Platt và chọn ngưỡng |
| **θ_alert** | Ngưỡng cảnh báo, chọn từ validation sao cho FPR ≤ 1% |
| **Walk-forward** | Huấn luyện quá khứ, test 90 ngày kế tiếp (train ≥ 365 ngày); sát thực tế triển khai |
| **LOSO** (Leave-One-Stablecoin-Out) | Bỏ cả một coin; kiểm khái quát sang coin mới |
| **OOF (out-of-fold)** | Dự đoán trên phần test của mọi fold, gộp lại để tính độ đo |
| **Ladder L0–L6** | Thêm nhóm đặc trưng dần dần |
| **LOGO** | Bỏ một nhóm khỏi bộ đầy đủ (`FULL_MINUS_group`) |
| **INSUFFICIENT_POS** | Fold test có <10 hàng dương; giữ trong OOF gộp, không báo từng fold (D3) |

### 4.4 Thống kê
| Từ khóa | Nghĩa ngắn |
|---|---|
| **Cluster bootstrap** | Lấy mẫu lại **theo cụm/fold** (n = 1000 ở pipeline; 500–1000 ở post-hoc), có ghép cặp (paired) giữa hai mô hình |
| **CI95** | Khoảng tin cậy 95% của hiệu PR-AUC; chứa 0 → chưa đủ bằng chứng |
| **Δ (ΔPR-AUC)** | Hiệu PR-AUC giữa hai mô hình (A − B) |
| **MDE** (minimum detectable effect) | Hiệu nhỏ nhất có thể phát hiện: SD 0,143; 8 cụm ≈ 0,142; 15 ≈ 0,104; 25 ≈ 0,080 |
| **Evidence triangle** | Ba điều kiện: (a) trung vị ΔPR-AUC > 0; (b) CI95 loại trừ 0; (c) lead ≥ +1h hoặc ΔPR ≥ 0,02 hoặc ECE giảm ≥ 0,02 |
| **Verdict** | CONTRIBUTES (đủ ba) · WEAK_EVIDENCE · NO_EVIDENCE · NEGATIVE (kém hơn có ý nghĩa) · INSUFFICIENT_POWER (không đủ dương/cụm) |
| **NO_LIFT_OVER_RULE** | Mô hình không vượt luật M0 |
| **Ô đủ lực** [mới 11/11] | ≥30 hàng dương và ≥5 cụm dương trong phạm vi đang chấm |

### 4.5 Độ đo
| Độ đo | Đọc thế nào |
|---|---|
| **PR-AUC** (chính) | Diện tích dưới đường Precision–Recall; nhạy với dữ liệu mất cân bằng. Ngẫu nhiên ≈ prevalence; 1,0 là hoàn hảo |
| **Recall@FPR 1% / 5%** | Tỉ lệ bắt được dương khi chỉ chấp nhận 1% / 5% báo động giả trên âm |
| **Event detection rate** | Tỉ lệ **sự kiện** (không phải hàng) được cảnh báo ít nhất một lần trước onset |
| **Lead time** (median / p25 / p75) | Báo trước bao nhiêu giờ so với onset |
| **False alerts / month** | Số cảnh báo giả mỗi tháng (gánh nặng vận hành) |
| **Brier score** | Sai số bình phương của xác suất; thấp là tốt |
| **ECE** (expected calibration error, 10 bin) | Độ lệch giữa xác suất dự báo và tần suất thật |
| **Reliability diagram** | Biểu đồ hiệu chỉnh xác suất |

### 4.6 Quy trình và quyết định
| Từ khóa | Nghĩa ngắn |
|---|---|
| **SPEC TRAIN r2** | Đặc tả đăng ký trước (`TRAIN_V2_SPEC_PREREG`); không chỉnh sau khi xem kết quả (§15) |
| **D1–D14** | 14 quyết định thiết kế đã khóa (`SPEC_DECISIONS`); ví dụ D7 M0_dir, D10 dùng cohort common, D13 không early stopping, D14 cạnh gián tiếp |
| **STAGE_DONE / CELL_DONE / RUN.json** | Dấu hoàn thành giai đoạn/ô; `code_tree_sha256` khóa mã nguồn |
| **Real mode** | Chạy thật, cấm tham số nhanh (`--quick`) |
| **Post-hoc** | Phân tích làm *sau* khi biết kết quả; luôn dán nhãn |

---

## 5. Cách đọc các con số: "tốt" nghĩa là gì?

- **PR-AUC không có thang tuyệt đối.** Phải so với (i) prevalence (ngẫu nhiên), (ii) M0 và M0_dir. Ví dụ up 24h M2 = .641 so với prevalence ≈ .004 là gấp hàng trăm lần ngẫu nhiên, **nhưng so sánh với ngẫu nhiên không phải bằng chứng**. Bằng chứng là Δ so với M0_dir, và phải ở phạm vi 5coin, ô đủ lực.
- **Con số cao nhưng CI chứa 0 → không kết luận.** Ví dụ down 24h M2p vs M0: +.170 nhưng CI [−.148; .282].
- **Thứ tự độ tin cậy** của các cách chia: walk-forward (sát thực tế) > LOEO (lạc quan) >> chia ngẫu nhiên (ảo, 0,92–0,99); LOSO (khái quát sang coin mới) hiện không đạt.
- **Lead time dài chưa chắc tốt**: M0 phát hiện sớm vì giá đã bắt đầu lệch; giá trị thêm của mô hình học là lead/ΔPR so với M0, không phải lead tuyệt đối.
- **Số cụm quyết định sức mạnh thống kê**: 8 cụm (down) → MDE ≈ .142; 3–4 cụm ở 5coin → MDE ≈ 0,20–0,23. Vì vậy "NO_EVIDENCE"/"INSUFFICIENT_POWER" nghĩa là *chưa chứng minh được*, không phải *không có*.

---

## 6. Kết quả này ảnh hưởng thế nào tới đề tài (RQ1–RQ3) — **[sửa 11/11]**

| RQ | Trả lời hiện tại | Độ tin cậy |
|---|---|---|
| **RQ1** – Nguồn dữ liệu nào mang tín hiệu cảnh báo sớm? | Ở `all`: **A (giá) và B (on-chain)**; ở 5coin (phạm vi chính): **chưa có nhóm nào có bằng chứng** (A dương nhất quán, dưới MDE). Tín hiệu A chủ yếu là độ lệch giá của chính coin. C, D, E_macro, E_news: không đóng góp riêng | Thấp–trung bình (3–8 cụm) |
| **RQ2** – Kết hợp nguồn/kiến trúc phức tạp có giúp không? | **Không có bằng chứng**: fusion, TCN/LSTM, GNN không vượt LightGBM đơn; M2 không hơn luật có hướng ở 5coin. Chắc nhất: chia ngẫu nhiên làm số tăng ảo (0,4 → 0,99) | Khá (âm nhất quán) |
| **RQ3** – Đồ thị/lan truyền | Đồ thị (kể cả cạnh UST) không có bằng chứng giúp; kết quả GNN nhạy seed. Mô tả: DAI sau USDC 2h, USDT sau UST 64h; M0_dir cảnh báo tương đương | Mô tả; thiếu lực (2 sự kiện lan truyền, cần ≈55 cụm) |

**Tác động tới đề tài**: không làm sụp đề tài, vì thiết kế hỏi "có chứng cứ hay không". Câu trả lời trung thực: "giá và on-chain mang thông tin nhưng phần lớn đã nằm trong độ lệch giá của chính coin; kiến trúc phức tạp không giúp; chia ngẫu nhiên đánh lừa; dữ liệu hiện có không đủ sức để khẳng định *không có* hiệu ứng". Rủi ro là **cách trình bày**: nếu nói "mô hình dự báo depeg tốt" thì sai.

---

## 7. Phương pháp đã làm (để trả lời "làm thế nào")

1. **Khóa dữ liệu + kiểm toán**: audit XY v4.10, SHA256, GOLD marker, manifest.
2. **Đăng ký trước**: SPEC TRAIN r2 và D1–D14 (ngưỡng, cohort, verdict, MDE) chốt trước khi chạy.
3. **Chia dữ liệu chống rò rỉ**: LOEO theo cụm hệ thống 72h, purge + embargo 24h; kiểm bổ sung bằng walk-forward, LOSO và split ablation.
4. **Baseline mạnh**: M0 và M0_dir; mọi kết luận "có ích" phải so với chúng.
5. **Ngưỡng và hiệu chỉnh** chọn trên validation (FPR ≤ 1%), không dùng test.
6. **Suy luận thống kê theo cụm**: cluster bootstrap có ghép cặp, MDE, tam giác bằng chứng và verdict rời rạc.
7. **Cổng pipeline**: `STAGE_DONE`, `RUN.json` + hash mã nguồn, caching `CELL_DONE`, chạy `--mode real` không cho tham số tắt.
8. **Không chỉnh sau kết quả**; mọi phân tích thêm gắn nhãn post-hoc, viết quy tắc trước khi chạy, có kiểm tái lập, để ngoài thư mục có hash.

---

## 8. Điều phải nói thật với nhóm (hạn chế) — **[sửa 11/11]**

- **Rà soát không độc lập**: Claude vừa làm vừa tự kiểm (rà soát độc lập dự kiến 21–23/11).
- **GOLD được ký trước khi kiểm nội dung dữ liệu** (đã công khai, sau đó có audit riêng).
- **Cụm sự kiện ít** (8/15/25 ở `all`; 3–8 ở 5coin): sức mạnh thống kê thấp, nhiều ô chỉ kết luận được "chưa đủ bằng chứng".
- **Artifact LUSD/FRAX** ở phạm vi `all`: số gộp của run1 bị chi phối; phạm vi chính là 5coin.
- **Ô 1 giờ không diễn giải được** (14–15 dương).
- **Mô hình học không hơn luật có hướng ở 5coin** ở ô đủ lực; down có thể khá hơn luật đơn giản nhẹ.
- **Không khái quát sang coin mới** (LOSO ≈ ngẫu nhiên).
- **LOEO lạc quan** so với walk-forward.
- **Kết quả mạng sâu nhạy với cấu hình và seed**; GAT có thể chưa đủ huấn luyện (chưa xác minh).
- **Chưa làm**: độ dài sự kiện 4h (XY không có nhãn), độ trễ tin, TFT, T-GNN, attention (R4 đã có script, chờ chạy). (Đã làm sau 07/11: SHAP down 24h, split ablation, ngưỡng 0,5%/3%, độ dài 2h, S6 đa seed.)
- **UST/USDe**: UST-3CRV đã thu và nối vào đồ thị (thăm dò 11/11, không đổi kết luận); USDe chưa có pool; XY v4.11 đề nghị không làm trước hạn.

---

## 9. Câu hỏi dự kiến và cách trả lời — **[sửa 11/11]**

**Q1. Kết quả có tốt không?**
Trung thực: khiêm tốn. Bằng chứng rõ nhất là về **cách đánh giá** (chia ngẫu nhiên đánh lừa) và về **giới hạn dữ liệu**; về mô hình, ở 5 coin chính không có bằng chứng hơn luật có hướng. Giá trị đề tài nằm ở quy trình chặt và kết quả âm có kiểm soát.

**Q2. Mô hình thật sự dự báo được depeg chứ?**
Không nói được như vậy. Ở `all` có tín hiệu ở up 24h nhưng bị artifact LUSD/FRAX; ở 5coin không chứng minh được hơn luật có hướng. Ô 1h không đánh giá được.

**Q3. Khi nào mới "test" trên dữ liệu chưa từng thấy?**
Mỗi fold LOEO giấu hẳn một cụm sự kiện (±7 ngày, purge + embargo) rồi dự đoán; walk-forward giấu tương lai; LOSO giấu cả coin. Cả ba đã chạy ở S7. Kiểm tra độc lập thật sự chỉ có với dữ liệu sau 2026-06-30.

**Q4. Sao PR-AUC thấp?**
Vì prevalence cực nhỏ; PR-AUC phải so với baseline, không với 1,0. Xem mục 5.

**Q5. Sao deep learning/GNN không tốt hơn?**
Ít dương, ít cụm, dữ liệu nhỏ; thiết kế 8 epoch cố định (D13) không tinh chỉnh; kết quả GNN còn nhạy seed. Đã đăng ký trước, không được tối ưu sau (SPEC §15).

**Q6. Vì sao tin được số liệu?**
Dữ liệu khóa bằng hash; mã khóa bằng hash; mọi chạy thêm có kiểm tái lập; kết luận qua bootstrap theo cụm; thừa nhận hạn chế ở mục 8.

**Q7. NotebookLM nói "RẤT TỐT" / "160× so với ngẫu nhiên" thì sao?**
Nó so với ngẫu nhiên và với M0 yếu, trên phạm vi `all`. So với M0_dir ở 5coin không có bằng chứng mô hình hơn.

**Q8. Có cần chạy thêm?**
Đã làm nhiều post-hoc (xem mục 3.6). Đã chạy xong: S6 đa seed, độ dài 2h, phân tích mô tả lan truyền. Còn lại theo `ke_hoach_chot_aiml_2026-11-11`: attention M5b (R4), SHAP down 6h (R3); đóng băng thí nghiệm 24/11.

---

## 10. Đề xuất cho nhóm quyết định — **[sửa 11/11]**

1. **Khung thông điệp** của báo cáo: "chứng cứ theo nguồn dữ liệu và theo kiến trúc, có cảnh báo giới hạn", không phải "hệ thống dự báo depeg".
2. **Ô nào đưa vào kết luận chính**: 5coin, ô đủ lực (ngưỡng 0,5%); các ô 1% và phạm vi `all` chỉ mô tả; loại ô 1h khỏi diễn giải.
3. **`run2_exploratory`**: không mở run riêng; các phân tích thêm đã làm ở `research/` có nhãn post-hoc.
4. **Thu thập UST/USDe** (XY v4.11): đề nghị đóng; ghi vào hướng mở rộng (Minh duyệt ở cổng 17/11).
5. **Ai rà soát độc lập** trước khi nộp: phiên rà soát ngữ cảnh sạch 21–23/11 (T10) và, nếu có thể, một người trong nhóm.

---

## Phụ lục: tệp để mở khi cần số chi tiết

- Báo cáo đầy đủ S0–S7: `claude/bao_cao_ket_qua_train_v2_s0_s7_2026-11-07.md` (diễn giải đã có đính chính: `claude/dinh_chinh_cac_bao_cao_cu_2026-11-11.md`)
- Báo cáo post-hoc 07/11: `claude/bao_cao_post_hoc_train_v2_2026-11-07.md` (xem đính chính)
- Bảng điểm giả thuyết: `claude/bang_diem_gia_thuyet_2026-11-11.md`
- LOGO 5coin: `claude/bao_cao_logo_5coin_2026-11-11.md`; M2 vs M0_dir: `claude/bao_cao_m2_vs_m0dir_2026-11-11.md`
- Kết quả thô: `E:\BlockChains\depegguard-ml\data\evaluation\train_v2\run1\` (mỗi stage có `report.md`, `sets.csv`, `comparisons.csv`, …)
- Post-hoc CSV: `E:\BlockChains\depegguard-ml\docs\post_hoc\`
- Đặc tả và quyết định: `TRAIN_V2_SPEC_PREREG_2026-11-02.md`, `SPEC_DECISIONS_2026-11-04.md`
