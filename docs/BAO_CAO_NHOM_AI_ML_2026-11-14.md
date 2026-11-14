# Báo cáo nhóm — phần AI/ML của Bài tập 10 (DepegGuard)

Người soạn: Claude cho Minh · Ngày: 2026-11-14 · Dùng cho buổi trình bày nội bộ với các thành viên nhóm (**chưa phải báo cáo cho thầy**).
Mục đích: để cả nhóm hiểu đã làm gì, kết quả chính là gì, có nói được gì với hai bài báo tham khảo không, và chuẩn bị cho phần Smart Contract/DApp.

---

## 0. Tóm tắt một hơi (đọc được trong 30 giây)

1. **Bài toán:** dự báo stablecoin mất neo ≥ 1 % trong 1 h / 6 h / 24 h tới, hai chiều (giảm / tăng), dùng dữ liệu đa nguồn (giá, on-chain, DeFi, dự trữ, tin tức, vĩ mô).
2. **Đã chạy:** 11 họ mô hình (luật, hồi quy, cây, chuỗi thời gian, hợp nhất, đồ thị tĩnh và động) trên 164 đặc trưng × 7 stablecoin × 6 ô nhãn, cộng 9 thí nghiệm hậu kiểm.
3. **Kết quả chính:** trên 5 coin thực sự đo được (bỏ LUSD/FRAX), **không mô hình học nào hơn luật đơn giản `−độ lệch giá có dấu` (M0_dir) một cách đủ mạnh.** 14/14 giả thuyết đã có kết luận; chỉ 1 ỦNG HỘ.
4. **Kết quả mạnh nhất, cũng là đóng góp đáng nói nhất:** khi đổi cách chia train/test từ **chia theo sự kiện** sang **chia ngẫu nhiên theo dòng**, PR-AUC nhảy từ ≈ 0,4 lên 0,92–0,99, và 99,6 % hàng dương trong test chia sẻ sự kiện với train. Nói cách khác, **chia ngẫu nhiên tạo ảo giác về độ chính xác** — đúng là cách hai bài báo tham khảo đã làm.
5. **Nguyên nhân gốc:** 8 cụm sự kiện khủng hoảng, cần ≈ 55 để có đủ sức thống kê. Không có kỹ thuật nào sửa được n = 8. **Đây là trần dữ liệu, không phải trần kỹ năng.**

---

## 1. Bài toán nói bằng một câu

> "Cho các đặc trưng đến thời điểm t, dự báo có hay không xảy ra sự kiện **giá stablecoin lệch ≥ 1 % khỏi 1 USD trong (t, t + h]**, với h = 1 h, 6 h, 24 h, hai chiều (down, up)."

Nhãn là **cụm sự kiện**, không phải từng giờ lệch. Hai định nghĩa chiều down và up tách riêng vì cơ chế khác nhau (flight-to-safety vs mất niềm tin).

---

## 2. Dữ liệu — XY v4.10

| Mục | Số |
|---|---|
| Hàng dữ liệu tổng cộng | 312.396 (từng giờ) |
| Số stablecoin | 7 (DAI, USDC, USDT, USDe, UST, LUSD, FRAX) |
| Khoảng thời gian | 2017-03-29 → 2026-06-30 |
| Số đặc trưng số | 164 (+ 14 cờ thiếu) |
| Nhóm đặc trưng | A giá / B on-chain / C DeFi / D dự trữ / E_macro / E_news |
| NaN trung bình | 54,6 % (có cấu trúc, không điền 0) |

**Số lượng sự kiện (từ 2021, phạm vi kết luận chính):**

| Ô | Hàng đủ điều kiện | Hàng dương từ 2021 | Cụm dương từ 2021 |
|---|---|---|---|
| down 1 h | 209.739 | 14 | 8 |
| down 6 h | 199.441 | **70** | **8** |
| down 24 h | 188.011 | **244** | **8** |
| up 1 h | 207.896 | 15 | 10 |
| up 6 h | 199.062 | 60 | 15 |
| up 24 h | 189.104 | 254 | 25 |

Trong 8 cụm down: Terra 05/2022 (FRAX, LUSD, USDT, UST), SVB 03/2023 (DAI, FRAX, LUSD, USDC), và 6 cụm một-coin (LUSD × 4, USDT 11/2022, USDe 10/2025).
**LUSD chiếm 8/16 onset** → ở phạm vi `all` (gồm cả 7 coin) kết quả bị LUSD/FRAX chi phối. Vì vậy phạm vi chính là **5coin** (DAI, USDC, USDT, USDe, UST).

---

## 3. Các mô hình đã chạy

| Mã | Tên | Loại | Chạy ở đâu | Nói gì |
|---|---|---|---|---|
| M0 | Luật `|A_dev| ≥ θ` | Luật, không học | Baseline bắt buộc | Chỉ xét độ lớn lệch giá |
| **M0_dir** | Luật `−A_dev_signed ≥ θ` (và `+` cho up) | Luật, có hướng | **Baseline phụ, D7** | **Mạnh nhất trong các baseline** |
| M1 | Logistic Regression | Tuyến tính | — | Yếu ở down |
| M2 | **LightGBM** | Cây | — | Baseline chính của mô hình học |
| M2p | XGBoost | Cây | — | Gần như M2 |
| M4a | Early Fusion (M2 trên toàn bộ cột + cờ nhóm) | Hợp nhất sớm | — | ≈ M2 |
| M4b | Late Fusion (meta-learner trên logit nhóm) | Hợp nhất muộn | — | Thấp hơn M2 ở down |
| M3a | TCN (cửa sổ 24 h) | Chuỗi thời gian | 8 epoch cố định | Thua M2 ở down |
| M3b | LSTM | Chuỗi thời gian | 8 epoch cố định | Thua M2 ở down |
| M3c | TFT | Chuỗi thời gian | **Không làm** (D13) | Tuyên bố trước |
| M5a | GraphSAGE | Đồ thị tĩnh, 2 tầng | 7 node, 3 họ cạnh | ≈ M5x |
| M5b | GAT | Đồ thị tĩnh, 2 tầng | — | **Kém** ở cấu hình cố định |
| M5x | XGBoost từng coin | Baseline cho GNN | Không dùng láng giềng | Chuẩn so sánh của RQ3 |
| M5a_dyn / M5b_dyn | GNN tĩnh có trọng số cạnh theo thời gian | Thăm dò (R5) | 48 lần huấn luyện | Không hơn bản cố định |
| **T-GNN / TGN** | Dynamic graph đầy đủ | — | **Không làm** | Tuyên bố trước |

**Hai mô hình cần giải thích khi trình bày:**
- **M0_dir** = "nếu giá DƯỚI 1 USD ≥ θ phần trăm thì cảnh báo depeg xuống". Không có mô hình nào, chỉ là một luật ngưỡng. Vì đề cho phép baseline đơn giản và vì phần lớn depeg lịch sử là chiều xuống nên luật này rất khó bị đánh bại.
- **GAT ở cấu hình đã đăng ký kém:** đây là do giao thức đóng băng 8 epoch không có early stopping, không phải GAT về bản chất kém. Phải nói "dưới cấu hình đã đăng ký", không nói "GAT dở".

---

## 4. Các thí nghiệm hậu kiểm (post-hoc) — làm thêm sau khi có run1

| ID | Mục đích | Chạy gì | Kết quả rút ra |
|---|---|---|---|
| R1 | Đo ồn seed của GNN | S6 chạy 6 seed, 3 mô hình, 2 ô | Khoảng ồn PR-AUC = 0,04–0,13. Mọi so sánh GNN 1 seed phải kèm khoảng này |
| R2 | Độ dài sự kiện n = 2 h có đổi kết luận không | Chạy lại 4 ô 5coin | 4/4 ô 0 CONTRIBUTES, 6 cụm/ô, không đổi |
| R3 | Giải thích M2 ở down 6 h | TreeSHAP + hoán vị khối 24 h, 2 fold Terra/SVB | Bỏ A giảm PR-AUC nhiều nhất, trong A tín hiệu là `A_dev_signed` (độ lệch giá). Spread, CEX–DEX, mất cân bằng ≈ 0 |
| R4 | Attention của GAT có bám cạnh có nghĩa kinh tế không | M5b Terra/SVB | Attention gần đều giữa 3 coin, hiệu sự kiện − nền −0,014…−0,024 |
| R5 | GNN có trọng số cạnh theo thời gian có hơn không | GraphSAGE/GAT, 48 lần huấn luyện, 2 họ cạnh (3pool, USDC→DAI) | 0 CONTRIBUTES, 0 NEGATIVE. Không hơn bản cố định |
| Split ablation | Đo ảnh hưởng của cách chia | 3 cách: LOEO, khối 14 ngày, ngẫu nhiên theo dòng | **Kết quả mạnh nhất, xem mục 6.2** |
| Độ nhạy ngưỡng | Hạ ngưỡng 1 % xuống 0,5 % | 4 ô 5coin | 4/4 ô đủ lực, 0 CONTRIBUTES, Δ âm. Ngưỡng 3 % **không kiểm được** (0 hàng dương up 5coin) |
| Event study | Phát hiện và cảnh báo giả quanh Terra/SVB/USDe | M0, M2, luật | Trước Terra M2 có 53/144 cảnh báo giả, luật 21/144; trên các coin khác M2 bằng 0 ở FPR 1 % |
| Cơ chế lan truyền | Mô tả 2 cặp đồng onset | 5coin: USDC→DAI 2 h, UST→USDT 64 h | Mô tả, không kiểm định |

---

## 5. Bảng kết quả chính — PR-AUC

**Cách đọc:** PR-AUC là diện tích dưới đường precision–recall. Càng cao càng tốt. "Tần suất nền" là mức của dự báo ngẫu nhiên; vượt nền nhiều mới có tín hiệu. CI95 là khoảng tin cậy bootstrap theo cụm (thay vì theo hàng).

### 5.1 Bảng chính: PR-AUC `all` (7 coin, chú ý: bị LUSD/FRAX chi phối)

| Mô hình | down 6 h | down 24 h | up 6 h | up 24 h |
|---|---|---|---|---|
| Tần suất nền | 0,007 | 0,024 | 0,0009 | 0,004 |
| **M0 (luật \|lệch\|)** | 0,130 | 0,285 | 0,091 | 0,240 |
| **M0_dir (luật có hướng)** | **0,341** | **0,424** | **0,318** | **0,501** |
| M1 | 0,088 | 0,190 | 0,422 | 0,609 |
| **M2 (LightGBM)** | 0,386 | 0,423 | 0,352 | 0,641 |
| M2p (XGBoost) | 0,388 | 0,455 | 0,399 | 0,670 |
| M3a (TCN) | 0,078 | 0,335 | 0,362 | 0,576 |
| M3b (LSTM) | 0,171 | 0,405 | 0,314 | 0,607 |
| M4a (Early Fusion) | 0,374 | 0,407 | 0,336 | 0,642 |
| M4b (Late Fusion) | 0,246 | 0,288 | 0,362 | 0,652 |
| M5x (XGB từng coin) | 0,187 | 0,351 | 0,348 | 0,658 |
| M5a (GraphSAGE) | 0,107 | 0,312 | 0,236 | 0,647 |
| M5b (GAT) | 0,055 | 0,108 | 0,096 | 0,155 |

**Đọc bảng này:** M2 đạt 0,386–0,641 — nhìn có vẻ mạnh so với nền 0,0009–0,024. Nhưng **M0_dir (một luật) đã đạt 0,318–0,501**, và CI của chênh lệch luôn chạm 0. Nên "mô hình học có hơn luật không" vẫn là câu không trả lời được ở phạm vi `all`.

### 5.2 Khái quát hóa (M2, S7)

| Ô | LOEO (chính) | Walk-forward | LOSO |
|---|---|---|---|
| down 6 h | 0,386 | 0,218 | 0,068 |
| down 24 h | 0,423 | 0,149 | **0,008** |
| up 6 h | 0,352 | 0,228 | 0,003 |
| up 24 h | 0,641 | 0,356 | **0,001** |

**Đọc:** walk-forward thấp hơn LOEO 0,12–0,29. LOSO (test = một coin chưa thấy) về bằng nền. **Mô hình không chuyển được sang coin mới.**

### 5.3 Phạm vi chính 5coin — nhãn 1 %

| Nhãn / phạm vi | Số ô đủ lực | ΔPR-AUC (M2 − M0_dir) | Verdict |
|---|---|---|---|
| 5coin, nhãn 1 % | 0/4 (mỗi ô chỉ 3–4 cụm dương) | — | **KHÔNG ĐỦ LỰC** |
| 5coin, nhãn 0,5 % | 4/4 (7–8 cụm) | **âm ở cả 4 ô**: −0,052 … −0,091; cận trên CI ≤ 0,043 | NO_EVIDENCE × 3, INSUFFICIENT_POWER × 1 |
| 5coin, nhãn 1 %, sự kiện dài ≥ 2 h | 4/4 (6 cụm) | 0 CONTRIBUTES | không đổi |

(Nguồn `bao_cao_m2_vs_m0dir`, `bao_cao_do_nhay_nguong`, `bao_cao_do_dai_su_kien`.) Tức là ở nơi đo đủ lực, mô hình học **không hơn** luật; ở nơi không đủ lực thì chưa kết luận được.

### 5.4 Độ hiệu chỉnh xác suất (RQ2-E4)

| Ô | Phạm vi | Brier | BSS | Đọc |
|---|---|---|---|---|
| down 24 h | 5coin | 0,0154 | **−0,01** | ~ bằng nền |
| down 6 h | 5coin | 0,0038 | +0,01 | ~ bằng nền |
| up 24 h | 5coin | 0,001070 | **−0,049** | kém nền |
| up 6 h | 5coin | 0,000256 | +0,0009 | **đúng bằng nền** |

**BSS ≈ 0 nghĩa là:** xác suất mô hình trả ra **không tốt hơn trả tần suất nền cho mọi hàng**. Phát hiện: mô hình dự báo xác suất thấp hơn thực tế ~30 lần (M2 ở down 24 h, 5coin: 0,00052 vs 0,01545 thật).

---

## 6. 5 kết quả quan trọng nhất (nói nhóm nghe cái nào trước)

### 6.1 Luật đơn giản là baseline rất mạnh — và các mô hình học không vượt được nó ở 5coin

Ba trên bốn ô 6h/24h của 5coin: Δ(M2 − M0_dir) âm hoặc không phân biệt được với 0. Đây là **phản bác trực tiếp** với giả thuyết "mô hình đa nguồn hơn mô hình đơn nguồn" (RQ2 của đề).

**Câu nói cho nhóm:** "Trên dữ liệu thật của 5 coin thực sự đo được, một luật `nếu giá dưới 1 USD ≥ θ thì cảnh báo` đã bắt gần hết sự kiện, và thêm 163 đặc trưng vào không chứng minh được có ích."

### 6.2 Random split tạo ảo giác — đây là đóng góp đáng nói nhất

| Cách chia | PR-AUC M2 (down 24 h) | % hàng dương test có cùng sự kiện trong train |
|---|---|---|
| Random theo dòng | **0,992** [0,977; 0,999] | **99,6 %** |
| Khối 14 ngày | ~ 0,4 | thấp |
| LOEO (chính) | 0,423 [0,153; 0,765] | **0** |
| LOSO | 0,008 | 0 |

**Câu nói cho nhóm:** "Nếu chia ngẫu nhiên theo dòng, PR-AUC nhảy từ 0,4 lên 0,99. Nhưng 99,6 % hàng dương trong test đã có cùng sự kiện trong train. Chia ngẫu nhiên không phải đang đánh giá khả năng dự báo mà đang đánh giá khả năng nhớ. Zhou & Yang chia random theo file, Lee et al. chia random phân tầng. Chúng ta không kiểm được dữ liệu của họ, nên chỉ nói: điểm số chia ngẫu nhiên cần đọc rất thận trọng."

### 6.3 Đồ thị không giúp được ở dữ liệu này

GraphSAGE ≈ M5x (XGBoost từng coin không dùng láng giềng); GAT kém hơn (dưới cấu hình cố định); dynamic GNN bản tối thiểu (R5) không hơn bản cố định; UST cô lập trong đồ thị vì thiếu dữ liệu pool. **Câu trả lời cho RQ3 là "không có bằng chứng đồ thị giúp", không phải "đồ thị vô ích".**

### 6.4 Nguyên nhân gốc là 8 cụm sự kiện

Để phát hiện một cải thiện cỡ 0,1 PR-AUC ở mức tin cậy thông thường cần **≈ 55 cụm khủng hoảng**. Có 8 ở `all`, 4 ở 5coin (nhãn 1 %). **Phần lớn kết luận "KHÔNG ĐỦ LỰC" là hệ quả trực tiếp của con số này.**

**Câu nói cho nhóm:** "Chúng ta không đụng trần kỹ năng, mà đụng trần dữ liệu. Depeg là sự kiện hiếm. Nếu có thêm 47 cụm khủng hoảng nữa may ra mới phân biệt được."

### 6.5 GNN nhạy seed, GAT đặc biệt — cấu hình quan trọng hơn kiến trúc

Ồn PR-AUC giữa 6 seed của GraphSAGE: 0,04–0,13. Ở up 6 h, bản động và bản tĩnh chỉ khác nhau 0,020 — **trong khoảng ồn seed**. Mọi kết luận GNN 1 seed không có nghĩa thống kê.

---

## 7. So với hai bài báo tham khảo

| Khía cạnh | Lee, Chiu & Hsieh (SSRN 4700764) | Zhou & Yang (SSRN 6182238) | Đề tài của Minh |
|---|---|---|---|
| Nhãn depeg | Tùy coin (USDC 2,19 %, DAI 1,92 %…) | Ngưỡng cố định | Ngưỡng 1 %, kiểm 0,5 % và 3 % |
| Cách chia | Random phân tầng | Random theo file (11/22 file × 5 lần) | **LOEO theo cụm sự kiện; có kiểm cả 3 cách** |
| Sức mạnh đo | Không có bootstrap theo cụm | Không có | Có MDE, CI95, tam giác bằng chứng |
| Đăng ký trước | Không có bằng chứng | Không có bằng chứng | **Có (TRAIN_V2_SPEC_PREREG)** |
| F1 (báo cáo của họ) | 0,25–0,857 (SMOTE chỉ cho USDC/DAI; tập test USDC/DAI chỉ 4 ca dương) | 0,215–0,369 (tham số chọn trên chính các lần chia báo cáo) | **Không so trực tiếp**: khác nhãn, khác dữ liệu, khác cách chia. Số của đề tài (F1 M2 tại FPR 1 % danh nghĩa, 5coin = 0,210; luật M0_dir 0,321) chỉ để biết cỡ |
| Precision | — | 0,129–0,259 | Không so trực tiếp |

**Câu nói cho nhóm (đúng với những gì đã đo):** "Trên **dữ liệu và mô hình của chúng ta**, chia ngẫu nhiên theo dòng cho PR-AUC 0,99 còn chia theo sự kiện cho 0,42, và 99,6 % hàng dương test có cùng sự kiện nằm trong train. Hai bài tham khảo cũng chia ngẫu nhiên, nên khi đọc điểm số của họ cần thận trọng với cùng vấn đề này. **Chúng ta không có dữ liệu của họ để kết luận họ bị rò rỉ**, nên không được nói 'họ sai'."

---

## 8. Điểm mạnh của đồ án (so với mức một bài tập môn học)

Ba thứ cả nhóm nên biết là chúng ta làm vượt mức yêu cầu:

1. **Đăng ký trước (pre-registration):** quy tắc verdict, tam giác bằng chứng, cổng MDE đã viết trước khi xem kết quả. Hai bài báo tham khảo không làm điều này.
2. **Split ablation (H2.5):** là kết quả mạnh nhất; nó cho thấy trên dữ liệu của chúng ta, cách chia ngẫu nhiên (cũng là cách hai bài tham khảo dùng) làm điểm số cao giả tạo. Giới hạn: chạy một seed, phạm vi `all`; 5coin cùng hướng nhưng không đủ lực.
3. **Đo ồn seed trước khi kết luận:** mọi so sánh GNN 1 seed phải kèm dải 0,04–0,13. Đây là chỗ sinh viên hầu như luôn sai và nhóm ta không sai.

---

## 9. Hạn chế — những chỗ thầy có thể hỏi

| Thầy có thể hỏi | Trả lời ngắn |
|---|---|
| "Horizon 1 h đâu?" | Đã chạy nhưng chỉ 6–15 hàng dương, dưới ngưỡng đủ lực. **Không trả lời được là một kết quả.** |
| "Sổ lệnh L2 (độ sâu) đâu?" | Không có, dữ liệu L2 lịch sử thường phải mua. Đã ghi là giới hạn (H1.1). |
| "Mạng xã hội?" | Chỉ có GDELT (tin). Mạng xã hội thực sự (Twitter/X) không thu thập. |
| "Bridge trong đồ thị đâu?" | Không có. XY v4.10 không có cột bridge. Ghi là giới hạn RQ3 (xem `BANG_DOI_CHIEU_DO_THI_VOI_DE`). |
| "R-GCN đâu?" | Đồ thị đồng nhất (1 loại node), mã gộp mọi họ cạnh vào 1 ma trận kề nhị phân. R-GCN cần dị thể, không làm kịp. |
| "TFT, TGN?" | Tuyên bố trước là không làm (D13), lý do: 8 cụm không đủ lực cho mô hình phức tạp hơn. |
| "Tại sao chỉ 1 ỦNG HỘ?" | Vì có đăng ký trước, MDE, cổng lực. Nếu dùng random split như hai bài kia, bảng này sẽ toàn 0,9x — và sai. |
| "LOSO cho GNN?" | Chưa chạy. LOSO chỉ cho M2. Nên nói "hướng mở rộng". |

---

## 10. Việc kết nối với phần Smart Contract/DApp (ngắn)

Kết quả nghiên cứu nói "**không mô hình học nào hơn luật đơn giản**", nên nếu DApp đưa điểm ML lên chain thì mâu thuẫn với chính bảng điểm của nhóm. Ba đề xuất:

1. **Đưa luật M0_dir lên chain, không phải mô hình.** Rẻ gas, kiểm toán được, đúng với kết luận.
2. **Neo hash mô hình (`faa404cf…`) + hash bảng kết quả lên chain** để có nguồn gốc kiểm chứng được.
3. **Hiển thị cảnh báo kèm FPR thật đo được** ("FPR thực 2–6 % trong vùng sự kiện, ≈ 1 % trên toàn vũ trụ; 8 cụm sự kiện"), không hiển thị "99 % accuracy".

(Phần này đang chờ Minh quyết. Nếu nhóm Smart Contract đã code hybrid M0_dir+M2 thì phải đổi.)

---

## 11. Kết luận ngắn để đóng buổi báo cáo

> "Phần AI/ML của đồ án không cho ra một bộ dự báo chạy được. Nó cho ra **một phép đo và một phép phản bác**: trên 5 coin với 8 cụm sự kiện và cách chia theo sự kiện, mô hình học không hơn luật đơn giản một cách có ý nghĩa. Và nếu dùng cách chia ngẫu nhiên như hai bài báo tham khảo, bảng kết quả này sẽ toàn 0,9x — nhưng sẽ sai, vì 99,6 % hàng dương test chia sẻ sự kiện với train. Đóng góp của nhóm là đã **đo được điều đó** chứ không phải đã xây được một mô hình tốt."

---

## 12. Nguồn số (nếu thành viên muốn tự kiểm)

Tất cả nằm trong project **Stablecoin Depeg Research**, thư mục `claude/`:
- Bảng điểm chốt 14 giả thuyết: `bang_diem_gia_thuyet_2026-11-13_final`
- Kết quả 8 giai đoạn S0–S7: `bao_cao_ket_qua_train_v2_s0_s7_2026-11-07`
- Split ablation: `ket_qua_split_ablation_2026-11-09`
- Đa seed GNN: `bao_cao_s6_da_seed_2026-11-11`
- Dynamic GNN (R5): `bao_cao_dyn_gnn_r5_2026-11-13`
- Đối chiếu với đề của thầy: `bang_doi_chieu_do_thi_voi_de_2026-11-14`
- Đã xử lý rà soát T10 và vòng rà soát 2: `bao_cao_xu_ly_t10_2026-11-13`
