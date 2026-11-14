# Bảng trả lời 3 câu hỏi nghiên cứu của Bài tập 10

Người soạn: Claude cho Minh · 2026-11-14. Nguồn số: `bang_diem_gia_thuyet_2026-11-13_final`. Mục đích: trả lời thẳng từng câu hỏi + từng giả thuyết của đề, dùng đi kèm bản `bao_cao_nhom_ai_ml_2026-11-14`.

**Cách đọc nhãn:**
- **ỦNG HỘ** — đã kiểm ở 5coin, có bằng chứng.
- **CHƯA ỦNG HỘ** — đã kiểm ở 5coin, không thấy bằng chứng (≠ "bác bỏ").
- **KHÔNG ĐỦ LỰC** — chưa đủ cụm sự kiện để kết luận (có hay không đều không).
- **KHÔNG KIỂM ĐƯỢC** — thiếu dữ liệu hoặc mô hình không chạy.
- **MÔ TẢ** — chỉ có số mô tả, không có kiểm định.

Phạm vi chính = **5coin** (DAI, USDC, USDT, USDe, UST). `all` (thêm LUSD/FRAX) chỉ tham khảo vì LUSD chiếm 8/16 sự kiện down.

---

## RQ1 — Nguồn dữ liệu nào cho tín hiệu cảnh báo sớm tốt nhất?

### Trả lời 1 câu
> **Không nguồn nào chứng minh được là đóng góp riêng ở 5coin.** Nhóm A (giá) chiếm phần lớn khả năng dự báo, nhưng là **qua `A_dev_signed` (độ lệch giá của chính coin)** — tức là thông tin mà luật M0_dir đã dùng. Các tín hiệu "được chờ đợi" (spread, độ sâu L2, CEX–DEX, whale, mạng xã hội) hoặc không có dữ liệu, hoặc có hoán vị ≈ 0.

### Bảng 5 giả thuyết của RQ1

| Giả thuyết | Kết luận | Bằng chứng chính | Giới hạn |
|---|---|---|---|
| **H1.1** Vi cấu trúc (spread, độ sâu L2, CEX–DEX, mất cân bằng) tốt nhất cho tín hiệu ngắn hạn | **Phần sổ lệnh L2, CEX–DEX: KHÔNG KIỂM ĐƯỢC. Phần còn lại: CHƯA ỦNG HỘ** | L2 không có (mất phí). 2 cột CEX–DEX "now" bị loại (available_time muộn hơn t). SHAP/hoán vị (R3, down 6h): `A_spread` 0,0001; `A_cexdex_gap` −0,001; `A_imb_vol_base_6h` 0,004; mất cân bằng dòng −0,011 → **đúng ba cái đề nhấn mạnh thì ≈ 0** | Không có dữ liệu L2 lịch sử công khai |
| **H1.2** Mint/burn, dòng vào sàn, whale, mất cân bằng Curve báo trước giá | **CHƯA ỦNG HỘ** | LOGO 5coin: B không CONTRIBUTES ở ô đủ lực nào (down 24h Δ −0,042; down 6h +0,075). Trong B chỉ `B_supply_net_change_1d` ổn định; `B_flow_large_sell_cnt_1h` hoán vị −0,018. Pool UST-3CRV ở Terra: tín hiệu 21 h, **không sớm hơn** M0_dir (45 h) và M2 (47 h) | Whale, mint/burn chi tiết không có nguồn. B_flow bị chi phối 1–2 đợt căng thẳng |
| **H1.3** USDC/USDT: dự trữ, quy đổi, tin phát hành quan trọng hơn | **KHÔNG ĐỦ LỰC** | Phụ lục A: ở `fiat_backed` D (dự trữ) PR-AUC 0,001–0,035 và E_news 0,001–0,012, so với A/B 0,13–0,19 — **ngược hướng giả thuyết**. Nhưng FULL (0,301 ở down 6h) > mọi nguồn đơn lẻ → tổ hợp có tác dụng | 1–3 cụm/ô, 6–72 hàng dương. D là dữ liệu quý/tháng, forward-fill |
| **H1.4** DAI/LUSD/FRAX: collateral, CR, lending, thanh lý quan trọng hơn | **KHÔNG ĐỦ LỰC** (FRAX: KHÔNG KIỂM ĐƯỢC) | C ở `crypto_collateralized` 0,31–0,41 (down), 0,801 (up 24h), ≈ 0 ở `fiat_backed` — **cùng hướng**. Nhưng A/B 0,45–0,68 còn cao hơn C. LOGO C không đóng góp riêng ở 5coin | Cặp DAI+LUSD bị LUSD chi phối (60% dương). FRAX: ô `hybrid` down 24h cho 1,000 ở cả 7 nhóm = artifact nhận diện coin |
| **H1.5** Mạng xã hội hữu ích khi gắn sự kiện, nhiễu/trễ | **Mạng xã hội: KHÔNG KIỂM ĐƯỢC. Tin GDELT: CHƯA ỦNG HỘ** | Không thu thập mạng xã hội (không có pipeline, không có API). E_news: LOGO 5coin không CONTRIBUTES; ở 0,5% up 24h bỏ E_news còn làm PR-AUC **tăng** nhẹ | Tin chỉ có từ 2021 và chỉ quanh cửa sổ sự kiện. Không nói "mạng xã hội vô ích" |

---

## RQ2 — Mô hình đa nguồn có dự báo depeg tốt hơn mô hình đơn nguồn không?

### Trả lời 1 câu
> **Không. Ở 5coin, mô hình học không hơn luật M0_dir một cách đủ mạnh; hợp nhất đa nguồn, TCN/LSTM, GNN đều không hơn M2.** Nhưng câu trả lời này chỉ có được **vì dùng LOEO**: nếu dùng random split như hai bài báo tham khảo thì bảng này sẽ toàn 0,9x — và sai, vì 99,6% hàng dương test chia sẻ sự kiện với train.

### Bảng 5 giả thuyết của RQ2

| Giả thuyết | Kết luận | Bằng chứng chính | Giới hạn |
|---|---|---|---|
| **H2.1** Đa nguồn tăng recall sự kiện nghiêm trọng | **CHƯA ỦNG HỘ** | 5coin down 24h, FPR 1% danh nghĩa: recall hàng M0_dir 0,444 — M2 0,479 — M2p 0,493, **nhưng FPR thực lần lượt 2,08% — 4,85% — 3,65%** → đa nguồn mua recall bằng cách cảnh báo nhiều hơn ~2,3 lần. Phát hiện sự kiện `all` đều 0,94 ở M0, M2, M4a | FPR thực của luật và M2 không bằng nhau nên so sánh recall không công bằng |
| **H2.2** XGBoost rất mạnh | **CHƯA ỦNG HỘ ở 5coin** | 4 ô 5coin 0,5%: ΔPR-AUC(M2 − M0_dir) **âm cả 4** (−0,052…−0,091). F1 tại FPR 1% ở 5coin: **luật M0_dir 0,321** vs M2p 0,258 vs M2 0,210. Ở `all` M2 ≈ M2p ≥ M1, TCN, LSTM, M4b, GNN (MÔ TẢ) | Artifact LUSD/FRAX áp dụng cho mọi câu ở `all` |
| **H2.3** TCN, LSTM, TFT bắt quan hệ trễ | **CHƯA ỦNG HỘ (TFT: KHÔNG KIỂM ĐƯỢC)** | S5 `all`: M3a (TCN) −0,308 vs M2 ở down 6h, M3b (LSTM) −0,215 (**NEGATIVE**); TCN còn thua luật. LSTM so M0 up 24h +0,367 (so luật yếu, không so M2) | **8 epoch cố định, không early stopping (D13)** — có thể là cấu hình, không phải kiến trúc. TFT không đăng ký |
| **H2.4** Late fusion ổn định hơn early | **KHÔNG ĐỦ LỰC** (chưa kiểm ở 5coin) | S4 `all`: M4a − M2 = −0,017 (24h) và −0,012 (6h) NO_EVIDENCE. **M4b − M2 = −0,135 và −0,140, CI chạm 0**, |Δ| < MDE → NO_EVIDENCE, **chưa kết luận hướng** | Chỉ chạy ở `all`. Chênh phát hiện sự kiện M4b vs M4a là 1 sự kiện (14 vs 15 / 16) |
| **H2.5** Random split rất cao, giảm mạnh ở coin/sự kiện chưa thấy | **ỦNG HỘ** (theo quy tắc riêng của split ablation) | M2 PR-AUC ở down 24h: ngẫu nhiên 0,992 [0,977; 0,999] vs LOEO 0,423 [0,153; 0,765]; down 6h: 0,918 vs 0,386. **99,6%** hàng dương test ngẫu nhiên chia sẻ sự kiện với train (94,3% ở 6h), so với 0 ở LOEO. LOSO: về bằng nền. **Đây là kết quả mạnh nhất của đề tài** (không kiểm được dữ liệu của hai bài tham khảo nên không kết luận về họ) | Phạm vi `all`; 5coin INSUFFICIENT_POWER (cùng hướng). Gate G2 nới sau khi thấy dữ liệu (công khai) |

---

## RQ3 — Đồ thị động có giúp dự báo contagion không?

### Trả lời 1 câu
> **Không có bằng chứng đồ thị giúp.** GNN tĩnh ≈ XGBoost từng coin (không láng giềng); GAT kém dưới cấu hình cố định; dynamic GNN bản tối thiểu (R5) không hơn bản cố định. **Chú ý:** đồ thị của đề tài là 7 node, 3 họ cạnh — **thiếu bridge, holder** so với đặc tả của đề; **R-GCN không làm** vì mã run1 dùng ma trận kề đồng nhất. Chi tiết ở `bang_doi_chieu_do_thi_voi_de_2026-11-14`.

### Bảng 4 giả thuyết của RQ3

| Giả thuyết | Kết luận | Bằng chứng chính | Giới hạn |
|---|---|---|---|
| **H3.1** Pool/collateral mạnh → depeg đồng thời/lan truyền cao hơn | **MÔ TẢ** | 5coin, 2 cặp đồng onset: USDC→DAI 2 h (**có** cạnh collateral) và UST→USDT 64 h (**không** có cạnh). Với 7 coin, cả hai lớp đều vượt nền và **9/11 cặp chứa LUSD/FRAX** | 2 sự kiện. Không tách được hiệu ứng cạnh vì LUSD/FRAX chi phối |
| **H3.2** USDC → DAI vì USDC chiếm tỷ trọng lớn trong collateral DAI | **MÔ TẢ** | Thứ tự thời gian phù hợp (DAI sau USDC 2 h). `C_maker_usdc_share` trước SVB 0,31–0,32 (phân vị 49–52%, **không bất thường**), chỉ tăng SAU onset (0,37 → 0,51). R5: trọng số cạnh USDC→DAI 72 h trước SVB gần như hằng | 1 sự kiện. Tỷ trọng là hằng số cơ cấu, không báo thời điểm |
| **H3.3** Mất cân bằng Curve 3pool → chênh giá nhiều DEX và lending | **Curve 3pool: MÔ TẢ, KHÔNG ĐẠT quy tắc đặt trước. Liên-DEX: KHÔNG KIỂM ĐƯỢC** | `B_curve_imbal_3pool` có kích hoạt (\|z\| ≥ 3) trước SVB (−2 h) và Terra (−32 h). **Nhưng quy tắc đặt trước** là "chỉ đáng chú ý khi nền < 10%", mà nền thật 16,8% → KHÔNG đạt. R5: w_pool tăng SAU onset, không dẫn trước | 2 sự kiện. Đặc trưng 3pool giống nhau ở DAI/USDC/USDT. Không có giá nhiều DEX theo giờ |
| **H3.4** Dynamic GNN giúp phát hiện contagion, nhất là sự kiện lạ | **GNN tĩnh: CHƯA ỦNG HỘ ở `all`, KHÔNG ĐỦ LỰC ở 5coin. GNN tĩnh có trọng số theo thời gian (R5): như trên. T-GNN/TGN đầy đủ: KHÔNG KIỂM ĐƯỢC** | R1 (6 seed): M5a − M5x = −0,085, −0,045, −0,005, −0,080 (**0/24 CONTRIBUTES**); M5b − M5x ổn định có hại 3/4 ô. R5 (48 lần huấn luyện): Δ trong khoảng ồn seed (0,04–0,13). Terra→USDT: M5a bắt 0/24 hàng dương USDT ở cả 6 seed; M5b 10–17; M5x 15–17; M2 16; M0_dir 14 | 8 cụm `all`, 4 cụm 5coin. UST cô lập trong đồ thị. T-GNN/TGN không làm (tuyên bố trước). GAT ở cấu hình cố định (D13) |

---

## Tổng kết 14 giả thuyết

| Nhãn | Số giả thuyết | ID |
|---|---|---|
| **ỦNG HỘ** | **1** | H2.5 (theo quy tắc riêng, ở `all`) |
| CHƯA ỦNG HỘ (đã kiểm ở 5coin) | 6 | H1.1 (phần A), H1.2, H1.5 (phần tin), H2.1, H2.2, H2.3 |
| KHÔNG ĐỦ LỰC | 4 | H1.3, H1.4, H2.4, H3.4 (5coin) |
| KHÔNG KIỂM ĐƯỢC | phần của 5 | L2+CEX–DEX (H1.1), mạng xã hội (H1.5), TFT (H2.3), T-GNN/TGN (H3.4), liên-DEX (H3.3) |
| MÔ TẢ | 3 | H3.1, H3.2, H3.3 (Curve) |

**Kết quả then chốt theo thứ tự quan trọng:**
1. **H2.5 (đóng góp mạnh nhất):** trên dữ liệu của đề tài, chia ngẫu nhiên làm điểm số cao giả tạo; 99,6% hàng dương test trong cách chia ngẫu nhiên có cùng sự kiện với train. Hai bài tham khảo cũng chia ngẫu nhiên, nên điểm số của họ cần đọc thận trọng; không nói họ "rò rỉ".
2. **H2.2 ở 5coin:** mô hình học không hơn luật `−độ lệch giá có dấu`. Đây là kết quả âm tính trung thực nhất.
3. **H3.4:** đồ thị không giúp, GNN nhạy seed. T-GNN/TGN không có số nào kết luận được.
4. **H1.1 phần A:** tín hiệu của nhóm giá chủ yếu là độ lệch giá của chính coin, không phải spread/CEX–DEX/mất cân bằng.
5. **Trần dữ liệu (toàn báo cáo):** 8 cụm sự kiện ở 5coin; cần ≈ 55 để phát hiện hiệu ứng 0,1 PR-AUC.

---

## So với 2 bài báo tham khảo (bảng so sánh ngắn)

| | Zhou & Yang (SSRN 6182238) | Lee, Chiu & Hsieh (SSRN 4700764) | Đề tài này |
|---|---|---|---|
| Cách chia | Random theo file, 11/22 × 5 lần | Random phân tầng | **LOEO theo cụm sự kiện** + kiểm cả 3 cách |
| F1 / precision (họ tự báo cáo) | precision 0,129–0,259; F1 0,215–0,369 | F1 0,25–0,857 (SMOTE chỉ USDC/DAI; test USDC/DAI chỉ 4 ca dương) | **Không so trực tiếp** (khác nhãn, dữ liệu, cách chia). Đề tài: F1 M2 0,210, luật M0_dir 0,321 (FPR 1% danh nghĩa, 5coin) chỉ để biết cỡ |
| Bootstrap theo cụm | Không | Không | **Có** |
| MDE, đăng ký trước | Không | Không | **Có** |

**Chốt lại:** đề tài chỉ đo được hiện tượng này trên dữ liệu của mình (H2.5). Có thể nói với thầy: "điểm số chia ngẫu nhiên trong bộ dữ liệu của chúng em cao giả tạo vì 99,6% hàng dương trùng sự kiện với train, nên chúng em đọc điểm của các bài dùng chia ngẫu nhiên một cách thận trọng". **Không nói** "hai bài này bị rò rỉ" hay "tốt hơn hai bài này".
