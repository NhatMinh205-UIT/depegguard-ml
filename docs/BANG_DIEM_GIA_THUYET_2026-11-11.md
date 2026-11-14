# BẢNG ĐIỂM GIẢ THUYẾT — Bài tập 10 (nháp 3, 2026-11-13)

Nhãn: tổng hợp từ run1 (kết quả chính, đóng băng) và các phân tích post-hoc có nhãn. Không có phép chạy mới trong tài liệu này. Người làm: Claude, **tự rà soát; chưa qua phiên rà soát T10 (một phiên Claude mới, ngữ cảnh sạch — không phải rà soát độc lập theo nghĩa học thuật)**.
Lịch sử: nháp 2 (11/11) thêm P4, R1 (6 seed, ô down và up), R4, R3. **Nháp 3 (13/11): thêm R5 (GNN tĩnh có trọng số cạnh theo thời gian) vào H3.4; sửa H2.2 (bỏ +0,217 dùng làm bằng chứng), H1.3, H1.4, cách nêu số cụm; thêm cột "báo cáo nguồn"; thêm Phụ lục C (điểm vận hành và hiệu chuẩn) và Phụ lục D (đối chiếu hai bài báo); ghi giới hạn mới về FPR danh nghĩa (H2.1, H2.5).**

## Thang
- **ỦNG HỘ**: CONTRIBUTES ở ô đủ lực (≥30 hàng dương, ≥5 cụm) trên phạm vi chính 5coin và vượt ồn.
- **CHƯA ỦNG HỘ**: đã kiểm ở phạm vi chính, không thấy bằng chứng (có thể có dấu hiệu ở `all`, phạm vi bị artifact LUSD/FRAX).
- **KHÔNG ĐỦ LỰC**: không ô nào đủ lực; không kết luận có hay không.
- **KHÔNG KIỂM ĐƯỢC**: thiếu dữ liệu hoặc mô hình không làm.
- **MÔ TẢ**: chỉ có bảng mô tả, không kiểm định.
Phạm vi chính = 5coin (DAI, USDC, USDT, USDe, UST); `all` chỉ tham khảo. Ô 1h không diễn giải ở mọi hàng.
**Số cụm dương ở 5coin phụ thuộc nhãn và độ dài sự kiện, nên khác nhau giữa các báo cáo:** 4 cụm ở nhãn 1% (S8, R1/R5, split ablation), 7–8 cụm ở nhãn 0,5% (LOGO 5coin), 6 cụm ở nhãn 0,5% với n = 2 giờ (R2). Không so các số cụm này với nhau như thể cùng một đại lượng.
**"FPR 1%" trong mọi hàng dưới đây là điểm vận hành DANH NGHĨA** (ngưỡng θ chọn trên validation). FPR thực tế đo được trên test là khoảng 2–6% (Phụ lục C). PR-AUC không bị ảnh hưởng; recall, precision, F1 tại "FPR 1%" bị.

## Bảng (14 hàng)
| ID | Giả thuyết (đề thầy, rút gọn) | Kết luận | Bằng chứng chính | Lực | Giới hạn / không được nói | Báo cáo nguồn |
|---|---|---|---|---|---|---|
| H1.1 | Vi cấu trúc (spread, độ sâu, CEX–DEX, mất cân bằng) cho tín hiệu ngắn hạn tốt nhất | **CHƯA ỦNG HỘ** | LOGO 5coin (P2): bỏ A cho ΔPR-AUC dương ở cả 4 ô đủ lực (+0,015…+0,126) nhưng dưới MDE 0,14–0,15. `all`: A CONTRIBUTES ở 4 ô. S8: `A_dev_signed` là đặc trưng quan trọng nhất. M2 ≈ M0_dir (luật chỉ dùng độ lệch giá có dấu) | 4 ô nhãn 0,5%, 7–8 cụm | Tín hiệu A chủ yếu là độ lệch giá của chính coin. Sổ lệnh L2 không có; 2 cột CEX–DEX "now" bị loại. Không nói "A đóng góp". R3 (SHAP/hoán vị down 6h, 2 fold Terra và SVB): bỏ A giảm PR-AUC nhiều nhất (0,237 ± 0,029), qua `A_dev_signed`, `A_dev_roll_signed_zscore_6h`, `A_dev_abs`; spread, CEX–DEX, imbalance ≈ 0 | `bao_cao_logo_5coin`, `bao_cao_explain_s8_va_phat_hien_lusd_frax`, `bao_cao_explain_down6h`, `bao_cao_m2_vs_m0dir` |
| H1.2 | Mint/burn, dòng vào sàn, whale, mất cân bằng Curve báo trước giá | **CHƯA ỦNG HỘ** | LOGO 5coin: B không CONTRIBUTES ở ô đủ lực (down 24h −0,042, down 6h +0,075). `all`: B CONTRIBUTES ở 1% down 6h/24h. Pool UST-3CRV ở Terra: tín hiệu 21h, không sớm hơn M0_dir (45h) / M2 (47h) | như trên | B_flow bị chi phối bởi 1–2 đợt căng thẳng. Whale, mint/burn chi tiết không có nguồn. R3 (down 6h): bỏ B giảm 0,097 ± 0,039 ở 6h nhưng chỉ 0,012 ở 24h; trong B chỉ `B_supply_net_change_1d` ổn, các đặc trưng luồng ≈ 0 hoặc âm. Pool UST-3CRV chỉ là QA/mô tả (chưa vào XY) | `bao_cao_logo_5coin`, `bao_cao_explain_down6h`, `bao_cao_tin_hieu_pool_ust`, `bao_cao_qa_pool_curve_ust` |
| H1.3 | USDC/USDT: dự trữ, quy đổi, tin phát hành quan trọng hơn | **CHƯA ỦNG HỘ** | Phụ lục A: ở `fiat_backed` D (dự trữ) 0,001–0,035 và E_news đơn nguồn 0,001–0,012, A/B 0,13–0,19 ở down. LOGO D, E_news: không CONTRIBUTES ở 5coin | mỗi ô 6–72 hàng dương, 1–3 cụm | Không có CI theo loại. D là dữ liệu quý/tháng, forward-fill. Không nói "dự trữ vô ích" | Phụ lục A (`4_per_type_combined.csv`), `bao_cao_logo_5coin` |
| H1.4 | DAI/LUSD/FRAX: collateral, CR, lending, thanh lý quan trọng hơn | **CHƯA ỦNG HỘ** | Phụ lục A: C đơn nguồn ở `crypto_collateralized` 0,31–0,41 (down), 0,80 (up 24h) so với ≈ 0 ở `fiat_backed` — cùng hướng giả thuyết. Nhưng ở hai ô down A và B cao hơn C (C 0,31–0,41 vs A/B 0,45–0,68); ở up 24h C (0,801) gần bằng và nhỉnh hơn A (0,796), B (0,720). LOGO C không đóng góp riêng ở 5coin; S8: `C_aave_supply_chg_24h` mạnh vì "thiếu dữ liệu = nhận diện LUSD" | dưới ngưỡng đủ lực theo loại | Cặp DAI+LUSD bị LUSD chi phối (tỷ lệ dương 60%). `C_maker` là đại diện thời kỳ. Không nói "C đóng góp". R3: C hoán vị gộp ≈ 0 ở 6h; `C_aave_supply_chg_24h` thiếu dữ liệu = nhận diện coin (tỷ lệ dương 0,449% khi NaN vs 0,019%) | Phụ lục A, `bao_cao_logo_5coin`, `bao_cao_explain_s8_va_phat_hien_lusd_frax`, `bao_cao_explain_down6h` |
| H1.5 | Mạng xã hội hữu ích khi gắn sự kiện, nhiễu/trễ | **KHÔNG KIỂM ĐƯỢC** (mạng xã hội); tin GDELT: **CHƯA ỦNG HỘ** | Không thu thập mạng xã hội. E_news: LOGO 5coin không CONTRIBUTES; ở 0,5% up 24h bỏ E_news còn tăng nhẹ (−0,031 [−0,059; −0,004]) | 4 ô | Tin chỉ có từ 2021, chỉ quanh cửa sổ sự kiện; độ nhạy độ trễ tin chưa làm | `bao_cao_logo_5coin`, `E_news_v1_SPEC`, `e_news_v1_2_handoff` |
| H2.1 | Đa nguồn tăng recall sự kiện nghiêm trọng | **CHƯA ỦNG HỘ** | Phụ lục B: phát hiện sự kiện @FPR1% M0 0,94; M2/M4a 0,94 (down), khác 1 sự kiện ở up 6h (1,00 vs 0,94). 5coin down 24h: recall hàng M0_dir 0,444, M2 0,479, M2p 0,493 (không CI). Event study: M2 không cảnh báo sớm hơn luật ổn định (3 ca) | `all`, ~16 sự kiện ở ô down | Chênh lệch recall hàng ở `all` (+0,10…+0,12) dính artifact. **Recall tại "FPR 1%" không cùng FPR thực tế giữa luật và M2 (M0_dir ≈ 2,1%, M2 ≈ 5,1% ở down 24h, `all`; Phụ lục C): phần chênh recall có thể chỉ là M2 cảnh báo nhiều hơn.** Chưa tính FPR thực tế ở 5coin | `bao_cao_event_study_prf1`, `bao_cao_m2_vs_m0dir`, `bao_cao_ket_qua_train_v2_s0_s7`, Phụ lục B và C |
| H2.2 | XGBoost là baseline rất mạnh | **ỦNG HỘ MỘT PHẦN** | Trong mô hình học: M2 ≈ M2p ≥ M1, TCN, LSTM, M4b, GNN (S1–S6, `all`). Nhưng M2/M2p không hơn M0_dir ở ô đủ lực 5coin (BỀN ở 0,5%) — báo cáo P3. (Số M2 − M1 +0,217 ở down 6h 5coin nằm ở ô INSUFFICIENT_POWER, 4 cụm; không dùng làm bằng chứng) | `all` đủ lực; 5coin: 0,5% đủ lực | Nói: "mạnh nhất trong các mô hình học", không nói "mạnh hơn luật có hướng". Brier skill của M2 ở 5coin ≈ 0 (Phụ lục C) | `bao_cao_m2_vs_m0dir`, `bao_cao_do_nhay_nguong`, `bao_cao_do_dai_su_kien`, `bao_cao_ket_qua_train_v2_s0_s7` |
| H2.3 | TCN/LSTM/TFT bắt quan hệ trễ | **CHƯA ỦNG HỘ** (TFT: **KHÔNG KIỂM ĐƯỢC**) | S5: M3a, M3b không hơn M2; down 6h NEGATIVE (−0,31/−0,22); TCN còn không hơn luật | `all`, 4 ô | Cấu hình cố định 8 epoch, không early stopping (D13): "dưới cấu hình đã đăng ký" | `bao_cao_m3_m5`, `bao_cao_ket_qua_train_v2_s0_s7` |
| H2.4 | Late fusion ổn định hơn early | **CHƯA ỦNG HỘ** (ngược ở down) | S4: M4a ≈ M2 (NO_EVIDENCE); M4b thấp hơn M2 −0,14 ở down, tương đương ở up. Phát hiện sự kiện M4b 0,88 vs M4a 0,94 | `all` | CI chạm 0; chưa kiểm ở 5coin | `bao_cao_ket_qua_train_v2_s0_s7`, `bao_cao_fusion_logo_ladder_config` |
| H2.5 | Random split rất cao, giảm mạnh với coin/sự kiện chưa thấy | **ỦNG HỘ** | Split ablation: M2 PR-AUC 0,92–0,99 (ngẫu nhiên theo dòng) vs ≈ 0,4 (LOEO) ở `all`; 5coin cùng hướng (0,99/0,86 vs 0,07/0,22); 99,6% hàng dương test có cùng sự kiện trong train. LOSO: PR-AUC về tần suất nền (down 24h 0,008). Walk-forward thấp hơn LOEO 0,12–0,29 | 2 ô chính | Gate G2 nới 1e-3 sau khi thấy dữ liệu (công khai). LOSO chỉ mức WEAK theo D5. Không nói "Lee et al. rò rỉ". F1 tại "FPR 1%" gần như không đổi giữa các cách chia (M2 0,477 vs 0,381) dù PR-AUC nhảy 0,42 → 0,99: giải thích một phần ở Phụ lục C (ngưỡng θ không giữ FPR đích); vì vậy kết luận H2.5 dựa trên PR-AUC và tỷ lệ cùng sự kiện, không dựa trên F1 | `ket_qua_split_ablation`, Phụ lục C |
| H3.1 | Quan hệ pool/collateral mạnh → depeg đồng thời/lan truyền cao hơn | **MÔ TẢ, CHƯA ỦNG HỘ** | P4a: 5coin có 2 cặp đồng onset, USDC→DAI 2h (có cạnh) và UST→USDT 64h (không cạnh trong đồ thị run1). 7 coin: cả hai lớp vượt nền, 9/11 cặp có LUSD/FRAX | 2 sự kiện | Không tách được hiệu ứng của cạnh | `bao_cao_co_che_lan_truyen`, `bao_cao_bang_lan_truyen` |
| H3.2 | USDC → DAI vì USDC chiếm tỷ trọng lớn trong collateral DAI | **MÔ TẢ** | Thứ tự thời gian phù hợp (DAI sau USDC 2h). P4b: `C_maker_usdc_share` 0,31–0,32 trước SVB, phân vị 49–52% (không bất thường), tăng sau onset (0,37 rồi 0,51). R5 mô tả: w_col (trọng số cạnh USDC→DAI theo chỉ số này) gần hằng 1,30–1,36 trước SVB | 1 sự kiện | Tỷ trọng là hằng số cơ cấu, không báo thời điểm. M0_dir/M2 chỉ dùng giá của chính coin. Không nói nhân quả | `bao_cao_co_che_lan_truyen`, `bao_cao_dyn_gnn_r5` §7 |
| H3.3 | Mất cân bằng Curve gây chênh giá nhiều DEX và lending | Curve 3pool: **MÔ TẢ**; liên-DEX/lending: **KHÔNG ĐỦ DỮ LIỆU** | P4c: `B_curve_imbal_3pool` kích hoạt (\|z\|≥3) trước onset ở cả hai sự kiện (SVB −2h, Terra −32h) nhưng 16,8% cửa sổ yên tĩnh cũng kích hoạt; `B_flow_*` không bất thường. R5 mô tả: w_pool từ chỉ số này tăng sau onset (SVB p50 0,26 → 1,95; Terra 1,11 → 3,61); ở nền yên 5% số giờ có w_pool ≥ 3,79 | 2 sự kiện | Đặc trưng 3pool giống nhau ở DAI/USDC/USDT. Không có giá nhiều DEX/lending theo giờ | `bao_cao_co_che_lan_truyen`, `bao_cao_dyn_gnn_r5` §7 |
| H3.4 | Dynamic GNN cải thiện phát hiện lan truyền, nhất là sự kiện lạ | **GNN tĩnh và bản tối thiểu có trọng số cạnh theo thời gian: CHƯA ỦNG HỘ. T-GNN/TGN đầy đủ: KHÔNG KIỂM ĐƯỢC** | R1 (6 seed, tái lập 0,0), `all`, 4 ô đủ lực: M5a − M5x −0,085 (down 24h), −0,045 (down 6h), −0,005 (up 24h), −0,080 (up 6h), 0/24 CONTRIBUTES, trong khoảng ồn; M5b − M5x −0,215, −0,146, −0,487, −0,255 (CÓ_HẠI 3/4 ô). Ồn PR-AUC giữa seed của M5a: 0,106 (24h), 0,129 (6h); run1 là seed tốt nhất ở 24h. 5coin và 4conn: 24/24 KHÔNG_ĐỦ_LỰC. S6 + cạnh UST: không ô đủ lực nào CONTRIBUTES. Terra→USDT 24h: M5a 0/24 ở cả 6 seed; M5x và M0_dir bắt 14–17/24. Attention M5b (R4): gần đều ≈ 1/3 giữa DAI/USDC/USDT, hiệu sự kiện − nền −0,014…−0,024 (< 0,05, cùng dấu âm ở Terra và SVB); UST cô lập nên không đo được attention từ UST. **R5 (13/11, 48 lần huấn luyện): trọng số cạnh `shared_pool` 3pool (theo `B_curve_imbal_3pool`) và USDC→DAI (theo `C_maker_usdc_share`) đổi theo giờ; bản động − bản cố định cùng seed: −0,022…+0,020 PR-AUC ở 8 ô `all` đủ lực (down/up × 24h/6h × SAGE/GAT) vs khoảng ồn 0,041…0,129; 0 CONTRIBUTES, 0 NEGATIVE; 5coin/4conn 16/16 KHÔNG_ĐỦ_LỰC; không hơn M5x** | `all` 8 ô (R1: 4 ô; R5: 8 ô; 8 cụm ở down, 25/15 ở up); 5coin 4 cụm (down), ô up không đo được ở 5coin | Ồn huấn luyện ≈ 0,04–0,13 PR-AUC của M5a: mọi so sánh GNN một seed phải kèm khoảng ồn. Ô up chỉ có `all`, bị LUSD chi phối (183/254 hàng dương up 24h); cần ≈ 55 cụm vs 8. R5: hàm trọng số là một lựa chọn tùy ý, đã xem hành vi dữ liệu quanh SVB/Terra trước khi viết; UST cô lập nên không mang được tín hiệu UST→USDT; không dùng rolling correlation giá và UST-3CRV theo giờ. Nhãn "KHÔNG_ÍCH" nghĩa là không phân biệt được với nhiễu seed, KHÔNG phải "vô ích". Không nói "đã kiểm T-GNN/TGN". Viết "nhạy seed, không hơn baseline", không viết "quá khớp" | `bao_cao_s6_da_seed`, `bao_cao_s6_canh_ust`, `bao_cao_attention_m5b`, `bao_cao_dyn_gnn_r5`, `plan_dyn_gnn_r5` |

## Tổng kết
- **ỦNG HỘ:** 1 (H2.5). **ỦNG HỘ MỘT PHẦN:** 1 (H2.2).
- **CHƯA ỦNG HỘ:** 7 (H1.1–H1.4, H2.1, H2.3, H2.4) cộng phần tin tức của H1.5 và phần GNN tĩnh + bản trọng số cạnh theo thời gian của H3.4.
- **KHÔNG KIỂM ĐƯỢC:** mạng xã hội (H1.5), TFT (H2.3), T-GNN/TGN đầy đủ (H3.4), liên-DEX/lending (H3.3).
- **MÔ TẢ (P4 xong):** H3.1 (chưa ủng hộ), H3.2, H3.3 (phần Curve 3pool).
- **Độ nhạy (không thuộc 14 giả thuyết, dùng cho H2.2):** ngưỡng 0,5% bền (10/11); độ dài n = 2 giờ ở 0,5% bền, 4/4 ô 5coin đủ lực, 0 CONTRIBUTES, 6 cụm/ô, MDE 0,163 (R2); n = 4 giờ không làm (XY không có nhãn); 3% không kiểm được.
- Thay đổi so với kế hoạch chốt (11/11 sáng): H1.1, H1.2 hạ từ "ủng hộ một phần ở `all`" xuống "chưa ủng hộ" vì LOGO 5coin (P2) không cho bằng chứng ở phạm vi chính; `all` chỉ còn là dấu hiệu.

## Phụ lục A — Theo loại stablecoin (mô tả; `4_per_type_combined.csv`, ngưỡng 1%, S2 đơn nguồn cohort `common`, mô hình M2, PR-AUC)
Nhóm: S1=A (giá), S2=B (on-chain), S3=C (DeFi), S4=D (dự trữ), S5=E_macro, S6=E_news. Hàng dương = số hàng, không phải số sự kiện.
| Ô | Loại (coin) | Hàng dương | A | B | C | D | E_macro | E_news | FULL |
|---|---|---|---|---|---|---|---|---|---|
| down 6h | crypto_collateralized (DAI, LUSD) | 29 | 0,448 | 0,582 | 0,308 | 0,108 | 0,026 | 0,007 | 0,628 |
| down 6h | fiat_backed (USDC, USDT) | 18 | 0,131 | 0,132 | 0,003 | 0,035 | 0,006 | 0,003 | 0,301 |
| down 6h | hybrid (FRAX) | 11 | 0,255 | 0,588 | 0,166 | 0,235 | 0,280 | 0,130 | 0,357 |
| down 6h | synthetic (USDe) | 6 | 0,007 | 0,006 | 0,007 | 0,007 | 0,010 | 0,007 | 0,009 |
| down 24h | crypto_collateralized | 98 | 0,665 | 0,675 | 0,406 | 0,172 | 0,030 | 0,045 | 0,659 |
| down 24h | fiat_backed | 72 | 0,186 | 0,137 | 0,010 | 0,019 | 0,009 | 0,012 | 0,171 |
| down 24h | hybrid (FRAX) | 26 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| down 24h | synthetic (USDe) | 24 | 0,021 | 0,025 | 0,032 | 0,024 | 0,023 | 0,020 | 0,025 |
| up 24h | crypto_collateralized | 207 | 0,796 | 0,720 | 0,801 | 0,376 | 0,028 | 0,564 | 0,826 |
| up 24h | fiat_backed | 24 | 0,002 | 0,001 | 0,001 | 0,001 | 0,004 | 0,001 | 0,002 |
| up 24h | synthetic (USDe) | 23 | 0,389 | 0,013 | 0,309 | 0,475 | 0,009 | 0,009 | 0,088 |
Đọc: FRAX = 1,000 ở mọi nhóm (kể cả E_macro) và `crypto_collateralized` có LUSD với tỷ lệ dương 60%: đó là artifact nhận diện coin, không phải tín hiệu nguồn. USDe up 24h (D 0,475 vs FULL 0,088) chỉ là 1 sự kiện (23 hàng): không diễn giải. Mỗi loại 1–2 coin, 1–3 cụm: **không khái quát theo loại được**; `failed_algorithmic` (UST) và nhiều combo thiếu độ phủ.

## Phụ lục B — Phát hiện sự kiện và recall tại "FPR 1%" danh nghĩa (run1, `all`, S0–S6 `sets.csv`)
Phát hiện sự kiện (tỉ lệ sự kiện có ≥ 1 cảnh báo sớm; ô down: 0,9375 = 15/16 sự kiện; số sự kiện ở ô up khác, không quy đổi):
| Mô hình | down 6h | down 24h | up 6h | up 24h |
|---|---|---|---|---|
| M0 / M0_dir | 0,94 | 0,94 | 0,94 | 0,96 |
| M1 | 0,75 | 0,69 | 0,82 | 0,93 |
| M2 / M2p | 0,94 / 0,94 | 0,94 / 0,94 | 1,00 / 1,00 | 0,93 / 0,96 |
| M3a / M3b (TCN/LSTM) | 0,56 / 0,81 | 0,69 / 0,88 | 0,82 / 0,88 | 0,93 / 0,96 |
| M4a / M4b (fusion) | 0,94 / 0,88 | 0,94 / 0,88 | 1,00 / 1,00 | 0,93 / 0,89 |
| M5x / M5a / M5b | 0,94 / 0,75 / 0,69 | 0,94 / 0,81 / 0,88 | 1,00 / 0,82 / 0,82 | 0,89 / 0,89 / 0,93 |
Recall hàng tại "FPR 1%" (down 24h / down 6h): M0_dir 0,57 / 0,74; M2 0,69 / 0,84; M4a 0,69 / 0,83; M5x 0,68 / 0,79. Không có CI; phạm vi `all`. **Các recall này ứng với FPR thực tế khác nhau (Phụ lục C), nên không đọc là "cùng FPR 1%".**

## Phụ lục C — Điểm vận hành và hiệu chuẩn (RQ2-E4); số tính 13/11 từ run1 và `research/split_ablation/out/results_all.csv`
**C1. FPR thực tế tại ngưỡng θ danh nghĩa "FPR 1%"** (`all`, tập chấm chung matchedU; FPR thực tế = FP / số hàng âm, với FP suy từ precision và recall gộp: FP = TP·(1 − P)/P; đây là số suy ra, không phải cột có sẵn):
| Ô | Mô hình | LOEO | khối 14 ngày | ngẫu nhiên theo dòng |
|---|---|---|---|---|
| down 24h | M0_dir | 2,1% | 4,6% | 2,1% |
| down 24h | M2 | 5,1% | 5,0% | 5,8% |
| down 6h | M0_dir | 2,9% | 5,4% | 2,9% |
| down 6h | M2 | 5,5% | 6,3% | 5,5% |
Ở θ danh nghĩa 5%: M2 down 24h LOEO ≈ 14%, M0_dir ≈ 4,9%. Nghĩa là ngưỡng chọn trên validation không giữ được FPR đích khi sang test (cả hai mô hình, mọi cách chia). Nguyên nhân CHƯA điều tra (giả thuyết chưa kiểm: phân phối điểm validation khác test; điểm giữa các fold không cùng thang — ghi chú SCALE_NOTE trong `aggregate.py`). Hệ quả: (i) so recall giữa luật và M2 ở "FPR 1%" không công bằng, luật có FPR thực tế thấp hơn; (ii) precision/F1 ở điểm này không phải ở FPR 1%; (iii) F1 gần như không đổi giữa các cách chia (M2 ngẫu nhiên 0,477, recall 1,0, precision 0,31) khớp với FPR thực tế ≈ 5,8%: ngưỡng quá thấp so với điểm số gần như tách hoàn toàn ở chia ngẫu nhiên. Chưa tính FPR thực tế ở 5coin.
**C2. Brier và ECE (10 bin đều)**; BSS = 1 − Brier/Brier_nền, Brier_nền = p(1 − p) với p = tỷ lệ dương:
| Ô | Mô hình | `all`: Brier / nền / BSS / ECE | 5coin: Brier / nền / BSS / ECE |
|---|---|---|---|
| down 24h | M1 | 0,0234 / 0,0252 / +0,07 / 0,0226 | 0,0166 / 0,0152 / −0,09 / 0,0163 |
| down 24h | M2 | 0,0195 / 0,0252 / +0,22 / 0,0200 | 0,0154 / 0,0152 / −0,01 / 0,0149 |
| down 24h | M2p | 0,0195 / 0,0252 / +0,23 / 0,0194 | 0,0149 / 0,0152 / +0,02 / 0,0144 |
| down 6h | M1 | 0,0078 / 0,0073 / −0,07 / 0,0077 | 0,0048 / 0,0038 / −0,25 / 0,0048 |
| down 6h | M2 | 0,0063 / 0,0073 / +0,14 / 0,0060 | 0,0038 / 0,0038 / +0,01 / 0,0037 |
| down 6h | M2p | 0,0063 / 0,0073 / +0,14 / 0,0061 | 0,0037 / 0,0038 / +0,03 / 0,0036 |
Ô up, M2: `all` BSS +0,50 (up 24h) và +0,20 (up 6h); 5coin BSS −0,05…0,00 (M1, M2, M2p, hai ô up). Đọc: ở phạm vi chính 5coin, xác suất của M1/M2/M2p không tốt hơn dự báo bằng tần suất nền (BSS −0,25…+0,03); xác suất trung bình dự báo ở 5coin down 24h M2 là 0,0005 so với tần suất 0,0155 (thấp hơn khoảng 30 lần). Ở `all` M2 có BSS +0,14…+0,50, nhưng `all` bị artifact LUSD/FRAX. Brier/ECE ở bảng đo trên điểm số gộp qua fold; reliability theo 10 bin có trong `reliability.csv` (1h/6h/24h, mỗi hướng) trên PC, chưa dựng lại biểu đồ trong lượt này.
**C3. Cảnh báo giả mỗi tháng (RQ2-E4):** KHÔNG tính được dưới LOEO. Chỉ số `fa_rows_per_month_coin_fpr1` rỗng (0 giá trị) trong `per_coin.csv` của ô down 24h (các ô khác chưa mở) vì test LOEO chỉ gồm vùng sự kiện, phần "ngoài vùng sự kiện ±7 ngày" trống (đã ghi trong mã `aggregate.py`). Chỉ số thay thế: số cảnh báo giả trong 7 ngày trước onset (event study, 3 sự kiện: Terra M2 53/144, luật 21/144 ở FPR 1%). Đây là một thiếu sót so với bảng RQ2-E4 đã đăng ký (cột "False alerts/month"); phải nêu trong báo cáo cuối.

## Phụ lục D — Đối chiếu hai bài báo (đã đọc toàn văn PDF 13/11; chỉ làm bối cảnh, không làm bằng chứng cho kết quả của ta)
**Zhou & Yang, SSRN 6182238, 30/01/2026.** Dữ liệu hằng ngày, 33 tệp CSV, ≈ 2000 ngày, > 50 sự kiện depeg; Type 1 = lệch 1–<20%, Type 2 ≥ 20%; chia ngẫu nhiên cấp tệp 11 train / 22 test lặp 5 lần; tham số chọn để tối đa F1 ngoài mẫu trung bình qua chính 5 lần chia đó (§2.6–2.9). F1 theo bảng 2–13 (tín hiệu: khối lượng giao dịch và Google Trends):
| Chuyển trạng thái | Z-score | IQR | MAD | Markov | Dải |
|---|---|---|---|---|---|
| stable → Type 1 | 0,236 | 0,215 | 0,235 | 0,220 | 0,215–0,236 |
| Type 1 → Type 2 | 0,118 | 0,103 | 0,065 | 0,055 | 0,055–0,118 |
| Type 1 → stable | 0,306 | 0,369 | 0,306 | 0,278 | 0,278–0,369 |
Các dải trong `bao_cao_event_study_prf1` khớp bảng trên. Nhãn (chuyển trạng thái hằng ngày) và đơn vị khác nhãn "sẽ hạ ≥ 1% trong h giờ" của ta; "Type 1 → stable" là hồi phục, không phải cảnh báo sớm. Chỉ nói "cùng bậc độ lớn".
**Lee, Chiu & Hsieh, SSRN 4700764.** Bản SSRN ghi "preprint chưa bình duyệt"; danh mục tài liệu của Zhou & Yang trích dẫn bài này là *Pacific-Basin Finance Journal*, 90, 102640 (2025) — chưa tự kiểm tại trang tạp chí. USDT, USDC, BUSD, DAI; 2022–2023, 730 bản ghi mỗi coin; ngưỡng depeg động theo khối lượng; nhãn dương: USDT 23,01%, BUSD 26,44%, USDC 2,19%, DAI 1,92% (Bảng 4); chia ngẫu nhiên phân tầng theo nhãn Y, không chia theo thời gian; SMOTE (tỉ lệ 0,6) chỉ áp cho USDC và DAI; dự báo trước một ngày. F1 trên test (Bảng 5, 12 ô mô hình × coin): **0,25–0,857**; riêng Random Forest và XGBoost 0,571–0,857; Logistic Regression 0,25–0,758. USDC và DAI chỉ có 16 và 14 sự kiện depeg trong 730 bản ghi nên F1 của hai coin này dựa trên rất ít ca. Tin tức/sentiment: "không cho hiệu ứng cảnh báo sớm có ý nghĩa" (tóm tắt của bài).
**Đính chính lỗi cũ (đã sửa ở `bao_cao_event_study_prf1`):** ghi "Lee et al. F1 0,5–0,86, nhãn 23–26% dương, SMOTE" là chưa chính xác: dải đúng 0,25–0,857; nhãn 23–26% chỉ đúng với USDT và BUSD (USDC, DAI ≈ 2%); SMOTE chỉ ở USDC và DAI.
**Được nói:** "F1 của ta ở ô chính cùng bậc độ lớn với Zhou & Yang; không so trực tiếp được với Lee et al. vì nhãn, dữ liệu, cách chia khác; chia ngẫu nhiên của chúng em cho thấy PR-AUC nhảy 0,42 → 0,99 trên cùng dữ liệu." **Không được nói:** "tốt hơn hai bài báo", "Lee et al. rò rỉ", dùng số của họ làm bằng chứng cho kết quả thấp của ta.
