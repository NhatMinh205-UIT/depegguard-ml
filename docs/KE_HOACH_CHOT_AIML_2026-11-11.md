# KẾ HOẠCH CHỐT PHẦN AI/ML — bám yêu cầu của thầy (Bài tập 10)
Ngày lập: 2026-11-11 · Hạn nộp ≈ 01/12/2026 · Người soạn: Claude (tự rà soát, chưa độc lập) · Người dùng: Minh
Thay thế/bổ sung `ke_hoach_thuc_hien_cuoi_2026-11-11`: tài liệu này gắn từng việc vào từng giả thuyết trong đề thầy.

## 0. Trả lời ngắn: "làm gì để đề tài tốt hơn?"
1. **Chạy thêm mô hình không làm kết quả tốt hơn.** Run1 + các phân tích post-hoc đã chạm giới hạn dữ liệu: 8 cụm khủng hoảng (down), 2 sự kiện lan truyền (Terra, SVB). Cần ≈55 cụm để phát hiện ΔAUC≈0,054.
2. **Cái làm báo cáo mạnh hơn là phủ kín đề của thầy bằng bằng chứng chặt:** 14 giả thuyết, mỗi giả thuyết một kết luận đúng thang (ủng hộ / đã kiểm không ủng hộ / không đủ lực / không kiểm được), có tệp bằng chứng và giới hạn. Hiện có 5 chỗ chưa phủ mà **không cần train** (mục 3, việc P1–P4) và 1 thí nghiệm train rẻ đáng làm (R1).
3. **Đóng các hướng không còn đáng làm:** XY v4.11, thêm dữ liệu pool, TFT/TGN, chỉnh GAT, ngưỡng/mô hình mới.
4. Kết quả "đã kiểm, không có bằng chứng ủng hộ" là kết quả hợp lệ. Điểm mạnh thật của đề tài: (a) so với luật có hướng M0_dir chứ không chỉ luật |lệch|; (b) chia ngẫu nhiên làm PR-AUC nhảy 0,4→0,99 (H2.5 được ủng hộ); (c) phát hiện artifact LUSD/FRAX; (d) tính được sức mạnh thống kê (cần ≈55 cụm, có 8) như một kết quả.

## 1. Bản đồ giả thuyết của đề → bằng chứng → việc còn lại
Thang: **ỦNG HỘ** (CONTRIBUTES ở ô đủ lực, ≥30 hàng dương và ≥5 cụm, vượt ồn) · **KIỂM, KHÔNG ỦNG HỘ** (đủ lực, không thấy hiệu ứng hoặc ngược) · **KHÔNG ĐỦ LỰC** · **KHÔNG KIỂM ĐƯỢC** (thiếu dữ liệu/mô hình không làm) · **MÔ TẢ** (không có kiểm định).

### Q01 — nguồn nào cho tín hiệu sớm tốt nhất
| ID | Giả thuyết (đề) | Trạng thái hiện tại | Bằng chứng | Việc còn lại |
|---|---|---|---|---|
| H1.1 | Vi cấu trúc (spread, độ sâu, CEX–DEX, mất cân bằng) cho tín hiệu ngắn hạn tốt nhất | **ỦNG HỘ MỘT PHẦN ở `all`; KHÔNG PHÂN BIỆT được với luật ở 5coin** | LOGO bỏ A: down 6h +0,22 CONTRIBUTES (`all`); S8 permutation: `A_dev_signed` quan trọng nhất; nhưng M2 ≈ M0_dir (luật chỉ dùng độ lệch giá có dấu); 5coin: không nhóm nào đóng góp ở 4 ô đủ lực. Sổ lệnh L2 (độ sâu) không có; 2 cột CEX–DEX "now" bị loại | P1: viết thẳng "tín hiệu của A chủ yếu là độ lệch giá của chính coin". P-opt: bỏ nhóm con CEX–DEX/imbalance khỏi A (2 ô down) nếu còn giờ |
| H1.2 | Mint/burn, dòng vào sàn, whale, mất cân bằng Curve báo trước giá | **KIỂM, KHÔNG PHÂN BIỆT ĐƯỢC** | Bỏ B: down 6h +0,16 CONTRIBUTES (`all`); nhưng B_flow bị chi phối bởi 1–2 đợt căng thẳng; tín hiệu pool UST-3CRV ở Terra (21h) không sớm hơn M0_dir (45h) / M2 (47h) | P4(c): mô tả imbalance 3pool quanh SVB. Báo LOGO 5coin (P2) |
| H1.3 | USDC/USDT: dự trữ, quy đổi, tin tổ chức phát hành quan trọng hơn | **KIỂM, KHÔNG ỦNG HỘ (chưa tách theo loại)** | D đơn nguồn 0,06–0,13; E_news không có tín hiệu chiều down; LOGO D/E_news NO_EVIDENCE | P1: trích `per_type`/`per_coin` của S2 cho USDC/USDT (không train), ghi rõ chỉ 1–2 cụm mỗi loại |
| H1.4 | DAI/LUSD/FRAX: collateral, CR, lending, thanh lý quan trọng hơn | **KIỂM, KHÔNG ỦNG HỘ; có artifact** | C không đóng góp riêng từ 2021 (LOGO NO_EVID/INSUFF.); chỉ đóng góp ở phạm vi `full` (có thể là dấu thời kỳ); S8: `C_aave_supply_chg_24h` mạnh vì *thiếu dữ liệu = nhận diện coin* (NaN → dương 2,14% vs 0,08%) | P1: trích per_type; ghi artifact |
| H1.5 | Mạng xã hội hữu ích khi gắn sự kiện nhưng nhiễu/trễ | **MẠNG XÃ HỘI: KHÔNG KIỂM ĐƯỢC (không thu thập). TIN TỨC (GDELT) đã kiểm: không đóng góp riêng** | LOGO E_news: NO_EVIDENCE ở 3/4 ô, up 6h +0,061 dưới MDE; đơn nguồn up 24h 0,46 nhưng dư thừa khi có nhóm khác | Khai báo giới hạn. Độ nhạy độ trễ tin (+0/+3/+6h): ưu tiên thấp, cắt |

### Q02 — đa nguồn có hơn đơn nguồn
| ID | Giả thuyết | Trạng thái | Bằng chứng | Việc còn lại |
|---|---|---|---|---|
| H2.1 | Đa nguồn tăng recall sự kiện nghiêm trọng | **KIỂM, KHÔNG ỦNG HỘ** | Luật đã bắt 91–96% sự kiện ở FPR 1%; M2 0,94; fusion không đổi; event study: M2 không sớm hơn luật ổn định | P1 gom bảng detection rate |
| H2.2 | XGBoost là baseline rất mạnh khi dữ liệu nhỏ, nhiều thiếu | **ỦNG HỘ MỘT PHẦN** | M2/M2p ≥ M1, TCN, LSTM, GNN ở hầu hết ô; M2≈M2p. Nhưng không hơn M0_dir ở 5coin (S8, độ nhạy ngưỡng: BỀN) | P3: kiểm định M2 vs M0_dir trên `all` từ OOF S1 (run1 mới có điểm ước lượng) |
| H2.3 | TCN/LSTM/TFT bắt quan hệ trễ | **KIỂM, KHÔNG ỦNG HỘ (TFT không làm)** | TCN/LSTM không hơn M2; down 6h NEGATIVE; cấu hình cố định 8 epoch (D13) | Khai báo: "dưới cấu hình đã đăng ký"; TFT `SKIPPED_INSUFFICIENT_POWER` |
| H2.4 | Late fusion ổn định hơn early | **KIỂM, KHÔNG ỦNG HỘ (ngược ở chiều down)** | M4a≈M2 (NO_EVID); M4b thấp hơn M2 −0,14 ở down (CI chạm 0); up tương đương | — |
| H2.5 | Random split rất cao, giảm mạnh với coin/sự kiện chưa thấy | **ỦNG HỘ (kết quả mạnh nhất)** | Split ablation: M2 0,92–0,99 (random) vs ≈0,4 (LOEO); 99,6% hàng dương test có cùng sự kiện nằm trong train; LOSO: PR-AUC về tần suất nền; walk-forward thấp hơn LOEO 0,12–0,29 | Giữ gate G2 nới 1e-3 *công khai*; LOSO chỉ mức WEAK theo D5 |

### Q03 — quan hệ DeFi/đồ thị có giúp dự báo lan truyền
| ID | Giả thuyết | Trạng thái | Bằng chứng | Việc còn lại |
|---|---|---|---|---|
| H3.1 | Quan hệ pool/collateral mạnh → depeg đồng thời/lan truyền cao hơn | **MÔ TẢ, chưa kiểm** | Chỉ có bảng Terra/SVB (2 sự kiện). Chưa so cặp có cạnh với cặp không cạnh | **P4(a)**: đếm đồng-onset/trễ onset cặp có cạnh vs không cạnh từ nhãn; mô tả, ~42 onset down nên không kỳ vọng có ý nghĩa thống kê |
| H3.2 | USDC → DAI vì USDC chiếm tỷ trọng lớn trong collateral DAI | **MÔ TẢ: thứ tự thời gian phù hợp (DAI sau USDC 2 giờ); cơ chế chưa kiểm** | Bảng lan truyền; M0_dir/M2 chỉ dùng giá của chính coin nên không chứng minh truyền tín hiệu | **P4(b)**: cột `C_maker_usdc_share` đã có trong XY → vẽ trước SVB, ghi giá trị; không suy nhân quả |
| H3.3 | Mất cân bằng Curve gây chênh giá nhiều DEX và lending | **KHÔNG ĐỦ DỮ LIỆU để kiểm đủ; chỉ mô tả phần Curve** | Có `B_curve_imbal_3pool`, `B_flow_*`; không có giá nhiều DEX/lending theo giờ | **P4(c)**: mô tả quanh SVB và Terra; khai báo phần liên-DEX/lending không kiểm được |
| H3.4 | Dynamic GNN cải thiện phát hiện lan truyền, nhất là sự kiện lạ | **KHÔNG KIỂM ĐƯỢC (T-GNN không làm); GNN tĩnh: không có bằng chứng** | S6: GraphSAGE ≈ M5x; GAT kém dưới cấu hình cố định. S6 + cạnh UST (11/11): không ô đủ lực nào CONTRIBUTES; chênh lệch mới−cũ nhỏ hơn dao động giữa seed (0,08–0,13 PR-AUC); M5a bắt 0/24 USDT ở Terra dù có cạnh. Sức mạnh: 2 sự kiện lan truyền vs ≈55 cụm cần | R1 (đa seed) làm kết luận chắc hơn; khai báo giới hạn |

## 2. Quyết định cần chốt (Minh trả lời "ok" từng dòng)
- **D-A. Đóng phương án A:** không dựng XY v4.11, không thu thêm pool. Lý do: điều kiện mở lại (CONTRIBUTES đủ lực và vượt ồn) không thỏa. *Đề nghị: ĐÓNG.* Cổng chính thức 17/11.
- **D-B. R1 — S6 đa seed** (5 seed × M5a, M5b, M5x trên cạnh run1, 2 ô down trước). Chi phí ước ≈ 2,4 phút/mô hình/seed ở ô down → khoảng 1,2 giờ cho 3 mô hình × 5 seed × 2 ô; ô up lâu hơn nhiều giờ, chỉ chạy nếu còn thời gian. *Đề nghị: LÀM.* Đây là thí nghiệm duy nhất còn lại có thể đổi độ mạnh của một câu trả lời RQ3 (từ "1 lần chạy" thành "phân phối"). Claude viết PLAN trước khi Minh chạy.
- **D-C. Độ nhạy độ dài (SPEC §7A):** XY v4.10 có nhãn `R_n2_*` (duy trì 2 giờ) cho cả 3 ngưỡng, **không có nhãn 4 giờ**. Nghĩa là chỉ có thể làm n=2h bằng cách chạy lại script độ nhạy ngưỡng (S0+S1+S7, phạm vi chính 5coin) trên `R_n2_*`; 4h phải khai báo "không làm, XY không có nhãn". Giờ chạy: Claude đọc log run độ nhạy ngưỡng và báo ước lượng trước 13/11. *Đề nghị: làm nếu ≤ ~6 giờ máy, nếu không khai báo.* Ô thứ tự cắt: sau R1.

## 3. Danh sách việc (đánh số, đầu ra, người, hạn)
**Không train (Claude):**
| ID | Việc | Đầu ra | Hạn |
|---|---|---|---|
| P2 | Viết báo cáo LOGO 5coin (đã chạy, tái lập 24/24) | `bao_cao_logo_5coin` | 12/11 |
| P6 | Đưa ADDENDUM vào bản PLAN S6-UST trong project; chép PLAN_S6_5COIN vào repo (đã thay bằng scorer) | tệp cập nhật | 12/11 |
| P1 | **Bảng điểm 14 giả thuyết** (mục 1, mỗi hàng: kết luận đúng thang, tệp/ô bằng chứng, độ lực, giới hạn) + trích per_type S2 cho H1.3/H1.4 + bảng detection rate | `bang_diem_gia_thuyet` | nháp 13/11; chốt 20/11 |
| P3 | Kiểm định M2, M2p vs M0_dir trên `all` và 5coin từ OOF S1 (compare_oof, n_boot 1000, tái lập khớp run1) | bảng + 1 đoạn | 13/11 |
| P5 | Sửa phát biểu lỗi thời "up 24h vững" trong `chuan_bi_hop_nhom_train_v2`; ghi artifact LUSD/FRAX ở mọi bảng `all` | doc cập nhật | 14/11 |
| P4 | Phân tích mô tả lan truyền: (a) đồng-onset cặp có cạnh vs không cạnh; (b) `C_maker_usdc_share` trước SVB; (c) imbalance 3pool và B_flow quanh SVB/Terra. **Viết PLAN trước** (quy tắc đọc, nhãn "mô tả/post-hoc"), chạy trên XY + OOF, không train | `research/contagion_mechanism/` + báo cáo | PLAN 14/11; chạy 15/11 |

**Train (Minh chạy, Claude viết PLAN + scorer):**
| ID | Việc | Hạn |
|---|---|---|
| R1 | S6 đa seed (D-B), ô down 24h/6h trước, có đối chứng tái lập seed gốc = run1 | PLAN 13/11; chạy xong 16/11 |
| R2 | Độ dài n=2h (D-C), nếu duyệt | PLAN 14/11; chạy xong 19/11 |
| R3 (tùy chọn) | SHAP down 6h `--skip-m1` | chỉ nếu dư giờ, sau 20/11 |
| R4 (tùy chọn, cắt trước) | Attention M5b ở Terra/SVB | nếu không, khai báo là giới hạn |

**Cổng và nộp:**
| ID | Việc | Hạn |
|---|---|---|
| G | Go/no-go phương án A: ghi 1 dòng quyết định (đóng) vào memory và báo cáo | 17/11 |
| T10 | Rà soát độc lập: phiên mới, ngữ cảnh sạch, chỉ nhận bảng điểm + tệp kết quả, nhiệm vụ tìm chỗ nói quá | 21–23/11 |
| F | **Đóng băng thí nghiệm** | 24/11 |
| W | Viết báo cáo | 25–30/11; nộp ≈ 01/12 |
Thứ tự cắt nếu thiếu giờ: R4 → R3 → R2 → (R1 ô up). **Không cắt** P1, P2, P3, P4, T10.

## 4. Luật chơi (không đổi)
1. Run1 là kết quả chính, đóng băng (hash `faa404cf…`). Mọi thứ thêm là post-hoc, ngoài `train_v2/`, có nhãn.
2. Viết PLAN trước, chạy sau; không đổi quy tắc sau khi thấy số; khai báo nếu đã thấy dữ liệu trước.
3. Liệt kê đủ mọi ô, kể cả INSUFFICIENT_POWER; không chọn ô đẹp.
4. Chỉ nói "đóng góp / giúp" khi CONTRIBUTES ở ô đủ lực và vượt ồn nền.
5. Phạm vi `all` có artifact LUSD/FRAX: dùng 5coin làm phạm vi chính, `all` chỉ tham khảo.
6. Mọi chạy thêm phải qua kiểm tái lập/đối chứng trước khi tin số.

## 5. Được nói / không được nói (bản chốt)
**Được nói:** (1) Chia ngẫu nhiên làm PR-AUC của M2 tăng từ ≈0,4 lên 0,92–0,99 và gần như mọi hàng dương test đã có cùng sự kiện trong train; (2) trên 5 coin, mô hình học không hơn luật có hướng M0_dir ở các ô đủ lực, kể cả khi đổi ngưỡng 0,5%; (3) nhóm giá (A) và on-chain (B) mang thông tin, nhưng phần lớn là độ lệch giá của chính coin; (4) fusion, TCN/LSTM, GNN tĩnh không hơn M2 dưới cấu hình đã đăng ký; (5) không có bằng chứng đồ thị giúp, kể cả khi thêm cạnh UST; kết quả GNN nhạy với seed; (6) thứ tự thời gian Terra→USDT và USDC→DAI phù hợp giả thuyết ở mức mô tả, 2 sự kiện; (7) dữ liệu hiện có không đủ sức (8 cụm; cần ≈55) để khẳng định *không có* hiệu ứng.
**Không được nói:** "mô hình dự báo depeg tốt"; "cảnh báo sớm hơn luật"; "đồ thị không có ích nói chung"; "UST truyền sang USDT/USDC truyền sang DAI" như nhân quả; "bền ở mọi ngưỡng" (3% không kiểm được); "đã kiểm độ dài sự kiện" (nếu R2 chưa chạy); dùng số `all` làm bằng chứng; so trực tiếp với Lee et al.; "mạng xã hội không có ích" (không có dữ liệu); gọi rà soát là độc lập.

## 6. Cấu trúc báo cáo (khung)
1 Đề và giả thuyết · 2 Dữ liệu, nhãn, giới hạn (UST/USDe thiếu pool, tin GDELT từ 2021, LUSD/FRAX artifact) · 3 Phương pháp (LOEO cụm 72h, purge/embargo, bootstrap theo cụm, MDE, đăng ký trước, M0_dir) · 4 Kết quả theo Q01→Q03, mỗi giả thuyết một hàng bảng điểm · 5 Kiểm tra độ bền (ngưỡng, chia dữ liệu, seed, artifact) · 6 Sức mạnh thống kê như một kết quả · 7 Hạn chế thật · 8 Hướng mở rộng (pool UST/USDe, XY v4.11, dynamic GNN, dữ liệu mới sau 2026-06-30).

## 7. Việc ngoài code (Minh)
- Hỏi thầy: (a) kết quả "đã kiểm, không có bằng chứng ủng hộ" có được tính là hoàn thành giả thuyết không; (b) RQ3 chấm theo mô hình đồ thị hay chấp nhận mô tả sự kiện; (c) mạng xã hội trong H1.5 có bắt buộc không.
- Phối hợp khối Smart Contract: "hybrid M0_dir + M2" mới là giả thuyết thiết kế, chưa kiểm.
- Thu hồi 2 khóa Alchemy đã lộ.
- Xóa tệp tạm: `D:\BlockChains\_claude_tmp_schema_v4_10.json`, `_claude_tmp_policy_v4_2.json`, `docs\BAO_CAO_POST_HOC_TRAIN_V2_2026-11-07.md` (giữ chỗ), `research\threshold_sensitivity\out_synthetic*`.
