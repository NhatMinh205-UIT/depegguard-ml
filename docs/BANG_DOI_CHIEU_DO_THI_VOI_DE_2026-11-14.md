# Đối chiếu RQ3 (đồ thị) và các phương pháp với đề của thầy — 2026-11-14

Nguồn đề: `Danh sách bài tập lớn (1).docx`, Bài tập 10, Câu hỏi 01–03. Nguồn bằng chứng: bản chốt `BANG_DIEM_GIA_THUYET_2026-11-13_FINAL`, `TRAIN_V2_SPEC_PREREG` §11–§12, `bao_cao_ket_qua_train_v2_s0_s7` §4.7–§4.8, `bao_cao_dyn_gnn_r5`, `bao_cao_attention_m5b`.
Mục đích: nói rõ **đề đặc tả gì, đề tài dựng được gì, không dựng được gì và vì sao**, để thiếu thì có khai báo, không im lặng. Tài liệu này không thêm thí nghiệm nào và không đổi kết luận nào.

## 1. Đồ thị: node và cạnh

Đề (Câu hỏi 03) hỏi về "đồ thị động biểu diễn quan hệ thanh khoản, tài sản thế chấp và dòng tiền giữa **stablecoin, DEX, lending protocol và bridge**", và đề xuất 6 loại node, 6 loại cạnh.

| Đề đặc tả | Đề tài dựng | Trạng thái | Vì sao / ghi chú |
|---|---|---|---|
| **Node** Stablecoin | 7 node (DAI, FRAX, LUSD, USDC, USDT, USDe, UST) | **Có** | |
| Node Tài sản thế chấp | Không là node riêng. Thông tin collateral vào làm **đặc trưng nhóm C** của node stablecoin và làm cạnh `collateral_exposure` | **Thay bằng đặc trưng** | Đồ thị đồng nhất (1 loại node), không dị thể |
| Node DEX pool | Không là node. Pool xuất hiện như cạnh `shared_pool` giữa hai stablecoin và như đặc trưng nhóm B (Curve 3pool) | **Thay bằng cạnh/đặc trưng** | Như trên |
| Node Lending market | Không là node. Xuất hiện như cạnh `lending_link` (Aave) và đặc trưng nhóm C | **Thay bằng cạnh/đặc trưng** | Như trên |
| Node **Bridge** | **Không** | **Không làm** | XY v4.10 (164 cột) không có cột bridge; không thu thập dữ liệu bridge. Không nên viết là "đã thử" |
| Node Giao thức/tổ chức phát hành | Không là node. Thông tin dự trữ/phát hành vào nhóm D và E_news của node stablecoin | **Thay bằng đặc trưng** | |
| **Cạnh** stablecoin được bảo chứng bởi tài sản | `collateral_exposure` USDC→DAI (một chiều, Maker) | **Có, một cạnh** | Chỉ có cặp USDC→DAI; không có FRAX–USDC |
| Cạnh hai token cùng pool thanh khoản | `shared_pool`: DAI–USDC–USDT (Curve 3pool, Uniswap v3), và LUSD/FRAX với bộ ba qua metapool 3CRV (cạnh gián tiếp, D14) | **Có** | UST cô lập vì không có dữ liệu pool UST–3CRV trong XY (xem R5: trọng số theo giờ của pool UST không dùng) |
| Cạnh dùng làm collateral hoặc debt | `lending_link` giữa DAI/USDC/USDT/USDe (Aave; USDe từ 2024-06-06) | **Có** | |
| Cạnh **dòng swap** giữa hai tài sản | Không là cạnh. Một phần ở đặc trưng nhóm A/B (mất cân bằng, swap flow 3pool) | **Không làm như cạnh** | |
| Cạnh **dòng bridge** giữa các chain | **Không** | **Không làm** | Như node bridge |
| Cạnh **nhóm holder lớn giống nhau** | **Không** | **Không làm** | Không có dữ liệu holder trong XY; không thu thập |

**Hệ quả cần nêu thẳng:** đồ thị của đề tài là đồ thị **đồng nhất 7 node, 3 họ cạnh**, và mã run1 gộp mọi họ cạnh vào **một ma trận kề nhị phân** (ghi ở PLAN R5, addendum mục 10). Nghĩa là mô hình không phân biệt được loại cạnh. Đây là lý do R-GCN (mục 2) sẽ là lựa chọn tự nhiên nếu có thêm thời gian, và là giới hạn của kết luận RQ3.

## 2. Mô hình

| Đề đặc tả | Đề tài | Trạng thái | Ghi chú |
|---|---|---|---|
| Baseline: **VAR, XGBoost hoặc LSTM** riêng cho từng stablecoin | M5x (XGBoost từng coin, không láng giềng) và M3b (LSTM) | **Có** (đề dùng "hoặc") | **VAR không làm.** M3b là LSTM huấn luyện chung các coin, không phải LSTM riêng từng coin; baseline riêng từng coin là M5x |
| Static graph: **GCN, GraphSAGE, R-GCN** | GraphSAGE (M5a) và GAT (M5b) | **Một phần** | GCN và R-GCN không làm. GAT không nằm trong danh sách của đề. Kế hoạch bổ sung của đề tài đã ghi mức tối thiểu của RQ3 là "static GraphSAGE/GAT so với XGBoost/VAR độc lập" |
| Dynamic graph: **Temporal Graph Network hoặc temporal heterogeneous GNN** | **Không làm** T-GNN/TGN. Chỉ có R5: GNN tĩnh có trọng số cạnh theo thời gian (hai họ cạnh, hàm trọng số đặt tay) | **Không làm bản đầy đủ**; R5 là bản tối thiểu, **không** gọi là TGN | Đã đóng từ kế hoạch chốt; R5 mở lại một phần theo yêu cầu 13/11 |
| Giải thích: **attention weight hoặc GNNExplainer** | Attention của M5b (R4) | **Có** (đề dùng "hoặc") | GNNExplainer không làm. SPEC §11 còn hứa biểu đồ SHAP cục bộ cho Terra/SVB/USDe. **Đính chính:** bảng SHAP cục bộ đã có trong báo cáo S8/R3 (số liệu), nhưng chưa có biểu đồ waterfall; biểu đồ được vẽ ở bước hậu kiểm sau đóng băng (`research/post_freeze/local_shap/`) |
| Đánh giá: **LOEO và LOSO** | LOEO cho mọi mô hình; LOSO **chỉ chạy cho M2** (S7) | **Một phần** | **LOSO chưa chạy cho GNN.** Không nên viết "GNN đã đánh giá bằng LOSO" |

## 3. Câu hỏi 01 (liên quan, để đối chiếu cùng lúc)

| Đề đặc tả | Đề tài | Trạng thái |
|---|---|---|
| Logistic Regression giải thích cơ sở | M1 | Có |
| XGBoost hoặc LightGBM | M2 (LightGBM), M2p (XGBoost) | Có |
| **SHAP** và permutation importance | **TreeSHAP cho M2** và hoán vị theo khối 24h: ô down 24h (S8, `bao_cao_explain_s8_va_phat_hien_lusd_frax`, có cả M1) và ô down 6h (R3, `bao_cao_explain_down6h`) | **Có, chỉ ở hai ô down (24h, 6h); chưa làm ô up và 1h.** Hoán vị đo được ở 2 fold (6h) và 5 fold (24h). Bản chốt trước đây không nêu tên SHAP trong ô bằng chứng; đã bổ sung ở H1.1 |
| Kiểm định riêng từng loại stablecoin và từng horizon | Phụ lục A (theo loại, mô tả, 1–3 cụm/ô) và 3 horizon (1h không kết luận được) | Có, nhưng **không đủ lực theo loại** |
| Spread, **độ sâu sổ lệnh**, CEX–DEX, mất cân bằng | Spread có (`A_spread`), CEX–DEX "now" bị loại khỏi allowlist, **sổ lệnh L2 không có** (dữ liệu lịch sử thường phải mua) | Một phần; ghi ở H1.1 |
| Mạng xã hội | Không thu thập | Không làm; ghi ở H1.5 |

## 4. Điều tài liệu này **không** nói

- Không nói đề tài "đã dựng đồ thị dị thể", "đã kiểm TGN", "đã kiểm LOSO cho GNN", "đã dùng bridge/holder".
- Không nói các mục "không làm" là không quan trọng. Hai mục có thể làm tiếp nếu có thêm thời gian và dữ liệu, theo thứ tự đáng làm: (i) R-GCN trên đồ thị đã có (không cần dữ liệu mới, vì họ cạnh đã có sẵn trong mã); (ii) LOSO cho GNN. Cả hai nằm sau mốc đóng băng nên thuộc "hướng mở rộng", không vào kết quả chính.
- Đề dùng chữ "đề xuất" và "hoặc" cho phần phương pháp, nên các mục "một phần" ở trên không phải vi phạm yêu cầu cứng; nhưng Câu hỏi 03 ghi bridge trong **chính câu hỏi**, không chỉ ở phần đề xuất, nên bridge cần khai báo như giới hạn dữ liệu.
