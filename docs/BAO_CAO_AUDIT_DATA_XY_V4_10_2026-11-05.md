# Báo cáo kiểm tra chất lượng dữ liệu XY v4.10 trước thực nghiệm — 2026-11-05

Người thực hiện: Claude (tự rà soát, thay Codex cross-check đã bị bỏ qua → KHÔNG độc lập).
Dữ liệu: `xy_1h_candidate_v4_10_news_v1_2.parquet`, SHA256 `6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396`.
Phạm vi: chỉ đọc dữ liệu, không huấn luyện mô hình, không ghi vào repo. Script: `docs/audit/audit_xy.py`, `docs/audit/audit2.py`.

## 0. Ghi chú về thứ tự thực hiện (nêu thẳng)
GOLD đã được ký (tạo file marker) TRƯỚC khi chạy kiểm tra nội dung dữ liệu này. Lúc ký chỉ mới kiểm mã, pipeline, cấu hình, test, schema và SHA. Kiểm tra nội dung dữ liệu làm ngay sau đó, kết quả bên dưới. Không có phát hiện nào cần thu hồi GOLD.

## 1. Cấu trúc
- 312.396 hàng, 7 đồng (DAI, FRAX, LUSD, USDC, USDT, USDe, UST), 2017-03-29 → 2026-06-30.
- 0 hàng trùng (coin, event_ts); mọi event_ts đúng đầu giờ; 0 khoảng trống > 1 giờ trong từng đồng.
- Số hàng/đồng: USDT 81.127, DAI 59.288, USDC 56.769, FRAX 46.456, LUSD 45.665, USDe 19.738, UST 3.353 (2021-12-24 → 2022-05-13).

## 2. Nhãn (6 ô chính) — tính lại độc lập từ ev_onset
Với mỗi hàng elig, tính lại "có onset trong (t, t+h]" và so với y: **0 hàng lệch ở cả 6 ô**, y luôn thuộc {0,1}.

| ô | hàng elig | dương | tỉ lệ dương |
|---|---|---|---|
| down 1h | 209.739 | 37 | 0,018% |
| down 6h | 199.441 | 209 | 0,105% |
| down 24h | 188.011 | 803 | 0,427% |
| up 1h | 207.896 | 69 | 0,033% |
| up 6h | 199.062 | 396 | 0,199% |
| up 24h | 189.104 | 1.485 | 0,785% |

Onset: 42 (down), 172 (up). Ô 1h (và ô down 6h) có rất ít dương và ít cụm độc lập → dự kiến nhiều kết luận INSUFFICIENT_POWER; đây là giới hạn của dữ liệu, không phải lỗi.

## 3. Đặc trưng (164) và cờ thiếu (14)
- Không có cột hằng, không có inf, không có |giá trị| > 1e12; không có cột 100% NaN.
- **Thiếu dữ liệu nhiều và có cấu trúc**: NaN trung bình 54,6%; 58/164 cột NaN > 80%, chỉ 8 cột NaN < 10%. Cao nhất: E_news_tone_mean_1h, E_news_neg_ratio_1h (97,8%), D_reserve_*_strict (92%). Nguyên nhân là độ phủ nguồn theo đồng/thời kỳ (đã ghi ở G7). Hệ quả: các so sánh theo nguồn phải đọc cùng cohort (own/common) như SPEC; không điền 0.
- **Khuyết điểm nhỏ của cờ `B_curve_imbal_3pool_missing`**: ở 13.598 hàng (USDe 12.670, UST 928) cờ là null thay vì 1, trong khi cột gốc cũng NaN. 13 cờ còn lại khớp hoàn toàn với NaN của cột gốc. Không rò rỉ (thiếu vẫn là thiếu). Đã thử bằng dữ liệu giả có cờ null: M1/M2/M2p/M4/TCN/LSTM/GNN chạy bình thường, không có điểm NaN. Không sửa dữ liệu; ghi nhận là giới hạn.
- Phát hiện phụ: dữ liệu giả của pipeline không có cột cờ `_missing` nào, nên 14 cờ thật chưa từng đi qua test trước lần thử này (đã thử, ổn).

## 4. Sàng lọc rò rỉ (AUC đơn biến cực đoan, ngưỡng > 0,95 hoặc < 0,05)
Chạy trên các hàng elig của từng ô; chỉ báo cột vượt ngưỡng; 36 cặp (cột × ô) bị gắn cờ. KHÔNG dùng để loại/thêm đặc trưng (SPEC §15); chỉ để tìm bằng chứng rò rỉ thời điểm.
- **A_dev_\*, D_oracle_dev (16 cặp)**: là các thước đo độ lệch giá hiện tại; nhãn là "vượt 1% trong h giờ tới" nên AUC cao ở horizon ngắn là hiển nhiên (luật M0 chính là A_dev). Không phải bằng chứng rò rỉ.
- **B_flow_\* (down 6h, 14 cặp) và A_cexdex_dex_swaps/implied (up 6h)**: chỉ 24 (và 6) hàng dương, tập trung ở 1–2 đợt căng thẳng (UST 2022-05, USDC/SVB 2023-03). Dòng tiền tăng vọt trước/trong khủng hoảng là hợp lý; mẫu quá ít để kết luận → các ô này dự kiến INSUFFICIENT_POWER. Tôi KHÔNG tự kiểm độc lập thời điểm khả dụng của B_flow; dựa vào G1 (8/8 PASS).
- **C_maker_\* (4 cặp, chỉ DAI)**: biến mức (tổng tài sản thế chấp, tỉ trọng) trôi theo thời gian, dương tập trung giai đoạn 2019–2021 → là đại diện cho thời kỳ (era proxy), không phải rò rỉ. Cần thận trọng khi đọc đóng góp của nhóm C_maker; LOEO theo cụm hệ thống vẫn đánh giá đúng.
- Không cặp nào cho thấy dấu hiệu rò rỉ thời điểm cần sửa.

## 5. E_news coverage
OK 257.266 | OUTSIDE_NEWS_COVERAGE 52.682 | SOURCE_UNVERIFIED_GAP 2.448.

## 6. Kết luận
Dữ liệu sạch về cấu trúc và nhãn; thiếu dữ liệu lớn nhưng có cấu trúc và đã được ghi ở các cổng trước; không thấy bằng chứng rò rỉ thời điểm. Hai giới hạn cần nhớ khi diễn giải: (1) nhiều ô có rất ít dương/cụm → INSUFFICIENT_POWER; (2) vài nhóm đặc trưng (C_maker, B_flow) bị chi phối bởi thời kỳ/1–2 đợt khủng hoảng. Không thu hồi GOLD.
Hạn chế của chính bản kiểm tra: tự làm, không độc lập; không kiểm thời điểm khả dụng từng cột (dựa G1); sàng lọc AUC đơn biến không bắt được rò rỉ đa biến.
