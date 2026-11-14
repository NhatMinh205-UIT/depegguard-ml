# S8 Explain (SHAP/permutation) ô down 24h + phát hiện về thành phần mẫu LUSD/FRAX

Ngày: 2026-11-08 · Nhãn: **bổ sung sau kết quả (post-hoc)**, không dùng để chọn lại mô hình (SPEC §15) · Người làm: Claude (tự rà soát, không độc lập)

## 0. Kết luận trước tiên

1. **S8 chạy đúng**: tái tạo M2 và M1 khớp run1 tuyệt đối (PR-AUC 0,4235 và 0,1900; sai lệch điểm tối đa 0).
2. **Phát hiện quan trọng hơn kết quả SHAP**: PR-AUC gộp của run1 bị **thành phần mẫu** chi phối. LUSD và FRAX chỉ có 161 hàng đủ điều kiện nhưng chiếm **100/244 hàng dương** (tỉ lệ dương 62–67% trong hai coin này, so với 0,05–0,7% ở các coin còn lại). Mô hình có thể "nhận ra coin" qua dấu vết thiếu dữ liệu và được thưởng PR-AUC.
3. **Hệ quả cho kết luận cũ**: khi bỏ LUSD+FRAX, ưu thế của mô hình biến mất ở hầu hết ô (bảng mục 3). Kết luận "up 24h là kết quả dương vững" mà tôi đưa ra trước đó **không còn đứng vững** và phải đính chính trước cuộc họp.

## 1. S8: những gì đã chạy

Ô chính `R_n1_1pct_down_24h` (SPEC §5D), M2 LightGBM + M1 Logistic, LOEO từ 2021, 8 fold, fold đại diện `loeo_c24` (quy tắc cố định trước: nhiều cụm dương nhất). Permutation theo khối 24h, 10 lần lặp. M1 mất 10.320 giây và không cho thông tin hữu ích (M1 yếu, PR-AUC 0,19); các lần chạy sau nên dùng `--skip-m1`.

## 2. Kết quả SHAP/permutation (ô down 24h)

**Tỉ trọng SHAP theo nhóm (mọi hàng test):** B 29,6% · E_macro 29,2% · A 20,0% · C 15,6% · D 2,9% · E_news 2,8%.

**Permutation M2, mức giảm PR-AUC khi xáo nhóm (baseline thô gộp = 0,534):** A 0,052 (sd 0,033) · C 0,027 · B 0,012 · E_news 0,006 · D 0,000 · E_macro −0,005 (sd 0,021). Cấp đặc trưng: A_dev_signed 0,034 · C_aave_supply_chg_24h 0,017 · B_flow_imb_24h 0,011; phần còn lại ≈ 0 hoặc âm.

**Cách đọc:**
- Quan trọng "theo từng nhóm" **nhỏ và phân tán**; độ dao động giữa các fold lớn (ví dụ nhóm B: trung bình giữa fold −0,035, sd 0,118), chỉ 5/8 fold có đủ ≥10 hàng dương để tính.
- **E_macro: SHAP nói 29% nhưng permutation ≈ 0 và đơn nguồn (S2) PR-AUC ≈ 0,02** → theo SPEC §5C ghi `REDUNDANCY_SUSPECTED`: đặc trưng vĩ mô giống nhau ở mọi coin nên chủ yếu đóng vai "dấu thời kỳ", không chứng minh giá trị dự báo.
- **Local ba sự kiện** (hàng dương sớm nhất = cơ hội cảnh báo xa nhất, quy tắc cố định trước): điểm thô Terra/UST 0,01 · SVB/USDC 0,00 · USDe 0,00. Với UST, các đóng góp lớn nhất đến từ đặc trưng **đang thiếu (NaN)** (`C_aave_supply_chg_24h`, `B_flow_swaps_6h`, `A_spread`): mô hình dùng *việc thiếu dữ liệu* làm tín hiệu. Với SVB, đóng góp dương chủ yếu từ E_macro, còn A/B/C âm.

## 3. Phát hiện: thành phần mẫu và PR-AUC gộp

Số hàng đủ điều kiện (down 24h, từ 2021) và tỉ lệ dương theo coin: DAI 44.402 (0,05%) · USDC 47.632 (0,05%) · USDT 48.061 (0,10%) · USDe 18.172 (0,13%) · UST 3.270 (0,73%) · **FRAX 39 (66,7%)** · **LUSD 122 (60,7%)**.

Đặc trưng thiếu tương ứng danh tính coin: `C_aave_supply_chg_24h` NaN → tỉ lệ dương 2,14% (khi có giá trị: 0,08%); `B3_curve_coin_share_dev` có giá trị → tỉ lệ dương 62%, và chỉ có ở LUSD/FRAX.

**PR-AUC gộp (OOF run1) so với bỏ LUSD+FRAX** (post-hoc, chưa có khoảng tin cậy):

| Ô | Mô hình | Tất cả | Bỏ LUSD+FRAX | Prevalence bỏ LUSD+FRAX |
|---|---|---|---|---|
| down 24h | M0 / M0_dir / M2 / M2p | 0,285 / 0,424 / 0,423 / 0,455 | 0,088 / **0,195** / 0,067 / 0,128 | 0,0155 |
| down 6h | M0 / M0_dir / M2 / M2p | 0,130 / 0,341 / 0,386 / 0,388 | 0,078 / 0,194 / **0,218** / 0,164 | 0,0039 |
| up 6h | M0 / M0_dir / M2 / M2p | 0,091 / 0,318 / 0,352 / 0,399 | 0,008 / 0,019 / 0,007 / 0,004 | 0,0003 |
| up 24h | M0 / M0_dir / M2 / M2p | 0,240 / 0,501 / 0,641 / 0,670 | 0,006 / 0,010 / **0,002** / 0,002 | 0,0010 |

(Trong nhóm "chỉ LUSD+FRAX" tỉ lệ dương 78–82% ở ô 24h, PR-AUC gần 0,9–0,97.)

**Theo từng coin (5 coin chính, bỏ LUSD+FRAX), PR-AUC M0_dir / M2:** USDT down 24h 0,395 / 0,177; down 6h 0,618 / 0,573. UST down 24h 0,478 / 0,486 (cùng mức luật). USDe up 24h 0,276 / 0,058. DAI, USDC: mô hình không hơn luật đáng kể. Mỗi con số dựa trên 6–48 hàng dương (1–2 cụm), không có khoảng tin cậy.

## 4. Ý nghĩa

- **Không phải lỗi của người chạy**: đây là hệ quả của việc LUSD/FRAX chỉ có dữ liệu giá thưa (báo cáo chính ghi nhóm A chỉ 12–16% ở hai coin này; suy luận: hàng chỉ tồn tại quanh các sự kiện nên tỉ lệ dương nhân tạo cao). Kiểm tra D6 (loại cụm chỉ có LUSD) chưa bắt được hiệu ứng ở mức **hàng** này.
- **Ảnh hưởng tới kết luận**: PR-AUC gộp (S1–S7) và các kết luận LOGO/đơn nguồn của S2–S3 (ví dụ "A và B mang thông tin" ở down 6h) có thể bị lẫn hiệu ứng nhận diện coin, vì dấu vết thiếu dữ liệu gắn với nhóm đặc trưng. Cần kiểm lại trên 5 coin chính trước khi giữ các kết luận đó.
- **Điều vẫn đứng được (thận trọng):** ở 5 coin chính, M2 ngang hoặc nhỉnh hơn M0_dir ở down 6h (0,218 vs 0,194, chưa có khoảng tin cậy). Luật có hướng M0_dir mạnh hơn mô hình ở down 24h.
- **Kết quả âm/yếu của fusion, chuỗi, đồ thị, LOSO** không phụ thuộc phát hiện này theo hướng làm tốt hơn; chúng cần được kiểm lại trên 5 coin chính nhưng khó đổi chiều.

## 5. Việc nên làm tiếp (theo thứ tự)

1. **Tính lại trên OOF đã lưu, không huấn luyện lại**: PR-AUC, ΔPR-AUC so với M0/M0_dir và khoảng tin cậy bootstrap theo cụm trên **5 coin chính** (bỏ LUSD, FRAX), kèm bảng từng coin. Chi phí thấp (vài chục phút). Nhãn "post-hoc".
2. **Nếu muốn sửa tận gốc:** thu thập chuỗi giá **liên tục** cho LUSD và FRAX (kiểm tra khả thi: nguồn giá, chi phí), để hàng đủ điều kiện có tỉ lệ dương thực tế. Đây là khoảng trống dữ liệu đáng làm hơn pool UST/USDe; cần XY mới + kiểm lại + ký lại GOLD.
3. S8 cho 3 ô bổ sung (down 6h, up 6h, up 24h) với `--skip-m1`: ưu tiên thấp hơn cho đến khi bước 1 xong.
4. Không cần chạy lại cả pipeline cho đến khi quyết định về bước 2.
