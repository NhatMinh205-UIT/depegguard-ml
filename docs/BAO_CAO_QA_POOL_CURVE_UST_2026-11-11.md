# QA dữ liệu pool Curve UST-3CRV (phương án A) — 2026-11-11

Nhãn: dữ liệu thô ứng viên (`raw_candidate_not_features_or_model_ready`). Chưa nối vào XY, chưa dùng để huấn luyện. Người làm: Claude (tự rà soát, chưa có người độc lập).

Thư mục: `E:\DepegGuard_PC_v1_2\data_v2\data\raw\C_defi_lending\curve_pools_v1\UST_3CRV_{A,B}\`. Tệp mới do QA tạo: `curve_pool_hourly.csv`, `QA_REPORT.json` (mỗi pool).

## 1. Thu thập
| | Pool A `0x890f…985f` | Pool B `0xCEAF…B269` |
|---|---|---|
| Khoảng | 2021-12-01 → 2022-06-01 (loại trừ cuối) | giống A |
| Giờ OK / lỗi | 4368 / 0 | 4368 / 0 |
| Phủ, giờ thiếu, trùng | 100%, 0, 0 | 100%, 0, 0 |
| Khối không đơn điệu / sau giờ / cũ >15 phút | 0 / 0 / 0 | 0 / 0 / 0 |
| Cờ virtual price tụt >1% | 0 | 0 |
| Cờ cung LP bằng 0, NaN | 0, 0 | 0, 0 |
| Cờ giá ngoài [0.05;5] | 448 | 447 |
| Cờ số dư nhảy >50%/giờ | 7 | 12 |

Cờ "giá ngoài khoảng" là sập thật của UST (không phải lỗi dữ liệu): giá thấp nhất trong cửa sổ Terra là 0,0909 (13/05 11:00) ở cả hai pool.

## 2. Quy mô (ước lượng USD = số dư UST × giá + số dư 3Crv × virtual price 3pool; chỉ là ước lượng)
- Pool A: trung vị khoảng 35 triệu USD, cao nhất khoảng 103 triệu (29/01/2022).
- Pool B: trung vị khoảng 858 triệu USD, cao nhất khoảng 1,36 tỷ (09/03/2022). Trung vị chiếm khoảng 97% tổng A+B.
- **Pool B là pool UST lớn trong hai pool; pool A nhỏ, không đại diện.** Dùng B làm pool chính. Chưa kiểm xem còn pool UST nào khác trên Curve ngoài A và B (không được nói "A+B là toàn bộ thanh khoản UST trên Curve").

## 2b. Hai pool khớp nhau
- Chênh giá A−B: trung vị 0,0005; phân vị 95% của |chênh| 0,0041; cực đại 0,186 (12/05 23:00, lúc pool A mỏng).
- Cửa sổ Terra (07–14/05): tương quan giá A và B 0,9946.
- Lần đầu giá < 0,98: A 09/05 17:00, B 09/05 18:00. Lần đầu < 0,95: cả hai 09/05 19:00. Lần đầu < 0,90: A 09/05 22:00, B 09/05 23:00.

## 3. Quan sát mô tả quanh Terra (pool B, giá ước lượng USD của UST)
- 07/05 23:00: giá thoáng xuống dưới 0,99, sau đó 0,993–0,998 trong 08/05 và sáng 09/05.
- Thị phần UST trong pool: 0,71 lúc 08/05 12:00 (trung vị cả kỳ 0,49); 0,69 lúc 09/05 13:00; 0,74 lúc 09/05 14:00; 0,90 lúc 09/05 19:00.
- Nhãn XY của dự án đặt onset UST ở 09/05 14:00 (nhãn thị trường, nguồn khác). **Cập nhật 2026-11-11 sau phép kiểm tín hiệu pool:** thị phần UST vượt 0,60 từ 08/05 17:00 (21 giờ trước nhãn), nhưng giá pool gần như chưa dịch chuyển (0,9943 lúc 09/05 13:00), và M0_dir/M2 đã cảnh báo sớm hơn (khoảng 45 giờ). Xem `BAO_CAO_TIN_HIEU_POOL_UST_2026-11-11.md`. Câu "pool có dấu hiệu căng trước nhãn nhiều giờ" trong bản đầu của báo cáo này chỉ đúng với thị phần, không đúng với giá, và pool không sớm hơn mô hình hiện có.
- Có 12 giờ số dư nhảy >50% (4 giờ ở 12/2021, 4 giờ trong 07–11/05, 2 giờ 15/05, 2 giờ cuối 05/2022). Chỉ là cờ thông tin, chưa kiểm từng giờ.

## 4. Hạn chế
- `availability_verified = false`: độ trễ chỉ mục/nguồn được giả định (2 phút), chưa kiểm. Hàng giờ dùng khối archive tại giờ nên không rò rỉ tương lai theo thiết kế, nhưng chưa có kiểm độc lập.
- Dữ liệu lịch sử 2021 phụ thuộc nhà cung cấp archive; không phải bảo đảm đầy đủ.
- Giá ước lượng USD dùng virtual price của 3pool (đã kiểm khớp 1,0398 ở một thời điểm); chưa so với giá UST của XY theo từng giờ.
- Chưa nối vào XY: muốn dùng cho huấn luyện cần phiên bản XY mới, QA lại, ký lại GOLD (xem quyết định 05/11/2026).
