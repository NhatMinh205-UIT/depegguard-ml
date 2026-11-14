# Báo cáo P4: cơ chế lan truyền (mô tả) — 2026-11-11

Nhãn: **post-hoc, mô tả, không train.** Quy tắc viết trước khi chạy: `plan_co_che_lan_truyen_2026-11-11`. Script: `research/contagion_mechanism/run_contagion_mechanism.py`; CSV: `research/contagion_mechanism/out/`. Người làm: Claude (tự rà soát, chưa độc lập). Hai sự kiện lan truyền (Terra, SVB) là toàn bộ bằng chứng nên **mọi số dưới đây là mô tả, không phải kiểm định**.

Một thay đổi so với PLAN, ghi rõ: PLAN (a) tính trên 7 coin. Sau khi thấy kết quả bị LUSD/FRAX chi phối, tôi chạy thêm cùng quy tắc trên 5coin (phạm vi chính của dự án). Cả hai bảng đều dưới đây; phần 5coin là bổ sung sau khi xem số.

## (a) Đồng onset theo cặp, cạnh vs không cạnh (cửa sổ 72h, đối chứng dịch vòng 2000 lần)

**Bảng 7 coin (đúng PLAN), số cặp (i, j, ngày) có onset của j trong 72h sau onset của i**

| Nhãn | Lớp cặp | Thật | Kỳ vọng nền | p95 nền |
|---|---|---|---|---|
| 1% down | có cạnh | 6 | 0,11 | 1 |
| 1% down | không cạnh | 5 | 0,09 | 1 |
| 0,5% down | có cạnh | 7 | 0,53 | 2 |
| 0,5% down | không cạnh | 2 | 1,40 | 4 |
| 1% up | có cạnh / không cạnh | 1 / 0 | 0,44 / 0,16 | 2 / 1 |
| 0,5% up | có cạnh / không cạnh | 2 / 8 | 1,26 / 3,66 | 4 / 9 |

Đọc: ở 1% down cả hai lớp cao hơn nền, nhưng **9/11 cặp có LUSD hoặc FRAX** (hai coin artifact, cạnh của chúng là gián tiếp qua metapool). Cả hai lớp đều vượt nền nên cạnh không phân biệt được lan truyền với không cạnh. Ở các nhãn khác không có hiệu ứng nhất quán (0,5% up: cặp không cạnh thật 8 so với nền 3,66 là chủ yếu LUSD–UST năm 2022, không liên quan lan truyền depeg xuống).

**Bảng 5 coin (bổ sung)**

| Nhãn | Lớp cặp | Thật | Cặp |
|---|---|---|---|
| 1% down | có cạnh | 1 | USDC→DAI, trễ 2h (SVB) |
| 1% down | không cạnh | 1 | UST→USDT, trễ 64h (Terra) |
| 0,5% down, 1% up, 0,5% up | cả hai | 0 | — |

Hai trường hợp, mỗi trường hợp thuộc một cụm sự kiện. Giả lập dịch vòng cho p thô 0,02 và 0,004, nhưng giả lập coi các coin độc lập còn dữ liệu thật là cụm, nên **không dùng p này làm kiểm định**.

## (b) C_maker_usdc_share (DAI) trước SVB
Cột chỉ có ở DAI, cập nhật 1 lần/ngày lúc 23:00 UTC (2007 giá trị khác nhau trên 48166 giờ). Tại onset USDC (2023-03-11 01:00 UTC):

| Thời điểm | Giá trị | Phân vị so với lịch sử DAI từ 2021 |
|---|---|---|
| −72h | 0,309 | 49% |
| −24h | 0,311 | 49% |
| −1h | 0,321 | 52% |
| +24h | 0,367 | 65% |
| 12/03 23:00 | 0,508 | — |

Trong 14 ngày trước SVB tỷ trọng đi ngang 0,30–0,33; **không có mức bất thường trước onset** (quy tắc: cần phân vị ≥ 95% ở −24h). Tỷ trọng tăng sau onset (0,37 rồi 0,51), phù hợp với việc DAI bị đổi sang USDC, nhưng đó là hệ quả sau, không phải tín hiệu báo trước. Tỷ trọng USDC trong collateral của DAI là hằng số cơ cấu (≈ 30%); nó có thể giải thích vì sao DAI nhạy với USDC, không giải thích thời điểm.

## (c) B_curve_imbal_3pool và B_flow quanh SVB và Terra
Lưu ý: `B_curve_imbal_3pool` là đặc trưng của pool 3pool, **giá trị giống hệt nhau ở DAI, USDC, USDT** (một chuỗi, không phải ba). Z-điểm trượt 720h quá khứ, kích hoạt = |z| ≥ 3 liên tiếp ≥ 2 giờ.

| Sự kiện | Cột | Kích hoạt đầu tiên so với onset chính | z lớn nhất trong 72h trước | Tỉ lệ nền (cửa sổ 144h yên tĩnh có kích hoạt) |
|---|---|---|---|---|
| SVB (USDC 11/03 01:00) | B_curve_imbal_3pool | −2 giờ (z = 5,16 tại −1h) | 5,73 | **16,8%** (113 khối) |
| Terra (UST 09/05 14:00) | B_curve_imbal_3pool | −32 giờ (z = 4,33 tại −24h) | 4,35 | **16,8%** |
| cả hai | B_flow_imb_6h | không kích hoạt | ≤ 2,0 | 0% |
| cả hai | B_flow_imb_24h | không kích hoạt (|z| ≤ 2,65) | ≤ 2,65 | 7–12% theo coin |

Đọc theo quy tắc đặt trước ("đáng chú ý" chỉ khi có kích hoạt VÀ tỉ lệ nền < 10%): mất cân bằng 3pool có kích hoạt trước onset ở cả hai sự kiện (SVB sớm 2h, Terra sớm 32h) **nhưng 16,8% cửa sổ yên tĩnh cũng kích hoạt (10,7% với cửa sổ 72h trước)**, nên không phân biệt được với thường ngày. Dòng chảy B_flow không có dấu hiệu bất thường ở cả hai sự kiện.

## Kết luận cho H3.1–H3.3
- **H3.1** (quan hệ pool/collateral mạnh → đồng depeg/lan truyền cao hơn): **MÔ TẢ, chưa ủng hộ.** Ở 5coin chỉ có 2 cặp đồng onset, một có cạnh (USDC→DAI 2h) và một không có cạnh trong đồ thị run1 (UST→USDT 64h). Với 7 coin thì cả hai lớp đều vượt nền và chủ yếu do LUSD/FRAX. Không tách được hiệu ứng của cạnh.
- **H3.2** (USDC → DAI vì USDC trong collateral DAI): **MÔ TẢ.** Thứ tự thời gian phù hợp (DAI sau USDC 2h), nhưng tỷ trọng USDC trong collateral không bất thường trước SVB (phân vị 49–52%), và M0_dir (chỉ giá của chính DAI) cảnh báo tương đương nên không chứng minh truyền tín hiệu.
- **H3.3** (mất cân bằng Curve): **MÔ TẢ cho Curve 3pool, KHÔNG ĐỦ DỮ LIỆU cho liên-DEX/lending.** 3pool lệch mạnh trước cả hai sự kiện (z 4–6) nhưng mức này cũng xảy ra ở 17% cửa sổ bình thường; dòng chảy không bất thường.

## Được nói / không được nói
**Được nói:** thứ tự thời gian và độ trễ (DAI 2h sau USDC, USDT 64h sau UST); 3pool lệch trước cả hai sự kiện nhưng cũng lệch như vậy ở 1/6 cửa sổ bình thường; tỷ trọng USDC không bất thường trước SVB; ghi kèm "2 sự kiện".
**Không được nói:** "USDC truyền sang DAI vì collateral", "mất cân bằng Curve báo trước depeg", "cạnh đồ thị giải thích lan truyền"; dùng p giả lập như kiểm định; coi LUSD/FRAX làm bằng chứng lan truyền.

## Hạn chế
2 sự kiện; UST, USDe, FRAX, LUSD không có cột B/C (độ phủ 0%); `C_maker_usdc_share` cập nhật theo ngày; z-điểm có tham số cố định chọn trước (720h, |z| ≥ 3, ≥ 2 giờ), chưa kiểm độ nhạy; nền (c) loại ±7 ngày quanh mọi onset nhưng vẫn là 113 khối.
