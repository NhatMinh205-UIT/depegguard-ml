# Kiểm tín hiệu pool Curve UST-3CRV (pool B) tại Terra — 2026-11-11

Nhãn: **post-hoc, mô tả, một sự kiện**. Không huấn luyện. Quy tắc viết trước khi chạy: `research/pool_signal/PLAN_POOL_SIGNAL.md` (kèm khai báo: tôi đã xem dữ liệu pool quanh Terra trước khi viết quy tắc). Script: `research/pool_signal/pool_signal_check.py`. Kết quả: `research/pool_signal/out/`. Người làm: Claude (tự rà soát, chưa có người độc lập).

## 1. Câu hỏi
Luật đơn giản trên pool B có cho tín hiệu sớm hơn và ít cảnh báo giả hơn so với M0_dir và M2 (run1) tại Terra không? Dùng để quyết định phương án A (có đáng đầu tư thêm dữ liệu pool hay không).

## 2. Kết quả (onset UST 2022-05-09 14:00, ô down 24h, 24 hàng dương, 144 hàng âm)

| Nguồn | Luật | Hàng dương bắt được | Sớm (giờ, chuỗi liên tục đến onset) | Giờ cảnh báo trong 144 hàng âm |
|---|---|---|---|---|
| Mô hình | M0_dir FPR 1% | 24/24 | 45 | 21 |
| Mô hình | M2 FPR 1% | 24/24 | 47 | 53 |
| Pool | P995 (giá < 0,995) | 6/24 | 2 | 9 |
| Pool | P990 (giá < 0,99) | 0/24 | không có | 2 |
| Pool | S60 (thị phần UST > 0,60) | 22/24 | 21 | 17 |
| Pool | S70 (thị phần UST > 0,70) | 1/24 | không có | 8 |

Kiểm tay: cảnh báo M0_dir là một chuỗi liên tục từ 07/05 17:00 đến 09/05 13:00 (45 giờ). Luật S60 bắt đầu chuỗi 08/05 17:00 (21 giờ), vì thị phần tụt xuống 0,57 lúc 08/05 15:00. Giá pool lúc 09/05 13:00 là 0,9943, gần như chưa dịch chuyển so với bình thường.

Ô down 6h cho cùng kết luận (xem `pool_signal_results.csv`).

## 3. Quyết định theo quy tắc đã đăng ký
- Điều kiện (i): pool sớm hơn mô hình tốt nhất ≥ 6 giờ. **Không luật nào đạt** (S60 sớm 21 giờ, mô hình 45–47 giờ).
- Điều kiện (ii): giờ cảnh báo giả ≤ 21 (M0_dir). Cả 4 luật đạt.
- **Nhãn theo quy tắc: HỖN HỢP** (chỉ đạt một điều kiện). Về thực chất là **không thêm tín hiệu sớm**: điều kiện (ii) đạt chủ yếu vì luật pool ít khi bật (một luật không bao giờ bật thì có 0 cảnh báo giả), nên điều kiện này yếu, tôi ghi lại như một điểm yếu của quy tắc, không sửa sau khi thấy số.
- **Kết luận cho phương án A: không có cơ sở để huấn luyện lại S6 hay dựng XY mới với kỳ vọng tín hiệu sớm.** M0_dir và M2 đã cảnh báo sớm khoảng 45 giờ trước nhãn mà không cần dữ liệu pool.

## 4. Bối cảnh giai đoạn yên (2021-12-01 → 2022-05-06, 3768 giờ; chỉ luật pool, không dùng cho quyết định)
| Luật | Giờ cảnh báo | Số đợt | Đợt dài nhất (giờ) |
|---|---|---|---|
| P995 | 16 | 3 | 8 |
| P990 | 6 | 1 | 6 |
| S60 | 22 | 3 | 9 |
| S70 | 4 | 1 | 4 |

Mọi cảnh báo trong giai đoạn yên nằm quanh 27–29/01/2022 (pool B xuống 0,985): luật pool ít cảnh báo giả trong 5 tháng, nhưng chỉ có một đợt biến động để xét.

## 5. Được và không được nói
**Được nói:** pool B, tại Terra, có thị phần UST vượt 0,60 từ 08/05 17:00 (21 giờ trước nhãn) nhưng giá pool gần như chưa dịch chuyển cho tới trước onset; M0_dir và M2 đã cảnh báo sớm hơn (45–47 giờ).
**Không được nói:** pool "dự báo" depeg; luật pool "kém/tốt hơn" mô hình học máy (một sự kiện, không CI); nhãn "FA" giờ cảnh báo giả là chắc chắn sai — các giờ y=0 ngay trước cửa sổ dương nằm trong giai đoạn UST đang căng (M0_dir cảnh báo liên tục 21 giờ trong đó), nên số "cảnh báo giả" của mọi nguồn bị thổi phồng bởi cách đặt nhãn 24 giờ.

## 6. Hạn chế
- Một sự kiện; OOF của UST chỉ phủ 7 ngày trước onset (168 giờ).
- 4 luật là đa so sánh; mức tròn không chỉnh, nhưng tôi đã xem dữ liệu trước (xem khai báo).
- Pool B chọn theo quy mô; chưa kiểm còn pool UST nào khác.
- Giá USD của UST trong pool là ước tính (virtual price 3pool).
- Không dùng để kết luận RQ1/RQ2.
