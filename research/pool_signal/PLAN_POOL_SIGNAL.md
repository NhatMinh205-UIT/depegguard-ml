# PLAN — Kiểm tín hiệu pool Curve UST-3CRV (pool B) tại sự kiện Terra (đăng ký trước khi chạy), 2026-11-11

## 1. Mục đích
Quyết định có đáng đầu tư thêm vào dữ liệu pool (phương án A) hay không, bằng một phép kiểm rẻ, không huấn luyện: luật đơn giản trên pool B có cho tín hiệu sớm hơn và ít cảnh báo giả hơn so với M0_dir và M2 (đã có trong run1) ở sự kiện Terra không.
Đây **chỉ là mô tả, một sự kiện**. Kết quả "GO" nghĩa là "đáng làm tiếp", không phải kết luận khoa học.

## 2. Khai báo trung thực
Trước khi viết kế hoạch này tôi đã xem dữ liệu pool B quanh Terra (giá và thị phần UST từ 07/05 đến 09/05) và biết pool thoáng xuống dưới 0,99 vào 07/05 23:00. Vì vậy phép kiểm không hoàn toàn mù. Giảm thiểu: chỉ dùng mức tròn, không chỉnh; báo cáo mọi luật; không bỏ luật nào sau khi thấy số.

## 3. Luật (đặt trước, 4 luật, không chỉnh)
Tín hiệu theo giờ từ `curve_pool_hourly.csv` (UST_3CRV_B), giờ UTC, trạng thái pool tại giờ đó:
- P995: `p0_usd_proxy < 0.995`
- P990: `p0_usd_proxy < 0.99`
- S60: `share0 > 0.60`
- S70: `share0 > 0.70`
(p0_usd_proxy = giá UST ước tính theo USD; share0 = thị phần UST trong pool.)

## 4. So sánh
Sự kiện: onset UST 2022-05-09 14:00 (nhãn 1% down của XY), fold `loeo_c24`. So với OOF đã lưu của run1: M0_dir (S0_rule) và M2 (S1_baselines), ô down 24h và down 6h, ngưỡng FPR 1% (`theta`) và FPR 5% (`theta5`).
Cùng tập hàng cho mọi luật: các giờ của coin UST trong OOF (7 ngày trước onset).
Chỉ số (cùng định nghĩa cho 4 luật pool và 4 chuỗi mô hình):
1. `n_pos_detected`: số hàng dương (24 hoặc 6 giờ trước onset) có cảnh báo.
2. `lead_episode_h`: nếu có cảnh báo tại giờ onset−1h, lấy onset trừ giờ bắt đầu của chuỗi giờ cảnh báo liên tục chứa giờ đó. Không có cảnh báo tại onset−1h: ghi `không có`.
3. `fa_hours`: số giờ cảnh báo trong các hàng y=0 của UST (cửa sổ 7 ngày trước onset, không gồm hàng dương); mẫu số là số hàng y=0.
4. Riêng luật pool: bối cảnh "giai đoạn yên" 2021-12-01 đến 2022-05-06 23:00: số giờ cảnh báo, số đợt cảnh báo (chuỗi liên tục), đợt dài nhất. Không dùng cho quy tắc GO.

## 5. Quy tắc quyết định (đặt trước)
Ô chính để quyết định: down 24h, FPR 1% (mô hình) vs luật pool.
- **GO** nếu có ít nhất một luật pool thỏa CẢ HAI:
  (i) có `lead_episode_h` và `lead_episode_h(pool) ≥ max(lead_episode_h của M0_dir, của M2) + 6` giờ;
  (ii) `fa_hours(pool) ≤ fa_hours(M0_dir, FPR 1%)` trong cùng cửa sổ.
- **HỖN HỢP** nếu chỉ thỏa một trong hai.
- **KHÔNG_GO** nếu không luật nào thỏa (i) hay (ii): dữ liệu pool không thêm tín hiệu sớm so với dữ liệu hiện có ở sự kiện này. Pool vẫn dùng làm bằng chứng mô tả và để ghi hạn chế.
Không chọn luật tốt nhất để tuyên bố thắng; 4 luật là đa so sánh. Nếu chỉ một luật trong 4 thỏa thì ghi "một trong bốn".

## 6. Điều được và không được nói
- Được nói: số liệu của từng luật tại Terra; GO/HỖN HỢP/KHÔNG_GO theo quy tắc trên.
- Không được nói: pool "dự báo" depeg (một sự kiện); luật pool "tốt hơn" mô hình học máy (so sánh một sự kiện, không có CI); dùng cho kết luận RQ1/RQ2 (không qua pipeline LOEO).
- Giá USD của UST trong pool là ước tính (virtual price 3pool); chưa so giá XY từng giờ.

## 7. Hạn chế
- Một sự kiện (một cụm); OOF của UST chỉ phủ 7 ngày trước onset (168 giờ), nên không đo cảnh báo giả của mô hình ngoài cửa sổ đó.
- Pool B được chọn là pool chính vì quy mô (TVL ước lượng median khoảng 858 triệu USD, pool A khoảng 35 triệu); chưa kiểm còn pool UST nào khác.
- Mô hình dùng ngưỡng FPR chọn trên validation; luật pool dùng mức tròn nên không cùng tiêu chuẩn FPR.
