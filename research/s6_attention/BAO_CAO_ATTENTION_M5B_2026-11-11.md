# Báo cáo R4: attention của GAT (M5b) quanh Terra và SVB — 2026-11-11

Nhãn: **post-hoc, mô tả; attention ≠ nhân quả**. Quy tắc đọc viết trước khi chạy: `plan_attention_m5b_2026-11-11`. Script v2: `research/s6_attention/run_attention_m5b.py`; kết quả `research/s6_attention/out/` (`attention.csv`, `repro.csv`, `repro_by_fold.csv`). Chạy trên PC của run1. Claude tự rà soát (chưa độc lập).

## 0. Kết luận ngắn
1. **Không có bằng chứng GAT dồn chú ý vào láng giềng khi căng thẳng.** Ở cả hai sự kiện, hiệu alpha (sự kiện − nền) trên mọi cạnh trọng tâm nằm trong −0,014…−0,024: dưới ngưỡng 0,05 đã đặt trước và cùng dấu âm. Theo quy tắc: "không có thay đổi nhất quán".
2. **Attention gần như đều.** Ở nền yên tĩnh, alpha giữa DAI/USDC/USDT là 0,331–0,335 (≈ 1/3 = đều giữa ba nút). Mô hình gần như không phân biệt láng giềng ngay cả lúc yên tĩnh. Điều này phù hợp với M5b là mô hình yếu (PR-AUC thấp, ồn seed ≈ 0,1) và không cho thêm bằng chứng nào về lan truyền.
3. **UST cô lập** trong đồ thị run1 (0 cạnh): alpha từ/đến UST bằng 0 (tự chú ý = 1,0). Terra **không** thể cho attention từ UST sang USDT; chỉ đọc được DAI/USDC → USDT.
4. Tác động lên bảng điểm: **H3.4 không đổi** (GNN tĩnh: CHƯA ỦNG HỘ), thêm một bằng chứng mô tả.

## 1. Kiểm tái lập (cổng)
- Lần chạy v1 (tự lặp vòng huấn luyện từng fold) **không đạt** cổng: Terra Spearman 0,529, script dừng, không có số nào được đọc. Nguyên nhân chính xác chưa xác định; v1 đã bị thay.
- **v2** gọi đúng đường ống R1 (`EX.run_feature_set`, mọi fold, seed gốc), giữ mô hình đã train để đo attention. Kết quả cổng: **9.446 hàng khớp, 0 hàng lệch khóa, max|Δ score| = 0,0** (ngưỡng 1e-9), Spearman = 1,0 ở cả 8 fold (loeo_c22…c29). **ĐẠT.**
- Mô hình đo attention chính là mô hình tái lập run1 từng hàng.

## 2. Kết quả (ô `R_n1_1pct_down_24h`, tầng cuối, trung bình head; alpha = trọng số chú ý trung bình khi cả hai nút cùng hiện diện)
Cửa sổ sự kiện: |event_ts − onset| ≤ 72h. Nền: phần còn lại của test fold. Terra: 541 hàng sự kiện / 876 nền. SVB: 385 / 594.
| Sự kiện | dst ← src | alpha sự kiện | alpha nền | hiệu |
|---|---|---|---|---|
| SVB | DAI ← USDC (cạnh trọng tâm) | 0,3121 | 0,3305 | −0,0184 |
| SVB | DAI ← USDT | 0,3117 | 0,3348 | −0,0231 |
| SVB | USDT ← USDC | 0,3124 | 0,3305 | −0,0181 |
| SVB | USDC ← DAI | 0,3205 | 0,3347 | −0,0142 |
| Terra | USDT ← DAI (cạnh trọng tâm) | 0,3091 | 0,3333 | −0,0242 |
| Terra | USDT ← USDC (cạnh trọng tâm) | 0,3091 | 0,3333 | −0,0242 |
| Terra | DAI ← USDC | 0,3096 | 0,3333 | −0,0237 |
| Terra | mọi cạnh liên quan UST | 0,0000 | 0,0000 | 0,0000 |
Bảng đầy đủ (mọi cặp) ở `attention.csv`; không chọn cạnh.
Các cạnh liên quan FRAX/LUSD có alpha ở cửa sổ sự kiện (0,16–0,48) nhưng **không có alpha nền** (NaN): trong các hàng nền của fold test không có hàng nào mà FRAX/LUSD cùng hiện diện với nút kia, nên không tính được hiệu. Không diễn giải các cặp này.

## 3. Đọc kết quả
- **Theo quy tắc đặt trước:** hiệu < 0,05 và cùng dấu âm ở hai sự kiện → không có dồn chú ý. Cần cả hai sự kiện cùng tăng ≥ 0,05 trên cạnh có cơ sở kinh tế mới được nói ngược lại; điều đó không xảy ra.
- **Vì sao alpha sự kiện thấp hơn nền một chút:** khả năng cao là hiệu ứng thành phần: ở cửa sổ sự kiện có thêm FRAX/LUSD cùng hiện diện (cặp nào có chúng chỉ có alpha ở sự kiện), nên attention chia cho nhiều nút hơn. Đây là suy luận từ cấu trúc bảng, **chưa kiểm** bằng thí nghiệm riêng; không dùng làm kết luận.
- Ngoại lệ dương duy nhất (+0,025, SVB, USDT tự chú ý) là đường chéo (tự chú ý), không phải cạnh giữa hai coin.

## 4. Được nói / không được nói
**Được nói:** "Trong M5b run1, attention gần đều giữa DAI/USDC/USDT (≈ 1/3) ở cả lúc yên tĩnh và quanh Terra/SVB; không thấy mô hình dồn chú ý vào láng giềng khi căng thẳng (hiệu −0,014…−0,024, dưới ngưỡng 0,05). UST cô lập nên không đo được attention từ UST."
**Không được nói:** "GAT hiểu được lan truyền", "USDC truyền sang DAI" (từ alpha), "attention thấp nghĩa là không có lan truyền", dùng attention làm bằng chứng cho H3.1–H3.4; "kết quả bền" (1 seed, 2 sự kiện, mô hình yếu).

## 5. Giới hạn
1 seed (run1), 2 sự kiện, một ô (down 24h), mô hình M5b yếu (R1: M5b − M5x −0,215 ở down 24h, 6/6 seed NEGATIVE). Attention chỉ là chẩn đoán của chính mô hình này; không thể suy ra cơ chế thị trường.
