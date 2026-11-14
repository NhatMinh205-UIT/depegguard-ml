# PLAN P4 — Cơ chế lan truyền (mô tả, KHÔNG train) — viết 2026-11-11, TRƯỚC khi chạy

Nhãn: **post-hoc, mô tả**. Không train, không sửa `train_v2/`, không đổi run1. Thư mục: `research/contagion_mechanism/`. Mục đích: trả lời H3.1–H3.3 của thầy ở mức mô tả, có đối chứng nền, và nói rõ giới hạn (2 sự kiện lan truyền).

## Dữ liệu
XY v4.10 (`data/xy_1h_candidate_v4_10_news_v1_2.parquet`), cột `coin`, `event_ts`, `ev_onset_R_n1_{0.5,1}pct_{down,up}`, `A_dev_signed`, `B_curve_imbal_3pool`, `B_flow_imb_6h`, `B_flow_imb_24h`, `C_maker_usdc_share`. Phạm vi thời gian: từ 2021-01-01. Cạnh lấy từ `train_v2.graph.edges.EDGES` (run1, không có cạnh UST).
Độ phủ biết trước: `C_maker_usdc_share` chỉ có ở DAI; `B_curve_imbal_3pool`, `B_flow_*` chỉ có ở DAI, USDC, USDT (UST, USDe, FRAX, LUSD: 0%).

## (a) Đồng onset theo cặp: cặp có cạnh vs không cạnh
- Đơn vị: onset (hàng `ev_onset_*`=True) của từng coin, nhãn 1% và 0,5%, hướng down (chính) và up (phụ).
- Cặp có thứ tự (i→j): có onset của j trong (t_i, t_i+72h]. Đếm theo lớp cặp: CÓ CẠNH (DAI–USDC, DAI–USDT, USDC–USDT, USDe–{DAI,USDC,USDT}, LUSD/FRAX–{DAI,USDC,USDT}) vs KHÔNG CẠNH (còn lại, gồm mọi cặp có UST).
- Đối chứng nền: dịch vòng chuỗi onset của coin j một lượng ngẫu nhiên ≥ 7 ngày (2000 lần, seed 20261111), tính lại số cặp đồng onset; báo kỳ vọng và tỉ lệ lần giả lập ≥ số thật. Một cụm sự kiện (cùng ngày) đếm một lần theo (i, j, ngày).
- Quy tắc đọc (đặt trước): chỉ ghi "phù hợp" nếu số thật > p95 của giả lập. Mọi trường hợp ghi kèm số cụm thật. Không rút ra nhân quả. Kỳ vọng biết trước: số cặp đồng onset rất ít (Terra, SVB) nên p-value thô, chỉ để mô tả.

## (b) C_maker_usdc_share trước SVB (DAI)
- In chuỗi giờ −14 ngày … +3 ngày quanh onset USDC (2023-03-11 01:00 UTC), mức tại −72h, −24h, −1h, và phân vị so với toàn lịch sử DAI từ 2021.
- Quy tắc đọc: nếu cột cập nhật theo ngày thì nói rõ (nên chỉ có vài điểm); "mức cao bất thường" chỉ khi phân vị ≥ 95 ở −24h. Không suy ra tín hiệu dự báo từ 1 sự kiện.

## (c) B_curve_imbal_3pool, B_flow_imb_6h/24h quanh SVB và Terra
- Coin: DAI, USDC, USDT. Cửa sổ −72h … +72h quanh onset coin chính (SVB: USDC 2023-03-11 01:00; Terra: UST 2022-05-09 14:00, dùng cho DAI/USDC/USDT).
- Z-điểm: trung bình và độ lệch chuẩn trượt 720 giờ trước, dịch 1 giờ (chỉ dữ liệu quá khứ, tối thiểu 168 quan sát). "Kích hoạt" = |z| ≥ 3 liên tiếp ≥ 2 giờ.
- Báo: giờ kích hoạt đầu tiên so với onset chính (âm = trước), và tỉ lệ nền: phần trăm cửa sổ 144 giờ của cùng coin, cùng cột, từ 2021, không chứa onset nào (bất kỳ coin, ±7 ngày), có ít nhất 1 kích hoạt.
- Quy tắc đọc: "đáng chú ý" chỉ khi cửa sổ sự kiện có kích hoạt VÀ tỉ lệ nền < 10%. Nếu tỉ lệ nền ≥ 10% thì kích hoạt không phân biệt được với thường ngày. Không có UST/USDe/FRAX/LUSD trong phần này (không có cột).

## Đầu ra
`out/` CSV + `REPORT.md`; báo cáo project `bao_cao_co_che_lan_truyen_2026-11-11`. Sau đó cập nhật bảng điểm H3.1–H3.3.
## Được nói / không được nói (đặt trước)
Được: thứ tự thời gian, độ trễ, mức bất thường so với nền, tất cả kèm số sự kiện. Không được: "A truyền sang B", "tín hiệu dự báo lan truyền" từ 2 sự kiện, dùng p-value giả lập như kiểm định chính thức.
