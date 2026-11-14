# KẾ HOẠCH THỰC HIỆN CUỐI — phần ML của Bài tập 10 (DepegGuard)
Ngày lập: 2026-11-11. Hạn báo cáo ≈ 01/12/2026. Người dùng: Minh. Người soạn: Claude.
Dùng làm "hợp đồng" giữa Minh và Claude: việc gì ngoài kế hoạch phải ghi rõ là ngoài kế hoạch và gắn nhãn post-hoc.

## 1. Mục tiêu duy nhất
Có **bằng chứng rõ cho từng giả thuyết RQ1/RQ2/RQ3 của đề**, mỗi kết luận truy được về một tệp kết quả, một quy tắc đăng ký trước và một giới hạn. Không tối đa hóa con số đẹp. Câu trả lời "đã kiểm, chưa có bằng chứng" là một kết quả hợp lệ nếu kiểm đủ chặt.

## 2. Luật chơi (không đổi cho tới khi nộp)
1. **Run1 là kết quả chính, đóng băng** (hash mã `faa404cf…`). Mọi chạy thêm là post-hoc/thăm dò, ngoài `train_v2/`, có nhãn, báo cạnh run1.
2. **Viết quy tắc trước, chạy sau.** Không đổi quy tắc sau khi thấy số. Nếu đã xem dữ liệu trước khi viết quy tắc thì khai báo.
3. **Liệt kê đủ mọi ô**, kể cả ô INSUFFICIENT_POWER. Không chọn ô đẹp nhất.
4. **Thang phát biểu:** chỉ nói "A đóng góp / graph giúp" khi verdict CONTRIBUTES ở ô **đủ lực** (≥30 hàng dương và ≥5 cụm dương) và vượt mức ồn nền. Còn lại: "không có bằng chứng", "không đủ lực để kết luận", hoặc "mô tả".
5. **Cấm nói:** "mô hình dự báo depeg tốt"; "cảnh báo giả cực thấp"; "đanh thép"; dùng chia ngẫu nhiên theo hàng làm bằng chứng; gọi một sự kiện là bằng chứng thống kê; nói pool/graph "giúp" khi chỉ có Terra.
6. **Đóng băng thí nghiệm: 24/11.** Sau đó chỉ viết báo cáo, sửa lỗi, và phụ lục có nhãn.
7. Mọi bước chạy phải kiểm tái lập hoặc đối chứng trước khi tin số (bài học: không tin "đã xong" mà chưa kiểm tệp thật).

## 3. Bản đồ bằng chứng: mỗi RQ cần gì, hiện có gì, còn thiếu gì
| RQ / thí nghiệm của đề | Bằng chứng hiện có (nguồn) | Còn thiếu | Việc |
|---|---|---|---|
| RQ1-E1 đơn nguồn | S2 run1 | — | dùng nguyên |
| RQ1-E2 ablation nhóm nguồn | S3 (`all`) + LOGO 5coin (đã chạy, tái lập 24/24) | **báo cáo LOGO 5coin chưa viết** | T3 |
| RQ1-E3 SHAP/permutation | S8 explain (báo cáo 08/11) | SHAP ô down 6h (tùy chọn) | T9 |
| RQ1-E4 theo loại stablecoin | per_type run1; `all` có artifact LUSD/FRAX | nói rõ artifact | T6 |
| RQ2-E1…E4 baseline, Early/Late fusion, calibration | S1, S4 run1 | — | dùng nguyên |
| RQ2-E5 LOEO + LOSO + walk-forward | S7 run1 | — | dùng nguyên |
| Độ nhạy ngưỡng × độ dài (SPEC §7A, 27 ô) | ngưỡng: đã làm (BỀN chỉ ở 0,5%; 3% không kiểm được). **Độ dài chưa làm** | quyết định chạy hay khai báo không chạy | T7 |
| RQ3-E1 baseline độc lập, RQ3-E2 GraphSAGE/GAT | S6 run1 | S6 có cạnh UST (đang chuẩn bị) | T1, T2 |
| RQ3-E3 sự kiện lan truyền | bảng lan truyền (Terra→USDT, SVB→DAI) | thêm cột M5a_ust | T2 |
| RQ3-E5 giải thích (attention) | **chưa có** | OOF không lưu trọng số | T8 (tùy chọn) |
| Chặt chẽ chung | event study PRF1, split-ablation, độ nhạy ngưỡng | bảng điểm giả thuyết | T5 |

## 4. Danh sách việc (đánh số, có đầu ra, có người làm)
| ID | Việc | Người | Đầu ra | Hạn |
|---|---|---|---|---|
| T1 | Chạy S6 có cạnh UST: `run_s6_ust_edges.py --cells R_n1_1pct_down_24h,R_n1_1pct_down_6h --control`, sau đó 4 ô còn lại | **Minh** (PC) | `research/s6_ust_edges/out/` (OOF + META.json) | 2 ô: 12/11; đủ 6 ô: 14/11 |
| T2 | Viết + chạy script chấm điểm theo PLAN_S6_UST_EDGES §4 (C1 lead USDT Terra; C2 compare_oof 3 phạm vi all/5coin/4conn gồm cả S6 cũ chấm lại; C3 ồn nền + trôi dạt) | Claude | báo cáo `bao_cao_s6_canh_ust` | 2 ngày sau T1 |
| T3 | Viết báo cáo LOGO 5coin (không chạy gì thêm) | Claude | `bao_cao_logo_5coin` | 12/11 |
| T4 | **Cổng go/no-go phương án A (17/11):** chốt đóng dữ liệu pool ở mức cạnh đồ thị; **không XY v4.11**. Quy tắc: chỉ mở lại nếu T2 cho CONTRIBUTES đủ lực VÀ vượt ồn nền; khi đó vẫn chỉ ghi "hướng mở rộng", không dựng XY mới trước hạn | Minh + Claude | một dòng quyết định trong memory và báo cáo | 17/11 |
| T5 | Bảng điểm giả thuyết RQ1–RQ3: mỗi giả thuyết một hàng: kết luận (đúng thang §2.4), ô/tệp bằng chứng, độ lực, giới hạn | Claude | `bang_diem_gia_thuyet` | 20/11 |
| T6 | Sửa phát biểu lỗi thời trong `chuan_bi_hop_nhom_train_v2` ("up 24h vững" phải khớp báo cáo độ nhạy ngưỡng); ghi artifact LUSD/FRAX ở mọi bảng `all` | Claude | doc cập nhật | 14/11 |
| T7 | Độ nhạy độ dài sự kiện (§7A): Claude đọc SPEC §7A, ước chi phí và báo; Minh chọn: chạy hai ô chính hoặc khai báo "không chạy, lý do X" | Claude → Minh | quyết định | 13/11 |
| T8 | Attention M5b (RQ3-E5): chỉ diagnostic, chỉ fold Terra/SVB; cần huấn luyện lại vì OOF không lưu trọng số. Làm sau T2 và chỉ nếu còn thời gian; nếu không, khai báo là giới hạn | Minh chạy / Claude viết | phụ lục | quyết định 20/11 |
| T9 | SHAP ô down 6h (`--skip-m1`), tùy chọn | Minh chạy | hình + 1 đoạn | sau 20/11, nếu còn thời gian |
| T10 | **Rà soát độc lập các kết luận** (phiên mới, ngữ cảnh sạch, chỉ nhận bảng điểm + tệp kết quả, nhiệm vụ: tìm chỗ nói quá) | Claude (phiên khác) | danh sách lỗi → sửa | 21–23/11 |
| T11 | **Đóng băng 24/11.** Viết báo cáo: 25–30/11. Nộp ≈ 01/12 | Minh + Claude | báo cáo | 24/11; 01/12 |

## 5. Việc ngoài code (Minh)
- Hỏi giảng viên: (a) kết quả "đã kiểm, chưa có bằng chứng ủng hộ" có được chấm là hoàn thành giả thuyết không; (b) RQ3 chấm theo mô hình đồ thị hay chấp nhận mô tả sự kiện.
- Phối hợp khối Smart Contract: "hybrid M0_dir + M2" mới chỉ là giả thuyết thiết kế, không phải kết quả đã kiểm.
- Thu hồi 2 khóa Alchemy đã lộ.
- Xóa tệp tạm: `D:\BlockChains\_claude_tmp_schema_v4_10.json`, `_claude_tmp_policy_v4_2.json`, tệp giữ chỗ `docs\BAO_CAO_POST_HOC_TRAIN_V2_2026-11-07.md`, và `research\threshold_sensitivity\out_synthetic*`.

## 6. Cách đọc kết quả T2 (đã đặt trước, trích PLAN)
- "Cạnh UST giúp" chỉ khi: CONTRIBUTES ở ô đủ lực (`all` hoặc `5coin`) VÀ chênh lệch vượt mức ồn nền (đối chứng cạnh cũ). Lead USDT tăng ở Terra một mình = gợi ý.
- Không khác / không đủ lực → báo "đã nối UST, vẫn không có bằng chứng; sức mạnh giới hạn bởi 2 sự kiện lan truyền (Terra, SVB; cần ≈55 cụm cho ΔAUC≈0,054)".
- Xấu đi → báo thẳng.
Cả ba kết quả đều thỏa Definition of Done của RQ3 (baseline độc lập vs GraphSAGE/GAT cùng fold + phân tích sự kiện).

## 7. Cấu trúc báo cáo (khung)
1. Câu hỏi và giả thuyết của đề → 2. Dữ liệu và nhãn (nêu giới hạn: UST/USDe thiếu pool, GDELT chỉ cửa sổ sự kiện) → 3. Phương pháp (LOEO cụm 72h, purge/embargo, bootstrap theo cụm, MDE, đăng ký trước) → 4. Kết quả RQ1 → RQ2 → RQ3 (mỗi mục: bảng điểm + bằng chứng + giới hạn) → 5. Phát hiện về sức mạnh thống kê (cần ≈55 cụm, có 8) như một **kết quả** → 6. Hạn chế thật (rà soát không độc lập, GOLD ký trước khi kiểm nội dung, LOEO lạc quan so với walk-forward, LOSO ≈ ngẫu nhiên) → 7. Hướng mở rộng (pool UST/USDe, XY v4.11).

## 8. Rủi ro và cách xử
| Rủi ro | Xử lý |
|---|---|
| T1 lỗi PyTorch/GPU hoặc chạy quá lâu | chạy 2 ô down trước; resumable; báo lỗi nguyên văn cho Claude, không tự sửa mã train |
| Mức ồn nền lớn hơn tác dụng cạnh | báo "không phân biệt được với ồn", không diễn giải |
| T2 không đủ lực | kết quả hợp lệ (§6) |
| Hết thời gian | thứ tự cắt: T9 → T8 → T7 (khai báo thay vì chạy). Không cắt T3, T5, T10 |
| Claude tự rà soát thiên lệch | T10 bằng phiên ngữ cảnh sạch; mọi báo cáo ghi "tự rà soát" nếu chưa có người độc lập |
