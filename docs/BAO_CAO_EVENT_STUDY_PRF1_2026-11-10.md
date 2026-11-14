# Báo cáo post-hoc: Event study Terra/SVB/USDe và Bảng phụ lục P/R/F1 (2026-11-10; sửa 2026-11-13)

> **ĐÍNH CHÍNH 13/11:** (1) Dải F1 của Zhou & Yang đã đối chiếu với bảng 2–13 trong PDF: khớp. (2) Dòng Lee et al. ghi trước đây "0.5–0.86, nhãn 23–26% dương, SMOTE" là chưa chính xác: F1 trong Bảng 5 của bài là 0,25–0,857 (RF/XGBoost 0,571–0,857); nhãn 23,01% (USDT) và 26,44% (BUSD) nhưng USDC 2,19%, DAI 1,92%; SMOTE chỉ áp cho USDC và DAI. (3) Điểm "FPR 1%" ở §2 là điểm vận hành DANH NGHĨA; FPR thực tế đo được trên test khoảng 2–6% (xem `bang_diem_gia_thuyet`, Phụ lục C). Precision/F1 ở bảng §2 là tại ngưỡng đó, và luật có FPR thực tế thấp hơn M2, nên so F1 giữa luật và mô hình học không cùng FPR (chưa tính FPR thực tế ở 5coin). (4) Bản SSRN của Lee et al. ghi "chưa bình duyệt"; Zhou & Yang trích dẫn bài này là Pacific-Basin Finance Journal 90, 102640 (2025); chưa tự kiểm tại tạp chí.

Phân tích post-hoc trên OOF đã lưu của run1; không train lại, không chỉnh. Mục đích: (i) nhìn vào ba sự kiện mốc để biết mô hình cảnh báo thực tế ra sao, (ii) có bảng P/R/F1 cùng đơn vị với Zhou & Yang và Lee et al.

File gốc trên PC: `E:\BlockChains\depegguard-ml\docs\BAO_CAO_EVENT_STUDY_PRF1_2026-11-10.md`. Số liệu: `research/post_hoc_tables/out/event_study.csv`, `prf1_table.csv`.

## 1. Event study — tóm tắt
Ba sự kiện đều nằm trong LOEO test fold tương ứng; cửa sổ nhìn lại tối đa 24h.
- **Terra (UST, 2022-05-09):** cả M2 và luật cảnh báo chạm trần 24h, bắt đúng cả 24/24 hàng dương. Trên 7 ngày trước, M2 có 53/144 cảnh báo giả ở FPR 1% (luật 21/144). M2 nhạy hơn nhưng nhiễu hơn. Trên coin khác, M2 không cảnh báo giả ở FPR 1%; ở FPR 5% có 49/504.
- **SVB (USDC, 2023-03-11):** M2 và luật cùng lead 4h, không hơn nhau. 7 ngày trước gần như im lặng. M2 có cảnh báo giả ở coin khác (3–10), luật không có. Lead ngắn phản ánh đúng SVB diễn ra rất nhanh.
- **USDe-Binance (2025-10-10):** Ở down 24h, không ai cảnh báo trước. Ở down 6h, chỉ M2 ở FPR 5% cảnh báo 5h trước. Luật trượt hoàn toàn. Sự kiện đột ngột, không có pha "lệch nhẹ" trước đó.

**Tổng kết:** không có bằng chứng M2 cảnh báo sớm hơn luật một cách ổn định qua ba sự kiện. Rủi ro cảnh báo giả toàn hệ thống ở FPR 5% cao (49 ca trên các coin khác, trước Terra).

## 2. Bảng P/R/F1 — chính (phạm vi 5coin, "FPR 1%" danh nghĩa)
**down, 24h** (n_pos 144, prev 0.016)

| Model | precision | recall | F1 | lift |
|---|---|---|---|---|
| M0_dir_down | 0.251 | 0.444 | **0.321** | 16.24 |
| M0          | 0.125 | 0.368 | 0.187 |  8.09 |
| M1          | 0.084 | 0.104 | 0.093 |  5.45 |
| M2          | 0.134 | 0.479 | 0.210 |  8.69 |
| M2p         | 0.175 | 0.493 | 0.258 | 11.32 |

Mô hình học chưa vượt luật ở điểm vận hành này. M2p gần nhất, vẫn thấp hơn. (Lưu ý đính chính (3): chưa cùng FPR thực tế.)

**down, 6h** (n_pos 36): M0_dir F1 0.173, M2 0.106, M2p 0.088.
**down, 1h** (n_pos 6): cả ba F1 ~0.04.
**up, 24h** (n_pos 71): M0_dir 0.029, M2 0.004, M2p 0.012. Lên peg khó học.
**up, 6h / 1h:** F1 ~ 0.02 / 0.004.

Phạm vi "all" (có LUSD/FRAX) không nên dùng làm số chính vì artifact.

## 3. So mốc với bài báo (đối chiếu với PDF 13/11)
| Nguồn | F1 (dải) | Giao thức |
|---|---|---|
| Zhou & Yang — stable→Type1 | 0.215–0.236 | dữ liệu ngày; 5 chia ngẫu nhiên cấp tệp; tham số chọn trên chính các lần chia đó |
| Zhou & Yang — Type1→Type2 | 0.055–0.118 | như trên; chuyển trạng thái hiếm |
| Zhou & Yang — Type1→stable | 0.278–0.369 | như trên; hồi phục, không phải cảnh báo sớm |
| StableEval Arena (logistic Macro-F1) | 0.402 | 507 ca, 3 ca sustained (chưa đối chiếu lại nguồn trong lượt 13/11) |
| **Dự án — 5coin, down 24h, "FPR 1%"** | **M0_dir 0.321, M2p 0.258, M2 0.210** | LOEO, θ đóng băng trên val; FPR thực tế khác danh nghĩa |
| Lee et al. (SSRN 4700764) | **0.25–0.857** (RF/XGBoost 0.571–0.857) | chia ngẫu nhiên phân tầng theo nhãn, nhãn dương USDT 23%, BUSD 26%, USDC 2,2%, DAI 1,9%; SMOTE chỉ USDC và DAI; dự báo trước một ngày |

**Đọc:**
- Cùng bậc độ lớn với Zhou & Yang (0.21–0.32 vs 0.06–0.37). Không xếp hạng được: nhãn, đơn vị, cách chia và FPR khác nhau.
- Không đối chiếu được với Lee et al.: nhãn, dữ liệu và cách chia khác; split ablation của dự án cho thấy chỉ đổi cách chia cũng đưa PR-AUC từ 0.4 lên 0.99 trên cùng dữ liệu.

## 4. Điều được và không được nói
**Được:** "F1 của dự án ở ô chính cùng bậc độ lớn với Zhou & Yang (sự kiện hiếm), và không so được trực tiếp với Lee et al. do nhãn và giao thức khác."
**Không được:** "mô hình của em dự báo được depeg" (M2 chưa vượt luật ở ô chính), "cảnh báo sớm hơn luật" (event study bác bỏ), "tốt hơn hai bài báo", "Lee et al. rò rỉ".

## 5. Hạn chế
- Event study trên 3 ca, không có bootstrap. Lead time chạm trần 24h ở Terra.
- M0_dir hơn M2 ở hầu hết ô 5coin; không giấu.
- Up 24h: M2 F1 0.004, mô hình không học được tín hiệu lệch trên peg; ghi rõ.
- "FPR 1%" danh nghĩa, FPR thực tế 2–6% (`all`); chưa tính ở 5coin.
- Một seed chia; chưa có người rà độc lập ngoài Claude.
