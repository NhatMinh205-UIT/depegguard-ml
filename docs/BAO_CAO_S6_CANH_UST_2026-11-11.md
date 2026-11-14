# Báo cáo: S6 với cạnh UST (run thăm dò) — 2026-11-11

Nhãn: **post-hoc, THĂM DÒ; run1 giữ nguyên là kết quả chính (SPEC §15).** Người làm: Claude (tự rà soát, chưa có người độc lập).
Quy tắc đặt trước: `research/s6_ust_edges/PLAN_S6_UST_EDGES.md` (+ ADDENDUM, xem mục 7). Mã: `run_s6_ust_edges.py` (train), `score_s6_ust_edges.py` (chấm). Kết quả: `research/s6_ust_edges/out/` và `out_score/` (`C2_ALL.csv`, `C2_CLASSIFICATION.csv`, `c1_*`, `c3_*`, `repro_*`).

## 1. Câu hỏi và thay đổi duy nhất
Run1 để UST cô lập (0 cạnh). Thêm 3 cạnh vô hướng gián tiếp UST–DAI/USDC/USDT (metapool UST-3CRV, nguồn pool B) thì GraphSAGE (M5a) và GAT (M5b) có (i) hơn baseline độc lập M5x, (ii) tạo tín hiệu lan truyền Terra→USDT hay không? Không đổi XY, feature, fold, seed, siêu tham số. Chỉ train lại M5a và M5b (6 ô 1%). Mã `train_v2` giữ hash run1 (script tự kiểm).

## 2. Kiểm soát chất lượng
- UST hết cô lập ở đồ thị chính; vẫn cô lập ở đồ thị direct (đúng D14).
- **Kiểm tái lập: 24/24 cặp khớp** `S6_graph/*/comparisons.csv` của run1 (d_pr_auc sai < 1e-9, verdict giống), 6 ô × 4 cặp.
- **Đối chứng:** M5a cạnh cũ, seed cũ, ô down 24h tái lập OOF run1 **chính xác** (max|Δscore| = 0). Huấn luyện tất định, không có ồn nền do GPU.

## 3. Kết quả C2 — so sánh thống kê (phạm vi `all`, n_boot 1000)
"Đủ lực" = ≥30 hàng dương và ≥5 cụm dương. 4 trong 6 ô đủ lực ở `all` (down 24h, down 6h, up 24h, up 6h); 2 ô 1h không đủ lực.
**Ở `5coin` và `4conn`: 0/6 ô đủ lực cho mọi cặp → không kết luận được gì ở hai phạm vi này.**

Phân loại theo quy tắc đã đăng ký (`all`):
| So sánh | Phân loại |
|---|---|
| M5a_ust vs M5x | KHÔNG_CÓ_BẰNG_CHỨNG |
| M5b_ust vs M5x | CÓ_HẠI |
| M5a_ust vs M5a (cũ) | KHÔNG_CÓ_BẰNG_CHỨNG |
| M5b_ust vs M5b (cũ) | KHÔNG_CÓ_BẰNG_CHỨNG |
| M5a_ust / M5b_ust vs M2 | CÓ_HẠI |
| M5a_ust / M5b_ust vs M0_dir | CÓ_HẠI |
Bản cũ (S6 run1 chấm lại) cho cùng phân loại ở mọi cặp, **trừ M5a vs M5x**: cũ CÓ_HẠI (do ô up 6h NEGATIVE, ΔPR-AUC −0,112), mới KHÔNG_CÓ_BẰNG_CHỨNG (up 6h −0,065, NO_EVIDENCE). Đó là chênh lệch ở một ô, cỡ dao động giữa seed (mục 4); không diễn giải là cạnh UST "sửa" M5a.

ΔPR-AUC mới − cũ ở 4 ô đủ lực: M5a −0,096 / +0,032 / −0,035 / +0,047 (down 24h, down 6h, up 24h, up 6h), M5b +0,041 / +0,036 / +0,024 / −0,001. Dấu lẫn lộn, không ô nào CONTRIBUTES, mọi CI chứa 0 hoặc nằm dưới MDE (0,08–0,14).

## 4. Kết quả C3 — ồn huấn luyện theo seed (ADDENDUM)
PR-AUC điểm, phạm vi `all`, M5a, 3 seed mỗi cấu hình:
| Ô | cạnh cũ (3 seed) | cạnh mới (3 seed) | chênh lệch trung bình | khoảng dao động giữa seed |
|---|---|---|---|---|
| down 24h | 0,312 / 0,229 / 0,248 | 0,216 / 0,203 / 0,254 | −0,039 | 0,083 (cũ), 0,051 (mới) |
| down 6h | 0,107 / 0,201 / 0,072 | 0,139 / 0,190 / 0,111 | +0,020 | 0,129 (cũ), 0,079 (mới) |
**Chênh lệch giữa hai cấu hình nhỏ hơn dao động giữa seed ở cả hai ô** → theo quy tắc ADDENDUM: không phân biệt được với biến thiên huấn luyện. Trôi dạt score cũng vậy: `mean|Δscore|` do thêm cạnh (0,0009 ở down 24h, ngoài Terra) không lớn hơn do đổi seed (0,0018). Ở fold Terra: 0,0139 (đổi cạnh) so với 0,0116 (đổi seed), cùng cỡ.
Trên `5coin`/`4conn`, PR-AUC của M5a dao động còn lớn hơn theo tỉ lệ (vd. down 24h cạnh mới: 0,022 / 0,012 / 0,068).

## 5. Kết quả C1 — lan truyền ở Terra và SVB (mô tả, 1 sự kiện mỗi loại)
Ô down 24h, FPR 1%, lead = giờ cảnh báo đầu tiên trước onset; số hàng dương bắt được trên tổng.
**Terra → USDT** (fold loeo_c24, 24 hàng dương):
| Mô hình | Lead (giờ) | Bắt được |
|---|---|---|
| M0_dir | 14 | 14/24 |
| M2 | 17 | 16/24 |
| M5x | 17 | 15/24 |
| M5b (GAT, cạnh cũ) | 16 | 16/24 |
| M5b_ust (GAT, cạnh mới) | 18 | 17/24 |
| M5a và mọi biến thể (cũ, mới, 2 seed mỗi loại, đối chứng) | không có | **0/24 ở cả 7 cấu hình** |
- Thêm cạnh UST **không** giúp M5a bắt USDT ở Terra. Ở ô down 24h, M5a không bắt được UST lẫn USDT ở Terra dù có cạnh hay không, dù seed nào (M5x bắt UST 24/24).
- GAT đã bắt USDT 16/24 ngay khi UST còn cô lập; +2 giờ/+1 hàng với cạnh mới nằm trong phạm vi không phân biệt được. M5b không có phép đo ồn theo seed, nên không thể gán +2 giờ đó cho cạnh.
- Ô down 6h: M5a_ust bắt USDT 0/6, M5a cũ 1/6, M0_dir/M2/M5x 6/6.
**SVB (USDC→DAI), down 6h.** M5a_ust và M5b_ust cho lead USDC 10 giờ và DAI 12 giờ so với M5a cũ 3 và 3, M0_dir 4 và 3. Nhưng UST **không có dữ liệu năm 2023**, nên cạnh UST không thể mang thông tin vào SVB. Hai seed khác của M5a_ust cho 0/6 và 2/6 (USDC), 0/6 (DAI). Đây là quan sát hậu nghiệm: thay đổi ở SVB là **hiệu ứng nhiễu của việc đổi đồ thị**, và nó lớn cỡ các "cải thiện" muốn quy cho cạnh. Nó là phép đối chứng tự nhiên.

## 6. Kết luận theo quy tắc đã đặt trước (PLAN §5)
**Đã nối UST vào đồ thị, vẫn không có bằng chứng rằng đồ thị giúp.** Không ô đủ lực nào CONTRIBUTES; chênh lệch mới−cũ nằm trong dao động giữa seed; lan truyền Terra→USDT không xuất hiện ở M5a; thay đổi ở SVB (không liên quan UST) cùng cỡ với thay đổi ở Terra.
Phát hiện phụ đáng đưa vào báo cáo: **kết quả mô hình đồ thị là một seed, và PR-AUC giữa các seed ở `all` dao động tới 0,08–0,13.** Run1 chỉ chạy một seed, nên các chênh lệch cỡ ±0,1 so với M5x không nên được diễn giải mạnh. Cụ thể: down 24h M5a (0,20–0,31, cả hai cấu hình cạnh) luôn thấp hơn M5x (0,351); down 6h M5a (0,07–0,20) dao động quanh M5x (0,187).

## 7. Được nói / không được nói
**Được nói:** (a) Thêm cạnh UST không tạo khác biệt phân biệt được với biến thiên huấn luyện ở 4 ô đủ lực; (b) M5a không bắt được lan truyền Terra→USDT dù UST có cạnh; (c) kết quả của mạng đồ thị nhạy với seed; (d) ở `5coin`/`4conn` không ô nào đủ lực, nên không kết luận được.
**Không được nói:** "cạnh UST giúp/hại"; "GAT tốt hơn GraphSAGE ở Terra" (GAT có lead dài hơn nhưng M5b không có đo seed); "đồ thị không có ích nói chung" (chỉ nói: không có bằng chứng ở 2 sự kiện lan truyền, thiếu lực); dùng lead 10–12 giờ ở SVB làm bằng chứng.

## 8. Khai báo và giới hạn
- ADDENDUM (đối chứng theo seed) được thêm **sau** khi thấy đối chứng cạnh cũ tái lập chính xác, **trước** khi thấy PR-AUC hay lead của run mới.
- Chỉ 3 seed mỗi cấu hình và chỉ M5a: khoảng dao động là ước lượng thô; M5b chưa có đo seed.
- Mỗi sự kiện C1 là một lần; không CI. Chỉ Terra và SVB có dữ liệu lan truyền on-chain; cạnh tĩnh nên áp ở mọi fold.
- Quan sát SVB và nhận định "hiệu ứng nhiễu" là diễn giải hậu nghiệm, không nằm trong quy tắc.
- Tự rà soát, chưa độc lập.

## 9. Hệ quả cho kế hoạch
- **Go/no-go phương án A (17/11): đề nghị đóng ở mức cạnh đồ thị, không dựng XY v4.11.** Điều kiện mở lại trong kế hoạch ("CONTRIBUTES đủ lực và vượt ồn") không được thỏa.
- Đề xuất thêm (cần Minh duyệt, viết PLAN trước): **S6 đa seed** (5 seed) cho M5a, M5b, M5x ở cạnh run1, ưu tiên 2 ô down. Đo dao động thật và cho câu trả lời RQ3-E2 ở dạng phân phối thay vì một lần chạy. Chi phí ước lượng khoảng 2,4 phút mỗi mô hình mỗi seed ở ô down (nhiều giờ hơn ở ô up).
