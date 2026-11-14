# XỬ LÝ KẾT QUẢ RÀ SOÁT T10 (V7) — 2026-11-13

Đối tượng: `RA_SOAT_T10_2026-11-13.md` (36 điểm + 3 câu hỏi). Kết quả: **33 điểm áp dụng nguyên văn, 3 điểm áp dụng có sửa** vì dẫn sai nguồn. Bản chốt: `BANG_DIEM_GIA_THUYET_2026-11-13_FINAL.md`.
Mọi con số T10 nêu đều được tôi mở tệp gốc trên PC kiểm lại trước khi đưa vào bản chốt; không chép số nào chỉ dựa trên lời của bản rà soát.

## 1. Ba điểm KHÔNG áp dụng nguyên văn (T10 dẫn sai nguồn)

**Điểm 12 — "cảnh báo giả/tháng: đã có 7,1/tháng·coin cho M0/M1; đọc lại ô walk-forward của M2 từ S7".**
Sai hai chỗ. (i) Con số 7,1 nằm trong `bao_cao_m0_m1_aggregate_2026-11-04`, mà báo cáo đó mở đầu bằng "**mọi số liệu dưới đây đến từ dữ liệu GIẢ. Chưa đọc XY thật, chưa train**". Đưa nó vào bảng điểm là biến một số của dữ liệu giả thành kết quả nghiên cứu. (ii) S7 có chạy walk-forward thật cho M0 và M2 ở cả 6 ô, nhưng `sets.csv` của S7 **không có cột** `fa_rows_per_month_coin_fpr1` và S7 **không lưu OOF**, nên không trích hay tính lại được nếu không chạy lại pipeline — việc đã đóng.
**Đã làm:** T10 đúng ở chỗ "không tính được dưới LOEO" là cách nói sai về phương pháp. Phụ lục C3 viết lại: chỉ số này thuộc về walk-forward theo SPEC §7.2; dưới LOEO rỗng là đúng thiết kế; walk-forward đã chạy nhưng pipeline không ghi chỉ số ra nên **không có số trên dữ liệu thật**; đây là phần duy nhất của bảng RQ2-E4 không hoàn thành. Số thay thế có thật: cảnh báo giả trong 7 ngày trước onset (Terra: M2 53/144, luật 21/144).

**Điểm 1 — nguồn của lệnh cấm "không được nói M2 tốt hơn M4b".**
T10 dẫn `bao_cao_fusion_logo_ladder_config_2026-11-05`, nhưng báo cáo đó cũng **chạy toàn bộ trên dữ liệu giả**. Kết luận của T10 vẫn đúng, nhưng phải đứng trên số thật, nên tôi lấy thẳng từ `S4_fusion/comparisons.csv` của run1: M4b − M2 = **−0,1350 [−0,2355; +0,0060]** (down 24h) và **−0,1401 [−0,2534; +0,0108]** (down 6h), verdict **NO_EVIDENCE**, |Δ| < MDE 0,142.
**Đã làm:** bỏ "(ngược ở down)", ghi số thật và verdict thật vào ô bằng chứng của H2.4.

**Điểm 31 — "`bao_cao_tin_hieu_pool_ust` và `bao_cao_qa_pool_curve_ust` không tồn tại".**
Hai báo cáo này **có tồn tại** trong project (`claude/bao_cao_tin_hieu_pool_ust_2026-11-11.md`, `claude/bao_cao_qa_pool_curve_ust_2026-11-11.md`); chúng chỉ chưa được sao vào `docs/` trên PC, mà phiên T10 chỉ nhìn thấy `docs/`.
**Đã làm:** giữ nguyên hai nguồn này ở H1.2 và ghi thêm đường dẫn số gốc `research/pool_signal/out/`. Hai tệp sẽ được sao vào `docs/` trước khi đóng băng.

## 2. Ba chỗ T10 ghi lệch số (đã sửa theo tệp gốc)
1. **Ô up 1h có 10 cụm** theo `S1_baselines/sets.csv`, không phải 14 (14 là số trong bảng M2 vs M0_dir). Đây là **một ca bất đồng số cụm nữa**, đã gộp vào ghi chú số cụm ở đầu bảng cùng với ca `all` up 24h (25 / 29 / 61).
2. **"Trên universe đầy đủ FPR ≈ 1%"** chỉ đúng với cách chia ngẫu nhiên (0,98–1,03%); cách chia khối là 1,8–3,5%; và **LOEO không có dòng universe đầy đủ nào** (test của nó chỉ là vùng sự kiện). Vì vậy với giao thức chính, 2–6% vẫn là con số duy nhất tồn tại. Phụ lục C1 ghi đúng như vậy thay vì câu gọn của T10.
3. **Lee et al.**: tôi dựng lại cỡ mẫu từ accuracy và specificity và ra **≈ 167–171 hàng** (hai đường suy cho 161,7 và 165,7 hàng âm), nên bản chốt ghi khoảng chứ không ghi một con số. Phần quan trọng — **4 ca dương cho USDC và cho DAI** — khớp với T10 và đã đưa vào.

## 3. Các điểm áp dụng nguyên văn (33)
**Đổi nhãn kết luận:** H1.3 và H1.4 từ CHƯA ỦNG HỘ xuống **KHÔNG ĐỦ LỰC** (1–3 cụm); H2.4 xuống **KHÔNG ĐỦ LỰC** (5coin chưa chạy); H1.1 **tách hai vế** (sổ lệnh L2 và CEX–DEX: KHÔNG KIỂM ĐƯỢC; nhóm A: CHƯA ỦNG HỘ); H1.4 thêm vế **FRAX: KHÔNG KIỂM ĐƯỢC**; H2.2 bỏ nhãn ngoài thang "ỦNG HỘ MỘT PHẦN", đổi thành **CHƯA ỦNG HỘ ở phạm vi chính** + vế "mạnh nhất trong các mô hình học" hạ xuống **MÔ TẢ ở `all`**; H3.1 bỏ nhãn đôi, giữ **MÔ TẢ**; H3.4 đưa **"5coin KHÔNG ĐỦ LỰC"** vào ô kết luận.
**Sửa câu nói quá:** bỏ "(ngược ở down)" ở H2.4; H2.5 ghi rõ căn cứ là **quy tắc đăng ký riêng của split ablation ở `all`**, không phải thang 5 mức, kèm "5coin INSUFFICIENT_POWER, một seed khối/ngẫu nhiên"; H1.2 bỏ phép so độ lớn hoán vị giữa ô 6h và 24h; H1.1 và H1.2 gắn nhãn "dấu hiệu" cho mọi số `all`; Phụ lục C1 thu hẹp câu "không giữ được FPR đích" về đúng tập chấm matchedU.
**Thêm số bất lợi đã bỏ sót:** F1 của luật 0,48 ở split ablation; F1 ô chính 5coin (luật 0,321 cao nhất); precision 0,129–0,259 của Zhou & Yang; H3.3 **không đạt quy tắc đặt trước** (nền 16,8% so với ngưỡng < 10%), w_pool sát sàn trước SVB, đỉnh Terra 3,612 thấp hơn p95 nền 3,791, "tăng đồng thời, không dẫn trước"; H3.4 nêu thẳng Δ ≈ +0,020 ở up 6h.
**Thêm giải thích và khai báo:** ô 1h (đã chạy, 6–15 hàng dương, M2 thấp hơn luật ở down 1h, và **việc 1h không trả lời được là một kết quả**); H3.1 khai báo bảng 5coin chạy thêm sau khi thấy số; định nghĩa dấu Δ của LOGO; định nghĩa CONTRIBUTES; **hai định nghĩa "đủ lực"** (quy tắc dự án so với cổng MDE của pipeline); "10/11" và "11/11" là **ngày tháng**, không phải tỷ lệ; lý do 3% không kiểm được (down 3 cụm; up không có hàng dương nào ở 5coin); sửa câu "không có phép chạy mới" ở đầu tài liệu.
**Bổ sung bảng:** Phụ lục A thêm 3 hàng up 6h và nhấn cột FULL; Phụ lục B sửa chỗ tự cấm quy đổi rồi quy đổi (ghi 15/16, 14/16); Phụ lục C1 thêm bảng 5coin đầy đủ từ `prf1_table.csv` (cột `realized_FPR` **có sẵn**, tôi đã ghi sai là "số suy ra"); Phụ lục C2 thêm cột N và số hàng dương; Phụ lục D thêm F1 ô chính, chi tiết Lee et al., precision và cách tinh chỉnh tham số của Zhou & Yang, lý do bỏ dòng StableEval; Tổng kết thêm dòng **lực thống kê là một kết quả** (cần ≈ 55 cụm, có 8).
**Tách mô hình:** "M5x và M0_dir bắt 14–17/24" tách thành M5x 15–17, M0_dir 14, M2 16, M5b 10–17.

## 4. Hai phát hiện mới trong lúc xử lý (không có trong T10)
1. **R5 ở up 6h chạm ngưỡng ý nghĩa thực tiễn của SPEC §9(c)** (PR-AUC +≥ 0,02), và ở **2/6 seed** (M5b_dyn seed 2 và seed 5) khoảng tin cậy 95% còn **loại 0** (+0,021…+0,101 và +0,004…+0,066). Theo tam giác bằng chứng, hai seed đó thỏa cả (a), (b), (c). Chúng bị **cổng MDE của SPEC §8 hạ xuống INSUFFICIENT_POWER** vì 0,060 < MDE 0,103. **[SỬA ở vòng rà soát 2: câu này nói quá. Chỉ M5b_dyn có 2/6 seed CI loại 0 (M5a_dyn 0/6); seed 2 thỏa (a)+(b)+(c), seed 5 (Δ 0,0181 < 0,02) thỏa (a)+(b) còn (c) chưa kiểm được; 0,060 là của seed 2, seed 5 là 0,018; "chạm ngưỡng 0,02" đúng với trung bình 6 seed (0,0198 và 0,0200), còn theo từng seed chỉ 1/6 (M5b_dyn) và 2/6 (M5a_dyn) ≥ 0,02. Bản chốt đã sửa.]** Bản chốt nói thẳng điều này trong ô giới hạn của H3.4 thay vì chỉ ghi nhãn cuối.
2. **Reliability ở 5coin cho thấy dự báo thấp hơn thực tế một cách hệ thống**: xác suất trung bình M2 dự báo ở down 24h là 0,00052 so với tần suất thật 0,01545 (thấp hơn ~30 lần); ở down 6h 0,00016 so với 0,00386. Đây là lời giải thích cụ thể cho BSS ≈ 0 ở phạm vi chính, và là một câu có thể đưa vào chương RQ2 của báo cáo cuối.

## 5. Biểu đồ đã dựng (điểm 27)
`docs/figures/reliability_{down,up}_{5coin,all}.png` — 4 tệp, mỗi tệp 3 bảng con (1h, 6h, 24h) × M1/M2/M2p. Bin **đều số lượng** (10 bin) thay vì đều độ rộng, trục log hai chiều, có đường chéo và đường tần suất nền. Lý do đổi cách chia bin: với tần suất dương 0,0004–0,015, bin đều độ rộng khiến hình bị chi phối bởi vài bin có 1–2 hàng (bản vẽ thử đầu tiên không đọc được). `6_reliability_combined.csv` chỉ có cohort `all` và `dev_notna`, **không có 5coin**, nên bản 5coin được tính trực tiếp từ OOF của run1 — là tính toán dẫn xuất, không phải huấn luyện.

## 6. Trả lời ba câu của T10
**(a)** Bảy câu nói quá đã sửa hết (danh sách ở mục 3). Câu nguy hiểm nhất là H2.5 "ỦNG HỘ" vì nó là kết luận mạnh nhất của cả đề tài: nay ghi rõ nó đứng trên quy tắc đăng ký riêng ở phạm vi `all`, với 5coin không đủ lực và một seed chia.
**(b)** Tám thứ "chưa tính" nay đã có số: FPR thực tế ở 5coin, ô 1h, reliability diagram, F1 ô chính, nguyên nhân lệch FPR, up 6h và cột FULL của Phụ lục A, cỡ mẫu Lee et al. **Riêng cảnh báo giả/tháng thì không**, lý do ở mục 1. Nhận xét của T10 rằng "nhãn đang lệch lên một bậc một cách hệ thống" là đúng, và đã sửa: bản chốt có 4 hàng KHÔNG ĐỦ LỰC, trước đó không có hàng nào.
**(c)** Toàn bộ bảng giới hạn của T10 đã được nhập vào cột "Giới hạn" của từng hàng. H3.2 giữ nguyên vì T10 không kiến nghị gì.

## 7. Việc còn lại trước khi đóng băng
1. Sao `bao_cao_tin_hieu_pool_ust` và `bao_cao_qa_pool_curve_ust` từ project vào `docs/` (điểm 31).
2. Trong `docs/figures/`, hai tệp `reliability_down.png` và `reliability_up.png` là bản vẽ thử **đã bị thay thế**; chưa xóa được vì phiên này không có quyền xóa tệp trên máy. Minh xóa tay, hoặc để lại cũng không sao vì bản dùng chính có hậu tố `_5coin` và `_all`.
3. Đóng băng theo lệnh Git ở mục 8 của tin nhắn kèm bản này.

---

## Vòng rà soát 2 (13/11, tối) — 6 điểm, áp dụng cả 6

Phiên rà soát đọc lại bản chốt FINAL và nêu 6 điểm. Tôi đối chiếu từng điểm với nguồn trước khi sửa: cả 6 đúng.

| # | Mức | Điểm | Cách xử lý | Kiểm với |
|---|---|---|---|---|
| 1 | Cao | H2.3 vẫn dẫn `bao_cao_m3_m5` (chạy trên **dữ liệu giả**, §5 ghi "không dùng để chọn mô hình"); dòng "Trạng thái dữ liệu" chỉ liệt kê 2 báo cáo giả, thực tế có 5 | Bỏ `m3_m5` khỏi nguồn H2.3; số thay bằng S0–S7 §4.6 (TCN −0,308, LSTM −0,215, NEGATIVE; TCN so luật −0,051; LSTM so M0 up 24h +0,367); thêm nửa sau câu nguồn "cấu hình cố định và ít hàng dương có thể là nguyên nhân". Dòng đầu bản chốt liệt kê đủ 5 báo cáo giả | Báo cáo S0–S7 §4.6; `bao_cao_m3_m5` §5; `bao_cao_m2p_don_nguon` (đã thấy "DỮ LIỆU GIẢ"); `m0_m1_aggregate` (đã thấy). `run_pipeline` (§4: "Kết quả trên dữ liệu giả KHÔNG có ý nghĩa nghiên cứu"; đã thấy). `fusion_logo_ladder_config`: lấy theo phiên rà soát, **tôi chưa tự đọc lại đầu tệp đó** |
| 2 | Cao | H3.4: "2/6 seed CI loại 0" chỉ đúng với M5b_dyn; "hai seed thỏa (a)+(b)+(c)" sai với seed 5; "0,060 < 0,103" chỉ của seed 2; "chạm ngưỡng 0,02" là trung bình seed | Viết lại theo từng seed: M5b_dyn seed 2 Δ +0,0596 [+0,0205; +0,1011]; seed 5 Δ +0,0181 [+0,0043; +0,0665] (thỏa (a)+(b), (c) chưa kiểm được); M5a_dyn 0/6 CI loại 0; trung bình 0,0198/0,0200; từng seed ≥ 0,02: 1/6 và 2/6; MDE gate hạ cả hai (0,060 và 0,018 < 0,103) | `research/s6_dyn/out_score_up/compare_by_seed.csv` trên PC, tính lại cả 12 dòng: khớp từng số |
| 3 | Trung | C3: "209 hàng dương, 6 cụm" là số của **down 6h** toàn kỳ, không phải down 24h | Bỏ ngoặc; ghi rằng số riêng của walk-forward không có trên máy, và 244 hàng dương / 8 cụm từ 2021 (down 24h) là của LOEO | S0–S7 §2.2 |
| 4 | Trung | H3.4 thiếu giới hạn D13 áp riêng cho GAT | Thêm vào cột giới hạn của H3.4: kết luận M5b "ỔN ĐỊNH_CÓ_HẠI" có thể phản ánh cấu hình; chỉ nói "dưới cấu hình đã đăng ký" | S0–S7 §7.8, §4.7 |
| 5 | Trung | "Vế sự kiện lạ chỉ chạm được bằng 1 ca (USDe)" không có nguồn | Đổi thành: không có phép kiểm riêng; không ô 5coin nào đủ lực nên không tách được "sự kiện lạ" khỏi "thiếu lực" | Không báo cáo nào được dẫn nói về USDe ở GNN |
| 6 | Thấp | C2: Brier 4 chữ số ở các hàng up khiến BSS không kiểm lại được | Tính lại từ OOF run1 (không huấn luyện), in 6 chữ số: up 24h 5coin Brier 0,001070, nền 0,001020, BSS −0,049; up 6h 5coin Brier 0,000256, nền 0,000256, BSS +0,0009. Cột `all` khớp `calibration.csv` (0,0018244 và 0,0006820) | `data/evaluation/train_v2/run1/S1_baselines/*/oof/M2.parquet` |

**Một lỗi của chính tôi trong vòng 1, nay đã sửa:** điểm 1 của mục "Phát hiện mới" ở trên (R5 up 6h chạm ngưỡng) tôi viết quá tay; xem dòng [SỬA] ngay tại đó.

**Bài học về quy trình:** vòng 1 tôi đã loại `m0_m1_aggregate` và `fusion_logo_ladder_config` khỏi nguồn nhưng không quét toàn bộ `docs/` tìm báo cáo dữ liệu giả; vòng 2 chỉ ra còn 3 tệp. Từ nay: trước khi dẫn một báo cáo, đọc dòng "Trạng thái" ở đầu tệp.
