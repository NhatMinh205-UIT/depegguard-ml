# SPEC r2 — Addendum quyết định, 2026-11-04

**Trạng thái:** chốt TRƯỚC khi chạy bất kỳ mô hình nào trên dữ liệu thật, theo ủy quyền của Minh (04/11/2026). Minh có thể đảo trước khi ký GOLD; Codex kiểm cùng FINAL SPEC. Addendum **bổ sung** chỗ SPEC r2 chưa nói và **sửa một dòng** (D3, ghi rõ). SPEC r2 (`bd29d2c0…`) giữ nguyên.

## Số liệu nền (mô tả cấu trúc dữ liệu, không phải kết quả mô hình)
Ô `R_n1_1pct_down`, XY v4.10, hàng đủ điều kiện (`main_eligible`, `elig_*`, y ≠ −1, không `ev_state`):

| | Phạm vi (a) toàn bộ | Phạm vi (b) từ 2021 (chính, SPEC §14) |
|---|---|---|
| Onset | 42 | 16 |
| Cụm sự kiện theo coin (72h) | 36 | 14 |
| Cụm hệ thống xuyên coin (72h) | 30 | **8** |
| Hàng dương 1h / 6h / 24h | 37 / 209 / 803 | **14 / 70 / 244** |

Cụm hệ thống từ 2021: Terra 05/2022 (FRAX, LUSD, USDT, UST), SVB 03/2023 (DAI, FRAX, LUSD, USDC), và 6 cụm một coin (LUSD ×4, USDT 11/2022, USDe 10/2025). Cụm dài nhất 68–69 giờ: không bị nối chuỗi. **LUSD chiếm 8 trên 16 onset** (một nửa), và LUSD là coin có nhóm A mỏng (12–16% phủ) và tin tức thưa (không quá 20% số giờ). Trong phạm vi (a), 22 trong 36 sự kiện là USDT 2017–2019, chỉ có nhóm A.

## D1 — Đơn vị LOEO: cụm hệ thống xuyên coin
Mỗi fold = một cụm hệ thống 72h; test = mọi coin trong `[onset đầu − 7 ngày, onset cuối + 7 ngày]`; train loại cùng khoảng đó cộng purge 24h + embargo 24h.
- Lý do: chọn đơn vị theo sự kiện của từng coin chỉ khác ở Terra và SVB (14 fold thành 8), tức đúng hai khủng hoảng mà RQ2 và RQ3 dựa vào; tách ra thì hàng cùng ngày của các coin còn lại nằm ở train, là rò rỉ lây lan.
- Báo cáo chính dùng phạm vi (b): **8 fold**, tức "leave-one-crisis-out". Phạm vi (a) có 30 fold nhưng phần lớn là USDT chỉ-nhóm-A, báo cáo phụ.
- Giới hạn phải ghi: 4 trong 8 fold chỉ là LUSD.

## D2 — Validation
- LOEO, LOSO: khối 30 ngày chọn ngẫu nhiên (seed = `SEED` + số thứ tự fold) tới khoảng 20% hàng của phần train; **phân tầng**: nếu train còn ≥ 4 cụm dương mà khối ngẫu nhiên không trúng cụm nào thì thêm các khối chứa một cụm (chọn theo seed). Không phân tầng thì ước lượng khoảng 1/5 số fold có validation không có hàng dương.
- Walk-forward: 90 ngày cuối trước test.
- Cách dùng validation, để giảm phụ thuộc vào ít hàng dương:
  1. `θ_alert` (FPR ≤ 1%) chỉ cần hàng âm của validation.
  2. Hiệu chỉnh: mặc định Platt. Isotonic chỉ khi validation có ≥ 3 cụm và ≥ 30 hàng dương; không có cụm dương nào thì không hiệu chỉnh và ghi cờ.
  3. Mô hình cây (LightGBM/XGBoost): số cây cố định ghi trong `train_v2_config.json` (tiền đăng ký), không early stopping trên validation. Mô hình sâu: early stopping bằng validation loss, patience cố định.
- Mỗi fold ghi `n_pos_val`, `n_ev_val`, `val_has_pos` trong `fold.meta`.

## D3 — Fold ít hàng dương (SỬA SPEC §13, dòng cuối)
SPEC r2: "fold dưới 10 dương: báo `INSUFFICIENT_POS`, bỏ fold khỏi aggregate." Thay bằng:
1. Vẫn đánh dấu `INSUFFICIENT_POS` (dưới 10 hàng dương ở test) và vẫn trả về fold.
2. **Kết quả chính = dự đoán out-of-fold gộp từ mọi fold + cluster bootstrap 1.000 lần theo cụm.** Bảng per-fold chỉ để minh họa; fold bị đánh dấu vẫn nằm trong OOF gộp, không bỏ sự kiện.
3. `θ_alert` của mỗi fold fit trên validation của fold đó, đóng băng, rồi mới gộp. Recall@FPR 1% là tổng theo sự kiện tại θ của từng fold. PR-AUC gộp phải kèm ghi chú "điểm số giữa các fold chưa chắc cùng thang".
4. Báo cáo kèm **số sự kiện (cụm)** cạnh số hàng dương. Đơn vị hàng đánh giá sai bằng chứng: ở 24h một sự kiện đã cho khoảng 17 hàng và vượt ngưỡng 10; ở 1h cả 8 fold đều dưới 10.
5. Hệ quả cần nói thẳng: ô 1h chỉ có 14 hàng dương từ 14 sự kiện; mặc định kết luận `INSUFFICIENT_POWER` (vẫn báo ước lượng và khoảng tin cậy, không tuyên bố hơn kém).

## D4 — Walk-forward
Test 90 ngày liên tiếp (SPEC); train mở rộng, tối thiểu 365 ngày (giả định của addendum); bước 90 ngày, không chồng.
- Phạm vi (b): khoảng 18 cửa sổ, nhưng chỉ 6 cụm rơi vào vùng test (05/2022, 11/2022, 03/2023, 09/2023, 11/2024, 10/2025); hai cụm 2021 chỉ nằm ở train; mô hình dự báo Terra được huấn luyện trên 2 cụm.
- Vai trò: **mô tả độ ổn định theo thời gian và gánh nặng cảnh báo** (cảnh báo giả mỗi tháng tính được cả cửa sổ không có sự kiện). Không dùng để kết luận hơn kém.
- `Delta_PR_AUC(walk-forward → LOEO)` (SPEC §6) chỉ tính trên tập hàng chung của hai cách chia (dùng lại `build_event_common_support.py`) và gắn nhãn `WEAK_EVIDENCE`.

## D5 — LOSO
Test = một coin; hàng dương của train cùng cụm hệ thống với sự kiện test bị loại; hàng âm cùng thời điểm của coin khác vẫn ở train. Từ 2021: DAI, USDC, UST, USDe mỗi coin 1 onset (fold 1 sự kiện), FRAX 2, USDT 2, LUSD 8. Kết luận "tổng quát hóa sang coin lạ" là `WEAK_EVIDENCE`; báo cáo riêng LUSD và phần còn lại.

## D6 — Phân tích LUSD (tiền đăng ký, vì LUSD chiếm một nửa sự kiện)
Mọi bảng chính của phạm vi (b) có thêm một dòng "bỏ các cụm chỉ-LUSD" để người đọc thấy kết quả phụ thuộc LUSD đến đâu. Đây là phân tích độ nhạy, không phải cơ sở chọn mô hình.

## Hiện thực
`train_v2/common/folds.py` (D1, D2, D3-1, D4, D5) và `validate_folds`; test trong `train_v2/common/tests/test_folds.py`. D3-2..5 và D6 là việc của `metrics/` (hàm gộp OOF + bootstrap, bảng).
