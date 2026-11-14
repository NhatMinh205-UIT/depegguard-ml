# PLAN R4 — Attention của GAT (M5b) ở Terra và SVB (mô tả, post-hoc) — viết 2026-11-11, TRƯỚC khi chạy

Nhãn: **post-hoc, mô tả; chú ý (attention) ≠ nhân quả** (SPEC §12.6). Không đổi mô hình, cấu hình, seed run1. Ngoài `train_v2/`. Thư mục `research/s6_attention/`. Chạy trên PC của run1 (GPU), cần kiểm tái lập.

## Câu hỏi
H3.4 và RQ3-E5: khi sự kiện lan truyền xảy ra, GAT có "chú ý" nhiều hơn tới láng giềng có cạnh (USDC→DAI; DAI/USDC/USDT qua 3pool/Aave) so với lúc yên tĩnh hay không. Đây chỉ là chẩn đoán của mô hình M5b run1, mà M5b là mô hình yếu (PR-AUC down 24h ≈ 0,11, kém M2): cần đọc rất thận trọng.

## Thiết kế
- Ô: `R_n1_1pct_down_24h` (ô chính). Fold: `loeo_c24` (Terra) và `loeo_c26` (SVB). Huấn luyện lại M5b CHỈ ở hai fold này, giữ nguyên seed `20261103 + k` (k = vị trí fold trong danh sách fold như `run_folds`), cùng cfg, cùng ngữ cảnh. **[Bị thay bởi ADDENDUM bên dưới: v2 huấn luyện mọi fold theo đường ống R1.]**
- Kiểm tái lập (cổng): điểm thô của model mới trên test của fold phải cùng thứ hạng với OOF run1 `M5b.parquet` (Spearman ≥ 0,999999; Platt đơn điệu). Không đạt → dừng, không báo cáo. **[v2: so OOF đã hiệu chỉnh từng hàng, xem ADDENDUM.]**
- Chẩn đoán: `GATModel.mean_attention(X)` (tầng cuối, trung bình các head) trên hai nhóm hàng test của fold: (i) **cửa sổ sự kiện** |event_ts − onset chính| ≤ 72h (SVB: USDC 2023-03-11 01:00; Terra: UST 2022-05-09 14:00); (ii) **nền yên tĩnh** của cùng fold: phần còn lại của test, > 72h cách onset.
- Báo bảng (dst, src, alpha_event, alpha_quiet, hiệu). Cạnh trọng tâm: SVB dst=DAI src=USDC; Terra dst=USDT src ∈ {DAI, USDC}. UST cô lập (0 cạnh trong đồ thị run1), nên Terra **không** thể cho attention từ UST: ghi thẳng.

## Quy tắc đọc (đặt trước)
- Hiệu alpha (sự kiện − nền) < 0,05 hoặc đổi dấu giữa hai sự kiện → "không có thay đổi nhất quán".
- Chỉ khi cả hai sự kiện cùng tăng ≥ 0,05 trên cạnh có cơ sở kinh tế mới ghi "mô hình dồn chú ý vào láng giềng khi căng thẳng", kèm "không phải bằng chứng nhân quả, mô hình yếu, 2 sự kiện, 1 seed".
- Không chọn cạnh đẹp nhất: in toàn bộ bảng.

## Được nói / không được nói
Được: số alpha, so sánh sự kiện/nền, cảnh báo giới hạn. Không được: "USDC truyền sang DAI", "GAT hiểu được lan truyền", dùng attention làm bằng chứng cho H3.1–H3.4.

## Chạy
`python research\s6_attention\run_attention_m5b.py` (≈ 1–2 phút, 2 lần fit; v2: vài phút, mọi fold). Đầu ra: `research/s6_attention/out/attention.csv`, `repro.csv`, `repro_by_fold.csv`.

---
# ADDENDUM R4 (11/11 22:20) — lần chạy đầu KHÔNG ĐẠT cổng tái lập, đã viết lại script (v2)
Lần chạy v1 trên PC: Terra (loeo_c24, seed_k = 2): spearman với OOF run1 = 0,529, `ok = False` → script dừng đúng thiết kế, **không có số attention nào được đọc**. Nguyên nhân chính xác chưa xác định: v1 tự lặp vòng huấn luyện từng fold và so điểm thô với điểm đã hiệu chỉnh của run1, trong khi R1 (tái lập 0,0) gọi thẳng `EX.run_feature_set`. Tôi không khẳng định nguyên nhân là gì.
**v2:** gọi đúng đường ống R1 (mọi fold, seed gốc `SEED+k`), chỉ bọc factory (`Capture`) để giữ các mô hình đã train; cổng: OOF đã hiệu chỉnh khớp run1 từng hàng, max|Δ| ≤ 1e-9, không hàng lệch khóa. Đạt mới đọc attention ở loeo_c24/loeo_c26. Quy tắc đọc không đổi (hiệu alpha < 0,05 hoặc đổi dấu = không nhất quán).
**Nếu v2 cũng không đạt:** dừng R4, ghi "attention không thực hiện được: M5b không tái lập khi huấn luyện lại một phần/qua đường này", giữ H3.4 như hiện tại. Không nới cổng cho đến khi pass.

---
# PLAN R3 (kèm theo) — SHAP/permutation M2 ở ô down 6h
Nhãn: post-hoc, mô tả, giải thích chứ không chọn lại mô hình. Dùng nguyên `run_explain.run_cell` của S8 (TreeSHAP LightGBM, permutation theo khối 24h, n_perm 10), chỉ đổi ô thành `R_n1_1pct_down_6h`; bỏ M1 mặc định. Kiểm tái lập M2 với OOF run1 do `run_cell` tự làm: không "REPRODUCED" thì dừng, không báo cáo.
Câu hỏi: nhóm/đặc trưng nào M2 dùng nhiều nhất ở down 6h, có giống ô 24h không; có còn dấu hiệu "thiếu dữ liệu = nhận diện coin" (NaN→dương) và dấu thời kỳ (E_macro SHAP cao, permutation ≈ 0) như ô 24h không.
Quy tắc đọc (đặt trước): chỉ nói "nhóm X quan trọng" khi permutation giảm PR-AUC > 0 nhất quán qua fold (không chỉ SHAP); SHAP cao mà permutation ≈ 0 = dấu thời kỳ/nhận diện, không phải tín hiệu. Không so trực tiếp độ lớn giữa hai ô.
Chạy: `python research\explain_s8\run_explain_down6h.py` (thời gian chưa đo; ô 24h có M1 mất ≈ 2,9 giờ, bỏ M1 nhanh hơn).
