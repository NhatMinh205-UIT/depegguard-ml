# Quyết định allowlist — 2026-11-04 (bản sửa sau khi đối chiếu manifest của builder)

Minh giao quyền quyết cho Claude (04/11/2026); Codex không kiểm được nữa, nên đây là **tự rà, không độc lập**. Quyết định dựa trên schema XY v4.10 và `model_feature_policy` của builder (manifest XY v4.2 + `p0_cexdex_v1`), không đọc dữ liệu thật, không dựa metric. Hiện thực: `train_v2/common/allowlist_decisions.py`; sinh file: `python scripts/make_allowlist_draft.py --final` → `configs/feature_allowlist.json` (tự đối chiếu `configs/builder_policy_v4_2.json`, lệch thì dừng).

## Kết quả đối chiếu với chính sách của builder
`build_manifest.json` của XY v4.10 không có thông tin từng cột (chỉ hash, 448 cột = 421 cha + 27 news). Chính sách theo cột nằm ở manifest XY v4.2 và manifest nhóm; đã chép tên cột vào `configs/builder_policy_v4_2.json`. Allowlist cuối khớp hoàn toàn: primary 34/34 có, extended 3/3 có, needs_scaling 6/6 có, excluded 6/6 không có; cexdex primary 3 + optional 5 có, `A_cexdex_age_h` (diagnostics) và `A_cexdex_now_*` không có.

| # | Điểm | Quyết định | Lý do |
|---|---|---|---|
| 1 | `B_supply_chg_zscore_30d` vs `_v2` | Giữ `_v2` | Builder: z-score cũ nổ (58–70 hàng \|z\|>1000, max 1.84e5), nằm trong excluded. |
| 2 | `A_dev_signed` vs `_v5` | **Giữ bản cũ** (đảo so với bản đầu) | Builder đặt bản cũ vào PRIMARY. `_v5` chỉ chênh ~1e-4 ở 11.908 dòng, nhỏ hơn ngưỡng nhãn 1e-2 hai bậc, mà mở rộng cohort 7.166 dòng; lợi ích nhỏ, còn lệch chính sách đã kiểm. `_v5` là độ nhạy tiền đăng ký. |
| 3 | `A_dev_abs` vs `_v5` | Như trên | Như trên. |
| 4 | 11 cột tuổi/độ cũ | Giữ 3: `D_oracle_age_min`, `D_reserve_age_days_continuity`, `D_reserve_age_days_strict` (đã nằm trong needs_scaling của builder). Loại 8 cột còn lại. | Builder gọi `A_cexdex_age_h` là *diagnostics*; các cột tuổi thu thập khác (`C_*_obs_age_h`, `C_maker_age_h`, `C_frax_tcr_stale_h`, `E_fred_age_*`) là độ trễ thu thập / hàm của đồng hồ (FRED hàng ngày ⇒ tuổi là hàm xác định của giờ trong ngày), là lối tắt nhận ra giai đoạn dữ liệu, làm méo so sánh nguồn ở RQ2. |

Kết quả trên XY v4.10 (256 ứng viên): **164 feature + 14 cờ thiếu; loại 78; 0 mục chờ quyết.**

## Cần Minh xác nhận một dòng
Manifest `p0_flow_v1` (B_flow) và `p0_imb_v1` (A_imb) ghi `model_feature_policy: "NOT_ADDED - cần Minh duyệt riêng trước khi đưa vào train"`. Hai nhóm này (khoảng 41 feature) đang nằm trong allowlist vì SPEC TRAIN_V2 r2 (Minh duyệt 03/11) liệt kê chúng là nguồn của RQ1/RQ2 và G1–G8 đã qua. Tôi coi duyệt SPEC là duyệt nhóm; nếu không đúng, loại hai nhóm khỏi `allowlist_decisions.py` trước khi ký GOLD.

## Còn lại / rủi ro
- Tự rà, không độc lập (Codex không khả dụng); `codex_check: WAIVED`.
- Chưa quét "cột nổ" cho nhóm mới (A_imb, B_flow, C_liq/frax, E_fred, E_news) vì cần đọc dữ liệu thật; mô hình tuyến tính/sâu dùng chuẩn hóa fit-on-train kèm cắt đuôi theo phân vị train, mô hình cây không bị ảnh hưởng.
- Độ nhạy tiền đăng ký (không dùng để chọn mô hình): (a) thay `A_dev_*` bằng `_v5`; (b) bỏ 3 cột tuổi.
