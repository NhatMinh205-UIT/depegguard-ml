# -*- coding: utf-8 -*-
"""
allowlist_decisions.py — quyết định cho các mục `needs_decision` của allowlist nháp (2026-11-04).

Minh giao quyền quyết cho Claude (04/11/2026). Mỗi quyết định kèm lý do và nguồn trong Project; Minh/Codex có thể
đảo trước khi ký GOLD. Quyết định chỉ dựa trên SCHEMA và tài liệu đã QA, không dựa trên metric (không đọc dữ liệu thật).
Tên cột ở đây là tên trong XY v4.10 thật; script `make_allowlist_draft.py --final` áp chúng.
"""
RESOLUTIONS = {
    # A_dev_signed / A_dev_abs: chính sách model_feature_policy của builder (XY v4.2, đã QA) đặt BẢN CŨ vào PRIMARY.
    # Bản _v5 (tính từ giá V5) chỉ chênh bản cũ ~1e-4 ở 11.908 dòng, tức nhỏ hơn ngưỡng nhãn (1e-2) hai bậc, và mở rộng
    # cohort 7.166 dòng. Lợi ích nhỏ, còn lệch chính sách đã kiểm -> giữ bản cũ cho mô hình ML; _v5 là độ nhạy tiền đăng ký.
    # (Quyết định lúc đầu chọn _v5; đảo lại sau khi đối chiếu manifest XY v4.2 trên laptop, 2026-11-04.)
    "version:A_dev_signed": dict(keep=["A_dev_signed", "A_dev_signed_missing"], drop="rest",
                                 why="theo model_feature_policy XY v4.2 (primary); _v5 chỉ là độ nhạy"),
    "version:A_dev_abs": dict(keep=["A_dev_abs", "A_dev_abs_missing"], drop="rest",
                              why="theo model_feature_policy XY v4.2 (primary); _v5 chỉ là độ nhạy"),
    # Cột tuổi/độ cũ: giữ khi bản thân độ cũ là tín hiệu giao thức đã được QA ghi nhận; loại khi chỉ là nhịp thu thập/đồng hồ.
    #  - D_oracle_age_min: oracle là "tín hiệu nhịp chậm", p0_b2 independent verification: "keep age as an explicit feature".
    #  - D_reserve_age_days_*: số ngày từ lần attestation công bố; feature đã có trong model_feature_policy (NEEDS_SCALING).
    #  - Còn lại (C_*_obs_age_h, C_maker_age_h, C_frax_tcr_stale_h, A_cexdex_age_h, E_fred_age_*): độ trễ thu thập / hàm của
    #    giờ trong ngày (FRED hàng ngày => tuổi là hàm xác định của đồng hồ), không mang thông tin kinh tế, và là lối tắt
    #    "nhận ra giai đoạn dữ liệu" làm sai lệch so sánh nguồn ở RQ2.
    "staleness": dict(keep=["D_oracle_age_min", "D_reserve_age_days_continuity", "D_reserve_age_days_strict"], drop="rest",
                      why="chỉ giữ độ cũ có ý nghĩa giao thức (oracle, attestation); loại độ trễ thu thập/hàm của đồng hồ"),
}
