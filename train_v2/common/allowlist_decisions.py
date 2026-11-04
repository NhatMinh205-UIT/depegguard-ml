# -*- coding: utf-8 -*-
"""
allowlist_decisions.py — quyết định cho các mục `needs_decision` của allowlist nháp (2026-11-04).

Minh giao quyền quyết cho Claude (04/11/2026). Mỗi quyết định kèm lý do và nguồn trong Project; Minh/Codex có thể
đảo trước khi ký GOLD. Quyết định chỉ dựa trên SCHEMA và tài liệu đã QA, không dựa trên metric (không đọc dữ liệu thật).
Tên cột ở đây là tên trong XY v4.10 thật; script `make_allowlist_draft.py --final` áp chúng.
"""
RESOLUTIONS = {
    # A_dev_signed / A_dev_abs: bản cũ tính từ giá V4.2 (chỉ CEX), bản _v5 tính từ giá V5 (CEX+DEX) = cùng nguồn giá với nhãn.
    # Nguồn: claude/depegguard_v5_track_xy_v4_2026-10-26.md (11.908 dòng lệch > 1e-4; "A_dev_*_v5 khớp giá V5" PASS).
    # Cái giá: _v5 mở rộng cohort (7.166 dòng main_eligible có _v5 mà bản cũ null) -> ghi số dòng khi báo cáo.
    "version:A_dev_signed": dict(keep=["A_dev_signed_v5", "A_dev_signed_v5_missing"], drop="rest",
                                 why="dùng _v5: cùng nguồn giá với nhãn V5; bản cũ lệch giá ở 11.908 dòng"),
    "version:A_dev_abs": dict(keep=["A_dev_abs_v5", "A_dev_abs_v5_missing"], drop="rest",
                              why="dùng _v5: cùng nguồn giá với nhãn V5; bản cũ lệch giá ở 11.908 dòng"),
    # Cột tuổi/độ cũ: giữ khi bản thân độ cũ là tín hiệu giao thức đã được QA ghi nhận; loại khi chỉ là nhịp thu thập/đồng hồ.
    #  - D_oracle_age_min: oracle là "tín hiệu nhịp chậm", p0_b2 independent verification: "keep age as an explicit feature".
    #  - D_reserve_age_days_*: số ngày từ lần attestation công bố; feature đã có trong model_feature_policy (NEEDS_SCALING).
    #  - Còn lại (C_*_obs_age_h, C_maker_age_h, C_frax_tcr_stale_h, A_cexdex_age_h, E_fred_age_*): độ trễ thu thập / hàm của
    #    giờ trong ngày (FRED hàng ngày => tuổi là hàm xác định của đồng hồ), không mang thông tin kinh tế, và là lối tắt
    #    "nhận ra giai đoạn dữ liệu" làm sai lệch so sánh nguồn ở RQ2.
    "staleness": dict(keep=["D_oracle_age_min", "D_reserve_age_days_continuity", "D_reserve_age_days_strict"], drop="rest",
                      why="chỉ giữ độ cũ có ý nghĩa giao thức (oracle, attestation); loại độ trễ thu thập/hàm của đồng hồ"),
}
