# -*- coding: utf-8 -*-
"""
allowlist_rules.py — phân loại cột của XY v4.10 theo QUY TẮC TƯỜNG MINH để dựng allowlist NHÁP.

Chỉ đọc schema (tên cột + kiểu), không đọc dữ liệu. Quy tắc áp theo thứ tự, quy tắc đầu khớp thì dừng.
Kết quả luôn là status "DRAFT_NEEDS_DECISION" khi còn điểm chưa chắc; FINAL do Minh duyệt và Codex kiểm.

Điểm chưa chắc KHÔNG được tự quyết ở đây mà đưa vào `needs_decision`:
  - cặp phiên bản (X và X_v2 / X_v5): chưa biết builder muốn dùng bản nào (builder có cờ `in_allowlist`
    trong build_manifest.json, nằm trên laptop; chưa đối chiếu).
  - cột tuổi/độ cũ (…_age_…, …_stale_h): có thể là tín hiệu thật, cũng có thể là nhịp lấy mẫu của nguồn.
"""
from __future__ import annotations

import re
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import paths

CANDIDATE_PREFIXES = ("A_", "B_", "B3_", "C_", "D_", "E_")

# subgroup theo tiền tố (khớp dài nhất trước)
SUBGROUPS = [
    ("A_cexdex", "A:cexdex"), ("A_imb", "A:imb"), ("A_", "A:price"),
    ("B_flow", "B:flow"), ("B3_curve", "B:curve3"), ("B_", "B:onchain"),
    ("C_aave", "C:aave"), ("C_maker", "C:maker"), ("C_liq", "C:liquity"), ("C_frax", "C:frax"),
    ("D_reserve", "D:reserve"), ("D_", "D:oracle"),
    ("E_macro", "E:macro"), ("E_fred", "E:fred"), ("E_news", "E:news"),
]

QUALITY_BOOL_RX = re.compile(
    r"(_implausible$|_source_quality_flag$|_vintage_verified$|_avail_hour_assumed$|_window_complete_|_window_full_|_events_complete$)"
)
AGE_RX = re.compile(r"(_age_h$|_age_min$|_age_days|_obs_age_h$|_stale_h$|^E_fred_age_)")
VERSION_RX = re.compile(r"^(?P<stem>.+?)(?P<ver>_v2|_v5)$")
MODEL_SAFE = "_model_safe"
# E_news_last_h là "số giờ kể từ bài báo gần nhất" (ý nghĩa tin tức), khác với tuổi của quan sát nguồn
AGE_EXEMPT = {"E_news_last_h"}


# Cột đã bị chính sách model_feature_policy (2026-10-25, claude/xy_1h_candidate_v1_2026-10-25.md, verification PASS)
# loại khỏi mô hình vì "nổ" (chia std≈0, max 1.8e5–2.9e8) hoặc đã bị bản khác thay. Kế thừa nguyên vào v4.10.
POLICY_EXCLUDED = {
    "A_dev_roll_signed_zscore_1h": "chính sách 2026-10-25: z-score 1h nổ tới 2.88e8 (std≈0); dùng bản 6h",
    "A_dev_roll_abs_zscore_1h": "chính sách 2026-10-25: z-score 1h nổ tới 2.88e8 (std≈0); dùng bản 6h",
    "B_curve_delta_balance_1h": "chính sách 2026-10-25: bản tuyệt đối thang thô, đã bị bản _rel_model_safe thay",
    "B_supply_chg_zscore_30d": "chính sách 2026-10-25: z-score cũ nổ (58–70 hàng |z|>1000); bản _v2 thay",
}


def subgroup(col: str) -> str:
    for pre, g in SUBGROUPS:
        if col.startswith(pre):
            return g
    return "?"


def classify(schema: pa.Schema) -> dict[str, Any]:
    names = [n for n in schema.names if n.startswith(CANDIDATE_PREFIXES)]
    typ = {n: schema.field(n).type for n in names}
    features: list[str] = []
    flags: list[str] = []
    excluded: dict[str, str] = {}
    needs: list[dict] = []

    def exclude(c, why):
        excluded[c] = why

    # 1) loại cứng theo dtype / tên / SPEC
    rest = []
    for c in names:
        t = typ[c]
        if c in paths.EXCLUDED_FROM_MODEL:
            exclude(c, "SPEC §1: bar hiện tại, available_time > prediction_time")
        elif c in POLICY_EXCLUDED:
            exclude(c, POLICY_EXCLUDED[c])
        elif pa.types.is_timestamp(t):
            exclude(c, "mốc thời gian (available_time/obs_ts), không phải feature")
        elif pa.types.is_string(t) or pa.types.is_large_string(t):
            exclude(c, "chuỗi/phân loại (reason/status/basis); chỉ dùng chẩn đoán")
        elif pa.types.is_boolean(t) and c.endswith("_missing"):
            flags.append(c)
        elif QUALITY_BOOL_RX.search(c) and not c.endswith("_missing"):  # mọi dtype (vd. C_liq_events_complete là double)
            exclude(c, "cờ chất lượng/provenance; có thể thay thế cho thời kỳ dữ liệu (lối tắt), chỉ dùng chẩn đoán")
        else:
            rest.append(c)

    # 2) bản raw bị thay bởi _model_safe (tên do builder đặt)
    sset = set(rest)
    for c in list(rest):
        if c + MODEL_SAFE in sset:
            exclude(c, f"thay bởi {c + MODEL_SAFE} (bản model_safe của builder)")
            rest.remove(c)

    # 3) cặp phiên bản _v2/_v5 chưa rõ dùng bản nào => cần quyết
    sset = set(rest)
    pairs = []
    for c in list(rest):
        m = VERSION_RX.match(c)
        if m and m.group("stem") in sset:
            pairs.append([m.group("stem"), c])
    for stem, v in pairs:
        needs.append({"id": f"version:{stem}", "columns": [stem, v],
                      "question": "Hai phiên bản của cùng một feature; dùng bản nào (hoặc cả hai)? Đối chiếu in_allowlist trong build_manifest.json."})
        rest.remove(stem); rest.remove(v)

    # 3b) cờ `_missing` của các cột đang chờ quyết cũng chờ quyết (không để cờ mồ côi)
    for pair_stem, v in pairs:
        extra = [f for f in flags if f in (pair_stem + "_missing", v + "_missing")]
        if extra:
            needs[[n["id"] for n in needs].index(f"version:{pair_stem}")]["columns"] += extra
            for f in extra:
                flags.remove(f)

    # 4) cột tuổi/độ cũ chưa quyết => loại tạm, nêu rõ
    age_cols = [c for c in rest if AGE_RX.search(c) and c not in AGE_EXEMPT]
    if age_cols:
        needs.append({"id": "staleness", "columns": age_cols,
                      "question": "Cột tuổi/độ cũ của nguồn: đưa vào mô hình hay không? Mặc định bản nháp loại (nhịp lấy mẫu có thể là lối tắt)."})
        for c in age_cols:
            exclude(c, "tuổi/độ cũ của nguồn (chờ quyết: xem needs_decision 'staleness')")
            rest.remove(c)

    # 5) cờ `_missing` của cột đã bị loại thì cũng loại (không để cờ mồ côi)
    for f in list(flags):
        stem = f[: -len("_missing")]
        if stem in excluded:
            exclude(f, f"cờ thiếu của cột đã loại ({stem})")
            flags.remove(f)

    features = sorted(rest)
    flags = sorted(flags)
    group_of = {c: subgroup(c) for c in features + flags}
    return dict(features=features, missing_flags=flags, excluded=dict(sorted(excluded.items())),
                needs_decision=needs, group_of=group_of)


def build_draft(parquet_path) -> dict:
    pf = pq.ParquetFile(parquet_path)
    r = classify(pf.schema_arrow)
    r.update(
        status="DRAFT_NEEDS_DECISION" if r["needs_decision"] else "DRAFT_READY_FOR_REVIEW",
        xy_sha256_expected=paths.XY_V4_10_SHA256,
        n_candidate_columns=sum(1 for n in pf.schema_arrow.names if n.startswith(CANDIDATE_PREFIXES)),
        rules="train_v2/common/allowlist_rules.py",
        note="NHÁP. Chưa đối chiếu in_allowlist của builder; Minh duyệt + Codex kiểm rồi đổi status thành FINAL.",
    )
    return r


def apply_resolutions(draft: dict, resolutions: dict[str, dict]) -> dict:
    """Áp quyết định cho từng mục `needs_decision` -> allowlist FINAL.

    resolutions[id] = {"keep": [cột...], "drop": [cột...] | "rest", "why": "..."}.
    Kiểm: mọi mục phải có quyết định; keep/drop chỉ chứa cột thuộc mục đó; không bỏ sót cột nào.
    Cờ `_missing` đi theo cột: giữ nếu cột giữ, loại nếu cột loại.
    """
    need = {n["id"]: n for n in draft["needs_decision"]}
    if set(resolutions) != set(need):
        raise ValueError(f"Quyết định không khớp: thiếu {sorted(set(need) - set(resolutions))}, thừa {sorted(set(resolutions) - set(need))}")
    feats, flags = set(draft["features"]), set(draft["missing_flags"])
    excluded = dict(draft["excluded"])
    log = []
    for nid, n in need.items():
        r = resolutions[nid]
        cols = set(n["columns"])
        keep = set(r["keep"])
        drop = cols - keep if r["drop"] == "rest" else set(r["drop"])
        if not (keep <= cols and drop <= cols) or keep & drop or (keep | drop) != cols:
            raise ValueError(f"Quyết định cho {nid} không phủ đúng các cột của mục: {sorted(cols ^ (keep | drop))}")
        for c in sorted(keep):
            excluded.pop(c, None)
            (flags if c.endswith("_missing") else feats).add(c)
        for c in sorted(drop):
            feats.discard(c); flags.discard(c)
            excluded[c] = f"quyết định {nid}: {r['why']}"
        log.append(dict(id=nid, keep=sorted(keep), drop=sorted(drop), why=r["why"]))
    out = dict(draft)
    out.update(
        features=sorted(feats),
        missing_flags=sorted(flags),
        excluded=dict(sorted(excluded.items())),
        needs_decision=[],
        resolved=log,
        group_of={c: subgroup(c) for c in sorted(feats | flags)},
    )
    if (feats | flags) & set(excluded) or (feats | flags) & set(paths.EXCLUDED_FROM_MODEL):
        raise ValueError("Sau khi áp quyết định vẫn có cột vừa giữ vừa loại")
    return out


def check_against_policy(final: dict, policy: dict) -> list[str]:
    """Đối chiếu allowlist với model_feature_policy của builder (primary/extended/needs_scaling phải CÓ,
    excluded phải KHÔNG; cexdex primary/optional phải CÓ, now_* phải KHÔNG). Trả về danh sách vi phạm."""
    feats = set(final["features"])
    bad = []
    for tier in ("features_model_primary", "features_extended_optional", "features_needs_scaling"):
        bad += [f"{tier}: thiếu {c}" for c in policy.get(tier, []) if c not in feats]
    bad += [f"features_excluded_model: lại có {c}" for c in policy.get("features_excluded_model", []) if c in feats]
    ct = policy.get("cexdex_tiers", {})
    for tier in ("primary", "optional"):
        bad += [f"cexdex {tier}: thiếu {c}" for c in ct.get(tier, []) if c not in feats]
    bad += [f"cexdex {tier}: lại có {c}" for tier in ("diagnostics", "needs_timing_review") for c in ct.get(tier, []) if c in feats]
    return bad
