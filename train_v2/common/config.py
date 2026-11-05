# -*- coding: utf-8 -*-
"""
config.py — cấu hình TIỀN ĐĂNG KÝ của TRAIN_V2 (configs/train_v2_config.json) và công cụ chống lệch.

`build_config()` dựng cấu hình TỪ CHÍNH CÁC HẰNG SỐ TRONG CODE (DEFAULT_CFG của từng mô hình, hằng số fold, hằng số aggregate, seed, nhóm…),
nên file JSON không thể "nói một đằng, code chạy một nẻo": test so sánh JSON đã commit với `build_config()` và FAIL nếu lệch
(đổi siêu tham số trong code mà quên tạo lại JSON, hoặc sửa tay JSON). Đổi cấu hình sau khi thấy kết quả bị cấm (SPEC §15).

Quy trình: `python scripts/make_train_v2_config.py --write` (tạo lại) / `--check` (so khớp, thoát mã 1 nếu lệch).
`assert_ready_for_real_run(cfg)` từ chối chạy dữ liệu thật khi còn quyết định mở (open_decisions) — khi còn quyết định chưa APPROVED.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from train_v2.classic import lgbm_model, logit_model, rule_model, xgb_model
from train_v2.common import folds as F
from train_v2.common import groups as G
from train_v2.common import paths
from train_v2.fusion import late_fusion as LF
from train_v2.graph import edges as GE
from train_v2.graph import gnn_models as GM
from train_v2.graph import percoin_xgb as PX
from train_v2.seq import sequence_models as SQ
from train_v2.metrics import aggregate as AG

SCHEMA = "train_v2_config/1"
CONFIG_PATH = paths.REPO / "configs" / "train_v2_config.json"
ALLOWLIST_PATH = paths.REPO / "configs" / "feature_allowlist.json"
POLICY_PATH = paths.REPO / "configs" / "builder_policy_v4_2.json"

# Quyết định đã duyệt / đang chờ. D1–D6: docs/SPEC_DECISIONS_2026-11-04.md. D7–D11: Minh duyệt 2026-11-04. D12: Minh duyệt 2026-11-05. D13–D14: Minh ủy quyền Claude quyết định 2026-11-05 (ghi rõ trong text).
DECISIONS: dict[str, dict[str, str]] = {
    "D1": {"status": "APPROVED", "text": "đơn vị LOEO = cụm hệ thống xuyên coin (72h), test ±7 ngày, purge 24h + embargo 24h"},
    "D2": {"status": "APPROVED", "text": "validation = các khối 30 ngày ngẫu nhiên; số cây cố định, không early stopping; Platt fit trên validation"},
    "D3": {"status": "APPROVED", "text": "fold test < 10 hàng dương = INSUFFICIENT_POS, vẫn giữ trong OOF gộp"},
    "D4": {"status": "APPROVED", "text": "walk-forward chỉ để báo cảnh báo giả/tháng"},
    "D5": {"status": "APPROVED", "text": "LOSO theo SPEC"},
    "D6": {"status": "APPROVED", "text": "phân tích LUSD tiền đăng ký (exclude_lusd_only_clusters)"},
    "D7": {"status": "APPROVED", "text": "M0 chính |A_dev_signed|; thêm M0_dir_down / M0_dir_up làm baseline phụ, báo cạnh M0, không chọn bản tốt hơn"},
    "D8": {"status": "APPROVED", "text": "báo thêm cohort hàng có A_dev_signed không NaN"},
    "D9": {"status": "APPROVED", "text": "M1: cắt đuôi + điền trung bình train + cột __isna (SPEC §10); cây giữ NaN"},
    "D10": {"status": "APPROVED", "text": "đơn nguồn báo cả cohort own và common; kết luận từ common"},
    "D11": {"status": "APPROVED", "text": "B_flow (25 cột) và A_imb (16 cột) ở lại allowlist"},
    "D12": {"status": "APPROVED", "text": "Late Fusion: một chiến lược thiếu-modality cố định (NaN→điền trung bình train + __isna), không chọn trên validation"},
    "D13": {"status": "APPROVED", "text": "[Minh ủy quyền Claude quyết định, 2026-11-05] M3/M5: số epoch cố định, không early stopping, không tuning siêu tham số; cửa sổ T=24h; GPU không bảo đảm bit-exact; M3c/M5c (hybrid) không làm => SKIPPED_INSUFFICIENT_POWER"},
    "D14": {"status": "APPROVED", "text": "[Minh ủy quyền Claude quyết định, 2026-11-05] M5: đồ thị CHÍNH = mọi cạnh có nguồn trong train_v2/graph/edges.py (gồm cạnh gián tiếp LUSD/FRAX–3pool qua metapool 3CRV, vì LUSD/FRAX là node RQ3 cần); đồ thị NHẠY CẢM tiền đăng ký = chỉ cạnh trực tiếp (include_indirect=False), báo cạnh đồ thị chính, không chọn bản tốt hơn; UST cô lập vì thiếu dữ liệu pool"},
}


def _sha_file(p: Path) -> str:
    return paths.sha256_file(p)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def config_sha256(cfg: Mapping) -> str:
    """SHA256 của cấu hình ở dạng chuẩn (khóa sắp xếp, không khoảng trắng)."""
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()


def _allowlist_info() -> dict:
    al = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    return dict(path="configs/feature_allowlist.json", sha256=_sha_file(ALLOWLIST_PATH), status=al["status"],
                n_features=len(al["features"]), n_missing_flags=len(al["missing_flags"]),
                excluded_by_rule=list(paths.EXCLUDED_FROM_MODEL), codex_check=al.get("codex_check"))


def build_config() -> dict:
    gm_groups = list(G.GROUPS)
    return {
        "schema": SCHEMA,
        "status": "PRE_GOLD_FROZEN",
        "open_decisions": sorted(k for k, v in DECISIONS.items() if v["status"] != "APPROVED"),
        "freeze_rule": "SPEC §15: không đổi ô/ngưỡng/horizon/chia fold/allowlist/metric/θ_alert sau khi thấy kết quả; không tuning theo metric.",
        "decisions": DECISIONS,
        "seed": paths.SEED,
        "data": dict(
            xy_name=paths.XY_NAME, xy_sha256=paths.XY_V4_10_SHA256, eval_scoring_sha256=paths.EVAL_SCORING_SHA256,
            base_label="R_n1_1pct_down", horizons_h=[1, 6, 24],
            row_filter="main_eligible & y != -1 & ~ev_state (elig_{base}_{h}h)",
            missing_policy="NaN, không bao giờ điền 0 vào dữ liệu thô",
            gold_lock="data/GOLD_V1_APPROVED.md (Minh ký) bắt buộc để đọc XY thật",
        ),
        "allowlist": _allowlist_info(),
        "builder_policy_sha256": _sha_file(POLICY_PATH),
        "groups": dict(
            order=gm_groups, subgroup_to_group=dict(sorted(G.SUBGROUP_TO_GROUP.items())),
            single_source={k: list(v) for k, v in G.SINGLE_SOURCE.items()},
            ladder=[["L1", ["A"]], ["L2", ["A", "B"]], ["L3", ["A", "B", "C"]], ["L4", ["A", "B", "C", "D"]],
                    ["L5", ["A", "B", "C", "D", "E_macro"]], ["L6", ["A", "B", "C", "D", "E_macro", "E_news"]]],
            logo="FULL và FULL_MINUS_<nhóm> cho mỗi nhóm trong order",
            cohorts=dict(single_source=["own", "common"], conclusions_from="common", zero_percent_rule="SPEC §19.1: coin có đúng 0% dữ liệu của nhóm thì loại khỏi lần chạy đơn nguồn đó"),
            news_filter=dict(column="E_news_coverage_status", ok_value="OK", applies_to=["S6", "L6-L5", "FULL vs FULL_MINUS_E_news"],
                             rule="chỉ hàng OK; thiếu cột phủ => lỗi, không đoán"),
        ),
        "folds": dict(
            loeo=dict(unit="cụm hệ thống xuyên coin 72h", test_pm_days=F.LOEO_DAYS, purge_h=F.PURGE_H, embargo_h=F.EMBARGO_H,
                      min_pos_test_rows=F.MIN_POS, val_frac=F.VAL_FRAC, val_block_days=F.VAL_BLOCK_DAYS,
                      min_clusters_for_val_pos=F.MIN_CLUSTERS_FOR_VAL_POS),
            walkforward=dict(test_days=F.WF_TEST_DAYS, min_train_days=F.WF_MIN_TRAIN_DAYS, val_days=F.WF_VAL_DAYS,
                             used_for="cảnh báo giả/tháng (D4)"),
        ),
        "alerting": dict(rule="score >= theta", theta_source="phân vị trên hàng ÂM của validation (tie-safe, nextafter)",
                         fpr_primary=0.01, fpr_secondary=0.05, calibration="Platt fit trên validation của fold; bỏ qua cho mô hình không xác suất"),
        "metrics": dict(
            n_boot=AG.N_BOOT, bootstrap="theo cụm hệ thống, ghép cặp khi so sánh", lookback_h=AG.LOOKBACK_H, ece_bins=AG.ECE_BINS,
            event_region_days=AG.EVENT_REGION_DAYS, background_block_days=AG.BACKGROUND_BLOCK_DAYS,
            min_pos_rows=AG.MIN_POS_ROWS, min_pos_clusters=AG.MIN_POS_CLUSTERS, min_pos_rows_per_fold=AG.MIN_POS_ROWS_PER_FOLD,
            sd_delta=AG.SD_DELTA, evidence_triangle="(a) ΔPR-AUC trung vị theo cụm > 0; (b) CI95 ΔPR-AUC gộp không chứa 0; (c) lead ≥ +1h HOẶC ΔPR-AUC ≥ 0.02 HOẶC ECE ≤ -0.02",
            verdicts=["CONTRIBUTES", "WEAK_EVIDENCE", "NO_EVIDENCE", "NEGATIVE", "INSUFFICIENT_POWER"],
        ),
        "models": {
            "M0": dict(kind="rule", params=dict(rule_model.DEFAULT_CFG, missing_score=rule_model.MISSING_SCORE),
                       variants={k: dict(transform=v["transform"]) for k, v in rule_model.REGISTERED.items()}, probabilistic=False),
            "M1": dict(kind="logistic", params=dict(logit_model.DEFAULT_CFG), isna_suffix=logit_model.ISNA, probabilistic=True),
            "M2": dict(kind="lightgbm", params=dict(lgbm_model.DEFAULT_CFG), early_stopping=False, nan_policy="giữ NaN", probabilistic=True),
            "M2p": dict(kind="xgboost", params=dict(xgb_model.DEFAULT_CFG), early_stopping=False, nan_policy="giữ NaN", probabilistic=True),
            "M4a": dict(kind="early_fusion", base="M2", extra="cột EF_has_<nhóm> = nhóm có ≥1 feature không-cờ khác NaN ở hàng đó", probabilistic=True),
            "M4b": dict(kind="late_fusion", base="M2 theo từng nhóm", inner_k=LF.INNER_K, min_base_pos=LF.MIN_BASE_POS,
                        inner_purge_h=F.PURGE_H, inner_embargo_h=F.EMBARGO_H, prob_clip=LF.PROB_CLIP, meta="M1 trên logit(điểm OOF)",
                        missing_modality="NaN -> M1 điền trung bình train + cột __isna (D12)", probabilistic=True),
        },
        "models_nn": {
            "M3a": dict(kind="tcn", params=dict(SQ.DEFAULT_CFG), input="cửa sổ T giờ gần nhất của cùng coin (≤ t)", early_stopping=False, probabilistic=True),
            "M3b": dict(kind="lstm", params=dict(SQ.DEFAULT_CFG), input="cửa sổ T giờ gần nhất của cùng coin (≤ t)", early_stopping=False, probabilistic=True),
            "M3c": dict(status="SKIPPED_INSUFFICIENT_POWER", note="hybrid không làm (D13)"),
            "M5a": dict(kind="graphsage", params=dict(GM.DEFAULT_CFG), graph="edges.py", early_stopping=False, probabilistic=True),
            "M5b": dict(kind="gat", params=dict(GM.DEFAULT_CFG), graph="edges.py", early_stopping=False, probabilistic=True),
            "M5_sensitivity": dict(note="chạy lại M5a/M5b với include_indirect=False (D14); báo cạnh đồ thị chính, không chọn bản tốt hơn"),
            "M5c": dict(status="SKIPPED_INSUFFICIENT_POWER", note="không làm (D13)"),
            "M5x": dict(kind="per_coin_xgboost", params=dict(xgb=dict(xgb_model.DEFAULT_CFG), min_coin_pos=PX.MIN_COIN_POS),
                        role="baseline RQ3-E1: không dùng láng giềng; coin thiếu dương dùng mô hình gộp", probabilistic=True),
        },
        "graph_edges": dict(kinds=list(GE.KINDS), edges=GE.edge_table(), excluded=list(GE.EXCLUDED), verified_against_real_xy=False),
        "not_yet_implemented": ["SHAP/permutation"],
    }


def write_config(path: Path | str = CONFIG_PATH) -> dict:
    cfg = build_config()
    Path(path).write_text(json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg


def diff_config(a: Any, b: Any, prefix: str = "") -> list[str]:
    """Liệt kê khác biệt (đường dẫn) giữa hai cấu hình; rỗng = khớp."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{prefix}{k}: thiếu trong file")
            elif k not in b:
                out.append(f"{prefix}{k}: thừa trong file")
            else:
                out += diff_config(a[k], b[k], f"{prefix}{k}.")
        return out
    return [] if a == b else [f"{prefix[:-1]}: file={a!r} code={b!r}"]


def load_config(path: Path | str = CONFIG_PATH, *, verify: bool = True) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Chưa có {p}. Chạy: python scripts/make_train_v2_config.py --write")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if verify and (d := diff_config(cfg, json.loads(json.dumps(build_config())))):
        raise ValueError("train_v2_config.json lệch so với code (tiền đăng ký bị phá):\n  " + "\n  ".join(d[:10]))
    return cfg


def assert_ready_for_real_run(cfg: Mapping) -> None:
    """Từ chối chạy dữ liệu thật khi còn quyết định mở."""
    if cfg.get("open_decisions"):
        raise PermissionError(f"Còn quyết định chưa duyệt: {cfg['open_decisions']}. Minh duyệt rồi mới đóng băng và chạy dữ liệu thật.")
    if cfg.get("status") != "PRE_GOLD_FROZEN":
        raise PermissionError(f"Trạng thái cấu hình {cfg.get('status')!r} không phải PRE_GOLD_FROZEN")


def model_params(cfg: Mapping, model: str) -> dict:
    """Siêu tham số đóng băng của một mô hình, để truyền làm `cfg` cho run_folds."""
    return dict(cfg["models"][model]["params"]) if "params" in cfg["models"][model] else {}
