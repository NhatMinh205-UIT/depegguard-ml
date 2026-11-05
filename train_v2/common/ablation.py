# -*- coding: utf-8 -*-
"""
ablation.py — RQ1-E2 (bỏ-một-nhóm, LOGO) và RQ1-E3 (bậc cộng dồn L1…L6) trên cùng thiết kế fold.

Quy tắc (SPEC §5E, §13): mọi tập cột dùng CÙNG fold, CÙNG seed, CÙNG mô hình; so sánh ghép cặp (compare_oof) chạy trên CÙNG hàng OOF.
Tin tức: mọi phép so sánh có nhóm E_news (L6−L5, FULL vs FULL_MINUS_E_news) CHỈ chạy trên hàng `E_news_coverage_status == OK`
(`news_ok_mask`); thiếu cột phủ => lỗi chứ không đoán. Các tập đó được chạy lại với hậu tố `@OK`.
Hướng so sánh: A = tập NHIỀU nhóm hơn (ứng viên), B = tập ít nhóm hơn (tham chiếu) => ΔPR-AUC > 0 nghĩa là nhóm thêm vào ĐÓNG GÓP.
Hàm ở đây không đọc dữ liệu thật; nhận `cell` đã có (dữ liệu giả hoặc cell thật sau GOLD).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from train_v2.metrics import aggregate as AG

from . import groups as G
from . import paths
from .experiments import run_feature_set, results_table

COVERAGE_OK = "OK"
NEWS_GROUP = "E_news"


def news_ok_mask(cell: pd.DataFrame) -> np.ndarray:
    """Mặt nạ boolean theo hàng: True = `E_news_coverage_status == OK`. Cell đã lọc từ loader (e_news_filtered) => toàn True.
    Thiếu thông tin phủ => KeyError (không đoán, không coi mọi hàng là OK)."""
    if cell.attrs.get("e_news_filtered"):
        return np.ones(len(cell), dtype=bool)
    cov = cell.attrs.get("e_news_coverage_status")
    if cov is None:
        raise KeyError('cell.attrs["e_news_coverage_status"] không có: không thể lọc hàng tin theo SPEC §5E')
    if len(cov) != len(cell):
        raise ValueError("e_news_coverage_status không cùng độ dài với cell")
    return pd.Series(np.asarray(cov, dtype=object)).eq(COVERAGE_OK).fillna(False).to_numpy(dtype=bool)


def _and(a: Optional[np.ndarray], b: np.ndarray) -> np.ndarray:
    return b if a is None else (np.asarray(a, dtype=bool) & b)


def _compare(res: Mapping[str, dict], a: str, b: str, events: pd.DataFrame, horizon_h: int, n_boot: int,
             *, prob_a: bool = True, prob_b: bool = True, reference_is_rule: bool = False, note: str = "") -> dict[str, Any]:
    ra, rb = res.get(a), res.get(b)
    if not ra or not rb or ra["status"] != "OK" or rb["status"] != "OK":
        why = {k: (r or {}).get("status", "MISSING") for k, r in ((a, ra), (b, rb))}
        return dict(status="BLOCKED", reason=f"một vế không chạy được: {why}", set_a=a, set_b=b, note=note)
    c = AG.compare_oof(ra["oof"], rb["oof"], events, horizon_h=horizon_h, n_boot=n_boot, probabilistic_a=prob_a,
                       probabilistic_b=prob_b, reference_is_rule=reference_is_rule)
    return dict(**c, status="OK", set_a=a, set_b=b, note=note)


# ------------------------------------------------------------------ LOGO
def run_logo(
    cell: pd.DataFrame, folds: list, model_factory: Callable[[int], Any], group_map: Mapping[str, str], *,
    events: pd.DataFrame, horizon_h: int, n_boot: int = AG.N_BOOT, cfg: Optional[dict] = None,
    coins: Optional[Sequence[str]] = None, row_mask: Optional[np.ndarray] = None, seed: int = paths.SEED,
) -> dict[str, Any]:
    """FULL và FULL_MINUS_<nhóm>; so sánh FULL (A) với FULL_MINUS_<nhóm> (B): ΔPR-AUC > 0 => nhóm đó đóng góp.
    Riêng nhóm E_news: so sánh chạy trên hàng OK (tập `FULL@OK`, `FULL_MINUS_E_news@OK`)."""
    sets = G.logo_sets(group_map)
    kw = dict(events=events, horizon_h=horizon_h, n_boot=n_boot, cfg=cfg, coins=coins, seed=seed)
    res = {name: run_feature_set(cell, folds, model_factory, cols, row_mask=row_mask, **kw) for name, cols in sets.items()}
    cmp: dict[str, dict] = {}
    prob = getattr(model_factory, "probabilistic", True)
    ok_sets = []
    for name in sets:
        if name == "FULL":
            continue
        g = name[len("FULL_MINUS_"):]
        if g == NEWS_GROUP:
            m = _and(row_mask, news_ok_mask(cell))
            for s in ("FULL", name):
                res[s + "@OK"] = run_feature_set(cell, folds, model_factory, sets[s], row_mask=m, **kw)
            ok_sets = ["FULL@OK", name + "@OK"]
            cmp[f"FULL_vs_{name}"] = _compare(res, "FULL@OK", name + "@OK", events, horizon_h, n_boot, prob_a=prob, prob_b=prob,
                                              note="chỉ hàng E_news_coverage_status=OK (SPEC §5E)")
        else:
            cmp[f"FULL_vs_{name}"] = _compare(res, "FULL", name, events, horizon_h, n_boot, prob_a=prob, prob_b=prob)
    return dict(sets=sets, results=res, comparisons=cmp, ok_row_sets=ok_sets)


# ------------------------------------------------------------------ Ladder
def run_ladder(
    cell: pd.DataFrame, folds: list, model_factory: Callable[[int], Any], group_map: Mapping[str, str], *,
    events: pd.DataFrame, horizon_h: int, n_boot: int = AG.N_BOOT, cfg: Optional[dict] = None,
    coins: Optional[Sequence[str]] = None, row_mask: Optional[np.ndarray] = None, seed: int = paths.SEED,
    rule_factory_l0: Optional[Callable[[int], Any]] = None,
) -> dict[str, Any]:
    """L1…L6 (cộng dồn). So sánh liên tiếp L(k+1) vs L(k). L6 vs L5 CHỈ trên hàng OK (`L5@OK`, `L6@OK`);
    `L6` trên mọi hàng chỉ để tham chiếu, KHÔNG dùng cho L6−L5. Nếu có `rule_factory_l0` thì thêm L0 (M0 luật, cột A_dev_signed) và L1 vs L0."""
    sets = G.ladder_sets(group_map)
    kw = dict(events=events, horizon_h=horizon_h, n_boot=n_boot, coins=coins, seed=seed)
    res = {name: run_feature_set(cell, folds, model_factory, cols, cfg=cfg, row_mask=row_mask, **kw) for name, cols in sets.items()}
    prob = getattr(model_factory, "probabilistic", True)
    cmp: dict[str, dict] = {}
    names = list(sets)
    if rule_factory_l0 is not None:
        res["L0"] = run_feature_set(cell, folds, rule_factory_l0, ["A_dev_signed"], cfg=None, row_mask=row_mask, **kw)
        cmp["L1_vs_L0"] = _compare(res, "L1", "L0", events, horizon_h, n_boot, prob_a=prob, prob_b=False, reference_is_rule=True)
    ok_sets = []
    for lo, hi in zip(names[:-1], names[1:]):
        if hi == "L6":
            m = _and(row_mask, news_ok_mask(cell))
            for s in ("L5", "L6"):
                res[s + "@OK"] = run_feature_set(cell, folds, model_factory, sets[s], cfg=cfg, row_mask=m, **kw)
            ok_sets = ["L5@OK", "L6@OK"]
            cmp["L6_vs_L5"] = _compare(res, "L6@OK", "L5@OK", events, horizon_h, n_boot, prob_a=prob, prob_b=prob,
                                       note="chỉ hàng E_news_coverage_status=OK (SPEC §5E)")
        else:
            cmp[f"{hi}_vs_{lo}"] = _compare(res, hi, lo, events, horizon_h, n_boot, prob_a=prob, prob_b=prob)
    return dict(sets=sets, results=res, comparisons=cmp, ok_row_sets=ok_sets)


# ------------------------------------------------------------------ bảng
def comparison_table(cmp: Mapping[str, dict]) -> pd.DataFrame:
    rows = []
    for k, c in cmp.items():
        if c.get("status") != "OK":
            rows.append(dict(comparison=k, status=c.get("status"), reason=c.get("reason"), note=c.get("note", "")))
            continue
        d, tri = c["deltas"]["d_pr_auc"], c["triangle"]
        rows.append(dict(
            comparison=k, status="OK", d_pr_auc=d["point"], d_pr_lo=d["lo"], d_pr_hi=d["hi"],
            d_lead_h=c["deltas"]["d_lead_time_median_fpr1"]["point"], tri_a=int(tri["a_effect"]), tri_b=int(tri["b_uncertainty"]),
            tri_c=int(tri["c_practical"]), mde=c["mde"], n_clusters_pos=c["n_clusters_pos"], verdict=c["verdict"],
            NO_LIFT_OVER_RULE=c.get("NO_LIFT_OVER_RULE", np.nan), note=c.get("note", "")))
    return pd.DataFrame(rows)


def sets_table(run: Mapping[str, Any]) -> pd.DataFrame:
    return results_table(run["results"])
