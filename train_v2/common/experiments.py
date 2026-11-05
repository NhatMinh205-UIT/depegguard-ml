# -*- coding: utf-8 -*-
"""
experiments.py — chạy MỘT tập cột (đơn nguồn S*, FULL, FULL_MINUS_*, bậc L*) qua cùng thiết kế fold và gộp OOF.

Nguyên tắc (SPEC §5B, §13): mọi tập cột dùng CÙNG fold, CÙNG seed, CÙNG hàm mô hình; chỉ khác cột và (nếu có) cohort coin.
`events` luôn là TOÀN BỘ onset (không lọc theo coin) để cụm hệ thống không đổi giữa các tập => bootstrap theo cụm so sánh được.
Nếu không fold nào chạy được (train không có hàng dương) trả về status BLOCKED_NO_FOLD, không bỏ im lặng.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from train_v2.metrics import aggregate as AG

from . import paths
from .groups import coin_coverage, restrict_folds, select_columns
from .interfaces import Fold
from .runner import run_folds


def run_feature_set(
    cell: pd.DataFrame,
    folds: list[Fold],
    model_factory: Callable[[int], Any],
    cols: Sequence[str],
    *,
    events: pd.DataFrame,
    horizon_h: int,
    n_boot: int = AG.N_BOOT,
    cfg: Optional[dict] = None,
    coins: Optional[Sequence[str]] = None,
    row_mask: Optional[np.ndarray] = None,
    seed: int = paths.SEED,
) -> dict[str, Any]:
    sub = select_columns(cell, cols)
    all_coins = sorted(cell["coin"].unique())
    use = list(all_coins) if coins is None else sorted(coins)
    if not use:
        return dict(status="BLOCKED_NO_COIN", reason="cohort rỗng", n_cols=len(cols), coins=[])
    keep = cell["coin"].isin(use).to_numpy()
    if row_mask is not None:
        rm = np.asarray(row_mask, dtype=bool)
        if len(rm) != len(cell):
            raise ValueError("row_mask phải cùng độ dài với cell")
        keep = keep & rm
    fl = restrict_folds(cell, folds, keep)
    info = dict(n_cols=len(cols), coins=use, dropped_coins=sorted(set(all_coins) - set(use)),
                coverage=coin_coverage(sub, list(cols)))
    if not fl:
        return dict(status="BLOCKED_NO_FOLD", reason="không fold nào còn train/test sau khi thu hẹp cohort", **info)
    try:
        oof = run_folds(sub, fl, model_factory, cfg, seed=seed)
    except RuntimeError as e:
        return dict(status="BLOCKED_NO_FOLD", reason=str(e), **info)
    agg = AG.aggregate_oof(oof, events, horizon_h=horizon_h, n_boot=n_boot,
                           probabilistic=getattr(model_factory, "probabilistic", True))
    return dict(status="OK", oof=oof, aggregate=agg, n_folds=int(oof["fold_id"].nunique()), **info)


def _g(m: dict, k: str):
    v = m.get(k)
    return (v["point"], v.get("lo", np.nan), v.get("hi", np.nan)) if v else (np.nan,) * 3


def results_table(results: dict[str, dict]) -> pd.DataFrame:
    """Một dòng mỗi tập cột: PR-AUC (+CI cụm), Recall@FPR 1%/5%, event detection, lead time, cờ power, coin dùng."""
    rows = []
    for name, r in results.items():
        base = dict(set=name, status=r["status"], n_cols=r["n_cols"], coins=",".join(r["coins"]),
                    dropped_coins=",".join(r.get("dropped_coins", [])))
        if r["status"] != "OK":
            rows.append({**base, "reason": r.get("reason")})
            continue
        a, m, fl = r["aggregate"], r["aggregate"]["metrics"], r["aggregate"]["flags"]
        pr, rec1, rec5, ed = _g(m, "pr_auc"), _g(m, "recall_rows_fpr1"), _g(m, "recall_rows_fpr5"), _g(m, "event_recall_fpr1")
        rows.append({
            **base, "n_pos_rows": a["meta"]["n_pos_rows"], "n_clusters_pos": a["meta"]["n_clusters_pos"],
            "prevalence": _g(m, "prevalence")[0], "pr_auc": pr[0], "pr_auc_lo": pr[1], "pr_auc_hi": pr[2],
            "recall_fpr1": rec1[0], "recall_fpr5": rec5[0], "event_detection_fpr1": ed[0],
            "lead_median_h": _g(m, "lead_time_median_fpr1")[0], "lead_p25_h": _g(m, "lead_time_p25_fpr1")[0],
            "lead_p75_h": _g(m, "lead_time_p75_fpr1")[0], "power_status": fl["power_status"],
            "insufficient_pos_folds": len(fl["INSUFFICIENT_POS_FOLDS"]),
        })
    return pd.DataFrame(rows)
