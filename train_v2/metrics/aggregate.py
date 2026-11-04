# -*- coding: utf-8 -*-
"""
aggregate.py — CHỮ KÝ gộp dự đoán out-of-fold (OOF) theo docs/SPEC_DECISIONS_2026-11-04.md D3 và D6.
Chưa có logic (Thành viên 1 hiện thực; test với dữ liệu giả có đáp án biết trước).

Hợp đồng:
  * Mỗi fold: θ_alert fit trên VALIDATION của fold đó (FPR ≤ 1%), đóng băng, rồi mới gộp. Không bao giờ fit trên test.
  * Fold bị đánh dấu INSUFFICIENT_POS VẪN nằm trong OOF gộp (không bỏ sự kiện).
  * Recall@FPR 1% = tổng theo sự kiện tại θ của từng fold.
  * PR-AUC gộp kèm ghi chú "điểm số giữa các fold chưa chắc cùng thang".
  * Bootstrap theo CỤM (hệ thống xuyên coin, 72h), n_boot = 1000, seed cố định; không bootstrap theo hàng.
  * Báo cáo kèm số sự kiện (cụm) cạnh số hàng dương; ô có < MIN_EVENTS cụm dương => kết luận "INSUFFICIENT_POWER"
    (vẫn trả ước lượng và khoảng tin cậy, không tuyên bố hơn kém).
  * D6: `exclude_lusd_only_clusters=True` trả thêm một dòng độ nhạy bỏ các cụm chỉ-LUSD.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

N_BOOT = 1000
MIN_EVENTS_FOR_CLAIM = 8  # đề xuất; chốt cùng FINAL SPEC. Ô 1h (14 sự kiện/8 cụm) mặc định INSUFFICIENT_POWER theo D3-5


def aggregate_oof(
    cell: pd.DataFrame,
    folds: list,
    scores: dict[int, np.ndarray],
    thetas: dict[int, float],
    *,
    n_boot: int = N_BOOT,
    seed: Optional[int] = None,
    exclude_lusd_only_clusters: bool = False,
) -> dict[str, Any]:
    """
    Parameters
    ----------
    cell    : DataFrame từ load_cell (coin, event_ts, y, onset_ts, ...).
    folds   : list[Fold] (chỉ test_idx được chấm điểm).
    scores  : {fold_id: điểm cho test_idx của fold đó, cùng thứ tự}.
    thetas  : {fold_id: θ_alert đã fit trên validation của fold đó}.

    Returns
    -------
    dict gồm: pr_auc_pooled (+ ci), recall_at_fpr1 (+ ci), recall_at_fpr5, false_alerts_per_month,
    lead_time_median/p25/p75, n_pos_rows, n_events (cụm), n_folds, flags (INSUFFICIENT_POS theo fold,
    INSUFFICIENT_POWER theo ô, scale_note), per_fold (bảng minh họa).
    """
    raise NotImplementedError
