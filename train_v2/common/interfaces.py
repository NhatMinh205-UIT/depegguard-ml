# -*- coding: utf-8 -*-
"""
interfaces.py — HỢP ĐỒNG GIAO DIỆN giữa các khối (docs/TASK_SPLIT.md §1). Bản khung do Claude soạn,
Minh sở hữu và hoàn thiện. Mọi người code theo chữ ký dưới đây để ghép được; muốn đổi chữ ký thì
báo Minh, không tự đổi.

`make_folds` đã có logic (folds.py). `load_cell` đã có logic (cell_loader.py). `Model`, `evaluate` vẫn là chữ ký + docstring.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

Scheme = Literal["loeo", "loso", "walkforward"]
HORIZONS = (1, 6, 24)  # giờ


@dataclass(frozen=True, eq=False)
class Fold:
    """Một lần chia. train/val/test là chỉ số hàng (vị trí) của `cell`, không giao nhau.

    Ràng buộc (SPEC §13): purge 24h + embargo 24h quanh test; LOEO ±7 ngày; các hàng cùng cụm sự kiện
    nằm cùng một phía. `n_pos_test < 10` => đánh dấu INSUFFICIENT_POS, không bỏ im lặng.
    """

    fold_id: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    status: str = "OK"  # "OK" | "INSUFFICIENT_POS"
    meta: dict = field(default_factory=dict)  # scheme, test_window, val_blocks, n_pos_train/val/test, ...


def load_cell(base: str, horizon: int) -> pd.DataFrame:
    """Một "ô" phân tích = (base nhãn, horizon).

    Trả về DataFrame đã lọc `elig` (main_eligible & y != -1 & ~ev_state), gồm:
      - khóa: `coin`, `event_ts` (UTC)
      - cột feature theo allowlist FINAL (không có A_cexdex_now_*), float32, thiếu = NaN (KHÔNG điền 0)
      - `y` (0/1)
      - `onset_ts`: thời điểm onset đầu tiên của chính coin đó trong (t, t+h] với hàng y=1; NaT với hàng y=0
        (cần để gom cụm sự kiện ngay cả khi hàng onset đã bị lọc `elig`)
      - `cell.attrs["horizon_h"]` (int) và, nếu có, `cell.attrs["events"]` = DataFrame(coin, onset_ts)
        của TOÀN BỘ onset (chưa lọc elig) để cụm hệ thống tính trên đủ sự kiện
    Triển khai: train_v2/common/cell_loader.py (khóa GOLD + allowlist FINAL do code thực thi).
    """
    from .cell_loader import load_cell as _impl

    return _impl(base, horizon)  # allowlist FINAL + khóa GOLD mặc định; tham số phụ chỉ có ở cell_loader.load_cell


def make_folds(cell: pd.DataFrame, scheme: Scheme) -> list[Fold]:
    """Sinh danh sách Fold cho scheme ∈ {"loeo", "loso", "walkforward"}.
    Logic ở train_v2/common/folds.py (có thêm tham số từ khóa: scope_start, val_frac, ...)."""
    from .folds import make_folds as _impl

    return _impl(cell, scheme)


class Model(ABC):
    """Mọi mô hình (M0..M5) kế thừa lớp này. Scaler/imputer/calibration chỉ fit trong fit() trên train/val."""

    name: str = "model"

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame],
        y_val: Optional[np.ndarray],
        cfg: dict[str, Any],
    ) -> "Model":
        """Huấn luyện. X_val chỉ dùng cho early stopping/chọn ngưỡng của fold, KHÔNG dùng test."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Xác suất lớp dương, shape (n,), cùng thứ tự hàng với X."""


def evaluate(
    y_true: np.ndarray,
    score: np.ndarray,
    event_ts: pd.Series,
    coin: pd.Series,
    cluster_id: pd.Series,
    theta: Optional[float] = None,
) -> dict[str, Any]:
    """Trả về dict đủ metric SPEC §7 (PR-AUC chính, ROC-AUC, Recall@FPR 1%/5%, cảnh báo giả/tháng,
    lead time, Brier/ECE, cluster bootstrap...). Triển khai: Thành viên 1 (train_v2/metrics); re-export ở đây."""
    raise NotImplementedError
