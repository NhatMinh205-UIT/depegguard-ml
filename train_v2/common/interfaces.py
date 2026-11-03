# -*- coding: utf-8 -*-
"""
interfaces.py — HỢP ĐỒNG GIAO DIỆN giữa các khối (docs/TASK_SPLIT.md §1). Bản khung do Claude soạn,
Minh sở hữu và hoàn thiện. Mọi người code theo chữ ký dưới đây để ghép được; muốn đổi chữ ký thì
báo Minh, không tự đổi.

Hiện chỉ có chữ ký + docstring (NotImplementedError). Chưa có logic, chưa đọc dữ liệu thật.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

Scheme = Literal["loeo", "loso", "walkforward"]
HORIZONS = (1, 6, 24)  # giờ


@dataclass(frozen=True)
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


def load_cell(base: str, horizon: int) -> pd.DataFrame:
    """Một "ô" phân tích = (base nhãn, horizon).

    Trả về DataFrame đã lọc `elig` (main_eligible & y != -1 & ~ev_state), gồm:
      - khóa: `coin`, `event_ts` (UTC)
      - cột feature theo allowlist FINAL (không có A_cexdex_now_*), float32, thiếu = NaN (KHÔNG điền 0)
      - `y` (0/1), `cluster_id`
    Triển khai: Minh (train_v2/common), sau khi có allowlist FINAL.
    """
    raise NotImplementedError


def make_folds(cell: pd.DataFrame, scheme: Scheme) -> list[Fold]:
    """Sinh danh sách Fold cho scheme ∈ {"loeo", "loso", "walkforward"}. Triển khai: Minh."""
    raise NotImplementedError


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
