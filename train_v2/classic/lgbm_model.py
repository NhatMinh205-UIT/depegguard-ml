# -*- coding: utf-8 -*-
"""
lgbm_model.py — M2: LightGBM (SPEC: mô hình cây chính). Hiện thực `interfaces.Model`.

Theo D2 (docs/SPEC_DECISIONS_2026-11-04.md): số cây CỐ ĐỊNH (tiền đăng ký), không early stopping trên validation,
không tuning theo metric. NaN để nguyên (LightGBM xử lý thiếu); không điền 0, không scaler.
Siêu tham số mặc định ở DEFAULT_CFG phải được đóng băng vào configs/train_v2_config.json trước khi chạy dữ liệu thật.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from train_v2.common.interfaces import Model

DEFAULT_CFG: dict[str, Any] = dict(
    n_estimators=200,       # cố định, không early stopping
    learning_rate=0.05,
    num_leaves=15,
    max_depth=-1,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    scale_pos_weight=1.0,   # không bù lệch lớp ở M2; hiệu chỉnh xác suất làm ở bước Platt
)


class LGBMModel(Model):
    name = "M2_lightgbm"

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.model = None
        self.columns: list[str] = []

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: Optional[pd.DataFrame],
            y_val: Optional[np.ndarray], cfg: dict[str, Any]) -> "LGBMModel":
        import lightgbm as lgb

        p = {**DEFAULT_CFG, **(cfg or {})}
        self.columns = list(X_train.columns)
        self.model = lgb.LGBMClassifier(
            objective="binary", random_state=self.seed, n_jobs=4, verbose=-1, deterministic=True,
            force_row_wise=True, **p,
        )
        # X_val cố ý KHÔNG đưa vào fit: không early stopping trên validation (D2)
        self.model.fit(X_train.to_numpy(dtype=np.float32), np.asarray(y_train, dtype=np.int8))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.columns:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        return self.model.predict_proba(X.to_numpy(dtype=np.float32))[:, 1]
