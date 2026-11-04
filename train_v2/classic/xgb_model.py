# -*- coding: utf-8 -*-
"""
xgb_model.py — M2′: XGBoost (SPEC §4A "robustness cho M2"). Hiện thực `interfaces.Model`.

Cùng nguyên tắc với M2 (lgbm_model.py): số cây CỐ ĐỊNH (tiền đăng ký), không early stopping trên validation,
không tuning theo metric, NaN để nguyên (XGBoost học hướng mặc định cho giá trị thiếu), không điền 0, không scaler.
Mục đích của M2′ là kiểm tra kết luận không phụ thuộc vào một thư viện cây: dung lượng mô hình được đặt tương đương M2
(depth 4 ≈ 15–16 lá; subsample/colsample 0.8; L2 = 1; 200 cây; lr 0.05), KHÔNG được chỉnh để khớp hay vượt M2.
Siêu tham số ở DEFAULT_CFG phải được đóng băng vào configs/train_v2_config.json trước khi chạy dữ liệu thật.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from train_v2.common.interfaces import Model

DEFAULT_CFG: dict[str, Any] = dict(
    n_estimators=200,        # cố định, không early stopping
    learning_rate=0.05,
    max_depth=4,             # ≈ 16 lá, tương đương num_leaves=15 của M2
    min_child_weight=1.0,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    scale_pos_weight=1.0,    # không bù lệch lớp; hiệu chỉnh xác suất làm ở bước Platt của runner
)


class XGBModel(Model):
    name = "M2p_xgboost"
    probabilistic = True

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.model = None
        self.columns: list[str] = []

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: Optional[pd.DataFrame],
            y_val: Optional[np.ndarray], cfg: dict[str, Any]) -> "XGBModel":
        import xgboost as xgb

        p = {**DEFAULT_CFG, **(cfg or {})}
        self.columns = list(X_train.columns)
        y = np.asarray(y_train, dtype=np.int8)
        if len(np.unique(y)) < 2:
            raise ValueError("Train chỉ có một lớp")
        self.model = xgb.XGBClassifier(
            objective="binary:logistic", tree_method="hist", n_jobs=4, random_state=self.seed,
            missing=np.nan, verbosity=0, early_stopping_rounds=None, **p,
        )
        # X_val cố ý KHÔNG đưa vào fit: không early stopping/eval_set trên validation (D2)
        self.model.fit(X_train.to_numpy(dtype=np.float32), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Gọi fit() trước")
        if list(X.columns) != self.columns:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        return self.model.predict_proba(X.to_numpy(dtype=np.float32))[:, 1]
