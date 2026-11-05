# -*- coding: utf-8 -*-
"""
percoin_xgb.py — baseline RQ3-E1 (SPEC §12.4): mỗi coin một XGBoost riêng, KHÔNG dùng thông tin láng giềng.
Đối chiếu với M5 để tách "đồ thị giúp" khỏi "mô hình riêng từng coin". Siêu tham số = M2′ (xgb_model.DEFAULT_CFG), cố định.
Coin có < MIN_COIN_POS hàng dương trong TRAIN (hoặc chỉ một lớp) không fit được riêng => dùng mô hình gộp mọi coin (XGBoost M2′) cho coin đó
và ghi vào `fallback_coins_` (báo cáo phải nêu). `needs_context=True` chỉ để biết coin của từng hàng (không dùng đặc trưng của hàng khác).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from train_v2.classic.xgb_model import DEFAULT_CFG as XGB_CFG, XGBModel
from train_v2.common.interfaces import Model

MIN_COIN_POS = 5


class PerCoinXGBModel(Model):
    name = "M5x_percoin_xgb"
    probabilistic = True
    needs_context = True

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.coin_of: np.ndarray | None = None
        self.models_: dict[str, XGBModel] = {}
        self.pooled_: XGBModel | None = None
        self.fallback_coins_: list[str] = []
        self.columns: list[str] = []

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        cfg = dict(cfg or {})
        ctx = cfg.pop("__context", None)
        if ctx is None:
            raise ValueError(f"{self.name} cần cfg['__context'] (dùng run_folds)")
        cfg = {k: v for k, v in cfg.items() if not k.startswith("__")}
        self.coin_of = np.asarray(ctx["coin"], dtype=object)
        self.columns = list(X_train.columns)
        y = np.asarray(y_train, dtype=np.int8)
        if len(np.unique(y)) < 2:
            raise ValueError("Train chỉ có một lớp")
        self.pooled_ = XGBModel(self.seed).fit(X_train, y, None, None, cfg)
        coins = self.coin_of[X_train.index.to_numpy(dtype=np.int64)]
        self.models_, self.fallback_coins_ = {}, []
        for c in sorted(set(coins.tolist())):
            m = coins == c
            if y[m].sum() >= MIN_COIN_POS and (y[m] == 0).any():
                self.models_[c] = XGBModel(self.seed).fit(X_train[m], y[m], None, None, cfg)
            else:
                self.fallback_coins_.append(c)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pooled_ is None:
            raise RuntimeError("Gọi fit() trước")
        if list(X.columns) != self.columns:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        coins = self.coin_of[X.index.to_numpy(dtype=np.int64)]
        out = self.pooled_.predict_proba(X).astype(np.float64)
        for c, m in self.models_.items():
            sel = coins == c
            if sel.any():
                out[sel] = m.predict_proba(X[sel])
        return out
