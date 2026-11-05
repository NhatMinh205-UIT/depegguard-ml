# -*- coding: utf-8 -*-
"""
early_fusion.py — M4a: Early Fusion (SPEC §6). Ghép feature của MỌI nhóm vào MỘT mô hình LightGBM.

Khác M2 (LightGBM trên toàn bộ cột) ở đúng một điểm đã tiền đăng ký: thêm cột chỉ báo "modality có mặt" theo hàng,
`EF_has_<nhóm>` ∈ {0,1}, = 1 nếu hàng có ÍT NHẤT MỘT feature (không tính cờ `_missing`) của nhóm đó khác NaN.
Lý do: các nguồn có độ phủ khác nhau theo coin/thời kỳ (SPEC §19.1); cây cần phân biệt "thiếu cả nguồn" với "giá trị thiếu lẻ".
Không điền 0; NaN để nguyên cho cây. Chỉ báo tính từ chính hàng đó (không dùng thống kê train/val/test), nên không rò rỉ.
Siêu tham số = LightGBM của M2 (DEFAULT_CFG), không tuning.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from train_v2.classic.lgbm_model import LGBMModel
from train_v2.common.groups import GROUPS

HAS_PREFIX = "EF_has_"
FLAG_SUFFIX = "_missing"


def modality_columns(group_map: Mapping[str, str], columns) -> dict[str, list[str]]:
    """nhóm -> cột feature thật (loại cờ `_missing`) có mặt trong `columns`, theo thứ tự GROUPS."""
    cols = set(columns)
    out: dict[str, list[str]] = {}
    extra = sorted(set(group_map.values()) - set(GROUPS))  # nhóm ngoài SPEC (vd. 'N' = nhiễu thuần trong dữ liệu giả)
    for g in list(GROUPS) + extra:
        v = sorted(c for c, gg in group_map.items() if gg == g and c in cols and not c.endswith(FLAG_SUFFIX))
        if v:
            out[g] = v
    return out


def modality_present(X: pd.DataFrame, mod_cols: Mapping[str, list[str]]) -> pd.DataFrame:
    """DataFrame bool theo hàng: nhóm có ít nhất một feature không NaN."""
    return pd.DataFrame({g: X[c].notna().any(axis=1).to_numpy() for g, c in mod_cols.items()}, index=X.index)


class EarlyFusionModel(LGBMModel):
    name = "M4a_early_fusion"
    probabilistic = True

    def __init__(self, seed: int, group_map: Mapping[str, str]) -> None:
        super().__init__(seed)
        self.group_map = dict(group_map)
        self.mod_cols_: dict[str, list[str]] = {}
        self.input_columns_: list[str] = []

    def _augment(self, X: pd.DataFrame) -> pd.DataFrame:
        pres = modality_present(X, self.mod_cols_)
        add = pd.DataFrame({HAS_PREFIX + g: pres[g].to_numpy().astype(np.float32) for g in self.mod_cols_}, index=X.index)
        return pd.concat([X, add], axis=1)

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: Optional[pd.DataFrame],
            y_val: Optional[np.ndarray], cfg: dict[str, Any]) -> "EarlyFusionModel":
        self.input_columns_ = list(X_train.columns)
        unknown = [c for c in X_train.columns if c not in self.group_map]
        if unknown:
            raise ValueError(f"Cột không có trong bản đồ nhóm (không đoán nhóm): {unknown[:5]}")
        self.mod_cols_ = modality_columns(self.group_map, X_train.columns)
        super().fit(self._augment(X_train), y_train, None, None, {k: v for k, v in (cfg or {}).items() if not k.startswith("__")})
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.input_columns_:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        return super().predict_proba(self._augment(X))


def early_fusion_factory(group_map: Mapping[str, str]):
    """Trả về model_factory(seed) cho runner."""
    gm = dict(group_map)
    return lambda seed: EarlyFusionModel(seed, gm)
