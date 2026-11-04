# -*- coding: utf-8 -*-
"""
logit_model.py — M1: Logistic Regression (SPEC §4A "chuẩn hoá fit per-fold", §10 "indicator + mean impute per-fold").

Mọi thống kê tiền xử lý chỉ tính từ TRAIN của fold (không val, không test):
  1. Cột nhị phân {0,1} (cờ `_missing`, cờ 0/1): giữ nguyên, không cắt đuôi, không chuẩn hoá.
  2. Cột liên tục: cắt đuôi tại phân vị [clip_lo, clip_hi] của train (hàng không-NaN), rồi trung bình/độ lệch chuẩn của
     dữ liệu ĐÃ cắt. Thiếu => điền bằng trung bình đã cắt của train (tức 0 sau chuẩn hoá) VÀ thêm cột chỉ báo `<col>__isna`
     cho cột có thiếu trong train. Không điền 0 vào dữ liệu thô.
  3. Cột hằng/rỗng trong train (std = 0 hoặc toàn NaN) bị bỏ và được ghi lại (`dropped_`).
Cây (M2, M2′) KHÔNG dùng lớp này: chúng giữ NaN.

Siêu tham số cố định (tiền đăng ký; đóng băng vào configs/train_v2_config.json trước khi chạy dữ liệu thật):
  clip_lo=0.1, clip_hi=99.9 (phân vị, %), C=1.0 (L2), max_iter=2000, class_weight=None. Không tune theo metric.
  Điểm số Platt do runner làm (fit trên validation); không có early stopping.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from train_v2.common.interfaces import Model

DEFAULT_CFG: dict[str, Any] = dict(clip_lo=0.1, clip_hi=99.9, C=1.0, max_iter=2000, class_weight=None)
ISNA = "__isna"


class LogisticModel(Model):
    name = "M1_logistic"
    probabilistic = True

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.columns: list[str] = []
        self.binary_: list[str] = []
        self.cont_: list[str] = []
        self.dropped_: dict[str, str] = {}
        self.lo_: dict[str, float] = {}
        self.hi_: dict[str, float] = {}
        self.mean_: dict[str, float] = {}
        self.std_: dict[str, float] = {}
        self.isna_cols_: list[str] = []
        self.feature_names_: list[str] = []
        self.model = None

    # ---- tiền xử lý (chỉ dùng thống kê đã lưu từ train) ------------------------------------------------------
    def _fit_prep(self, X: pd.DataFrame, cfg: dict[str, Any]) -> None:
        self.columns = list(X.columns)
        A = X.to_numpy(dtype=np.float64)
        if np.isinf(A).any():
            raise ValueError("Feature có giá trị vô hạn; allowlist/loader phải xử lý trước")
        for j, c in enumerate(self.columns):
            v = A[:, j]
            ok = v[~np.isnan(v)]
            if len(ok) == 0:
                self.dropped_[c] = "toàn NaN trong train"
                continue
            u = np.unique(ok)
            if len(u) == 1:
                self.dropped_[c] = "hằng trong train"
                continue
            if set(u.tolist()) <= {0.0, 1.0}:
                self.binary_.append(c)
            else:
                lo, hi = np.percentile(ok, [cfg["clip_lo"], cfg["clip_hi"]])
                cl = np.clip(ok, lo, hi)
                sd = float(cl.std())
                if not np.isfinite(sd) or sd == 0.0:
                    self.dropped_[c] = f"hằng sau khi cắt đuôi [{cfg['clip_lo']},{cfg['clip_hi']}]%"
                    continue
                self.lo_[c], self.hi_[c] = float(lo), float(hi)
                self.mean_[c], self.std_[c] = float(cl.mean()), sd
                self.cont_.append(c)
            if np.isnan(v).any():
                self.isna_cols_.append(c)
        self.feature_names_ = self.binary_ + self.cont_ + [c + ISNA for c in self.isna_cols_]

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.columns:
            raise ValueError("Thứ tự/tên cột khi biến đổi khác lúc fit")
        n = len(X)
        out = np.empty((n, len(self.feature_names_)), dtype=np.float64)
        k = 0
        for c in self.binary_:
            v = X[c].to_numpy(dtype=np.float64)
            out[:, k] = np.where(np.isnan(v), 0.0, v)  # cột nhị phân thiếu: 0 + chỉ báo bên dưới (nếu cột có thiếu trong train)
            k += 1
        for c in self.cont_:
            v = X[c].to_numpy(dtype=np.float64)
            z = (np.clip(v, self.lo_[c], self.hi_[c]) - self.mean_[c]) / self.std_[c]
            out[:, k] = np.where(np.isnan(v), 0.0, z)  # NaN => trung bình train (z = 0); chỉ báo ghi lại việc thiếu
            k += 1
        for c in self.isna_cols_:
            out[:, k] = np.isnan(X[c].to_numpy(dtype=np.float64)).astype(np.float64)
            k += 1
        return out

    # ---- Model API -------------------------------------------------------------------------------------------
    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: Optional[pd.DataFrame],
            y_val: Optional[np.ndarray], cfg: dict[str, Any]) -> "LogisticModel":
        from sklearn.linear_model import LogisticRegression

        p = {**DEFAULT_CFG, **(cfg or {})}
        if not (0 <= p["clip_lo"] < p["clip_hi"] <= 100):
            raise ValueError("clip_lo/clip_hi phải là phân vị 0<=lo<hi<=100")
        y = np.asarray(y_train)
        if len(np.unique(y)) < 2:
            raise ValueError("Train chỉ có một lớp")
        # X_val cố ý KHÔNG dùng ở đây (không early stopping/không thống kê từ val)
        self._fit_prep(X_train, p)
        Z = self._transform(X_train)
        self.model = LogisticRegression(C=p["C"], max_iter=p["max_iter"], class_weight=p["class_weight"],
                                        solver="lbfgs", random_state=self.seed).fit(Z, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Gọi fit() trước")
        return self.model.predict_proba(self._transform(X))[:, 1]

    def coef_table(self) -> pd.DataFrame:
        """Hệ số trên thang đã chuẩn hoá (so sánh được giữa các cột liên tục); SPEC §4A: 'đọc hệ số'."""
        if self.model is None:
            raise RuntimeError("Gọi fit() trước")
        t = pd.DataFrame({"feature": self.feature_names_, "coef": self.model.coef_[0]})
        t["abs_coef"] = t["coef"].abs()
        return t.sort_values("abs_coef", ascending=False, ignore_index=True)
