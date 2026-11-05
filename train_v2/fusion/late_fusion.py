# -*- coding: utf-8 -*-
"""
late_fusion.py — M4b: Late Fusion = stacking trên điểm OUT-OF-FOLD của các mô hình theo nhóm (SPEC §6).

Trong MỘT fold ngoài (LOEO) của runner, chỉ dùng hàng train:
  1. Mỗi nhóm g (A, B, C, D, E_macro, E_news) có một LightGBM nền (siêu tham số của M2) chỉ trên cột của nhóm g, huấn luyện trên
     các hàng train mà nhóm g CÓ MẶT (≥1 feature không-cờ khác NaN). Nhóm có < MIN_BASE_POS hàng dương như vậy bị BỎ (ghi vào `skipped_`).
  2. Điểm OOF của mô hình nền: chia hàng train thành K khối THỜI GIAN liền kề (theo số hàng); với mỗi khối, mô hình nền huấn luyện trên
     phần còn lại SAU KHI loại vùng [lo-(purge+embargo), hi+embargo] quanh khối (giống thiết kế fold ngoài: 24h+24h). Khối nào không đủ
     hàng dương để huấn luyện thì điểm OOF của khối đó là NaN (bị coi là "thiếu modality", xử lý như dưới).
  3. Meta-learner = LogisticModel (M1) trên logit(điểm OOF) của từng nhóm; nhóm thiếu ở hàng => NaN => M1 tự điền trung bình train +
     cột chỉ báo `__isna` (chiến lược thiếu-modality DUY NHẤT, tiền đăng ký, KHÔNG chọn trên validation — quyết định D12).
  4. Khi dự đoán (val/test): mô hình nền huấn luyện trên TOÀN BỘ train cho điểm nhóm có mặt; meta chấm điểm. Validation/test không bao giờ
     dùng để fit mô hình nền hay meta. Platt/θ do runner làm trên validation.
Meta-learner chỉ thấy điểm OOF => hệ số không bị thổi phồng bởi mô hình nền đã nhìn thấy nhãn của chính hàng đó.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from train_v2.classic.lgbm_model import LGBMModel
from train_v2.classic.logit_model import LogisticModel
from train_v2.common.folds import EMBARGO_H, PURGE_H
from train_v2.common.interfaces import Model
from train_v2.fusion.early_fusion import FLAG_SUFFIX, modality_columns, modality_present

INNER_K = 4
MIN_BASE_POS = 5
PROB_CLIP = 1e-6
META_PREFIX = "LF_"
_H = np.timedelta64(1, "h")


def _naive_ns(x) -> np.ndarray:
    s = pd.to_datetime(pd.Series(x).reset_index(drop=True), utc=True)
    return s.dt.tz_localize(None).to_numpy().astype("datetime64[ns]")


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, PROB_CLIP, 1 - PROB_CLIP)
    return np.log(q / (1 - q))


def inner_blocks(ts: np.ndarray, k: int) -> np.ndarray:
    """Gán mỗi hàng vào một trong k khối thời gian liền kề có số hàng gần bằng nhau. Cùng mốc thời gian => cùng khối."""
    order = np.argsort(ts, kind="stable")
    ranks = np.empty(len(ts), dtype=np.int64)
    ranks[order] = np.arange(len(ts))
    blk = np.minimum((ranks * k) // max(len(ts), 1), k - 1)
    # cùng mốc thời gian phải cùng khối (nhiều coin cùng giờ): lấy khối nhỏ nhất của mốc đó
    s = pd.Series(blk).groupby(pd.Series(ts)).transform("min").to_numpy()
    return s


def inner_train_mask(ts: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """Hàng được phép huấn luyện khi chấm khối `hold` (bool theo hàng): không thuộc khối và nằm ngoài vùng
    [lo-(purge+embargo), hi+embargo] quanh khối."""
    lo, hi = ts[hold].min(), ts[hold].max()
    bad = (ts >= lo - (PURGE_H + EMBARGO_H) * _H) & (ts <= hi + EMBARGO_H * _H)
    return ~bad & ~hold


class LateFusionModel(Model):
    name = "M4b_late_fusion"
    probabilistic = True
    needs_meta = True

    def __init__(self, seed: int, group_map: Mapping[str, str], inner_k: int = INNER_K) -> None:
        self.seed = int(seed)
        self.group_map = dict(group_map)
        self.inner_k = int(inner_k)
        self.input_columns_: list[str] = []
        self.group_cols_: dict[str, list[str]] = {}
        self.mod_cols_: dict[str, list[str]] = {}
        self.base_: dict[str, LGBMModel] = {}
        self.skipped_: dict[str, str] = {}
        self.meta_: Optional[LogisticModel] = None
        self.prior_: float = float("nan")
        self.degenerate_ = False
        self.oof_scores_: dict[str, np.ndarray] = {}  # điểm OOF mô hình nền theo nhóm (NaN = thiếu modality/khối không học được)
        self.inner_log_: list[dict] = []  # để test rò rỉ: vị trí hàng train/held-out của từng (nhóm, khối)

    # ---- tiện ích ------------------------------------------------------------------------------------------
    def _present(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        return {g: v.to_numpy() for g, v in modality_present(X, self.mod_cols_).items()}

    def _fit_base(self, g: str, X: pd.DataFrame, y: np.ndarray, rows: np.ndarray, cfg: dict, seed: int) -> Optional[LGBMModel]:
        yy = y[rows]
        if int(yy.sum()) < MIN_BASE_POS or int((yy == 0).sum()) < 1:
            return None
        return LGBMModel(seed).fit(X.iloc[rows][self.group_cols_[g]], yy, None, None, cfg)

    def _meta_matrix(self, scores: Mapping[str, np.ndarray], n: int) -> pd.DataFrame:
        return pd.DataFrame({META_PREFIX + g: _logit(scores[g]) for g in self.base_}, index=range(n))

    # ---- fit -----------------------------------------------------------------------------------------------
    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: Optional[pd.DataFrame],
            y_val: Optional[np.ndarray], cfg: dict[str, Any]) -> "LateFusionModel":
        cfg = dict(cfg or {})
        meta = cfg.pop("__meta_train", None)
        if meta is None:
            raise ValueError("LateFusionModel cần cfg['__meta_train'] (coin,event_ts,onset_ts của hàng train); dùng run_folds")
        if len(meta) != len(X_train):
            raise ValueError("__meta_train không khớp số hàng X_train")
        unknown = [c for c in X_train.columns if c not in self.group_map]
        if unknown:
            raise ValueError(f"Cột không có trong bản đồ nhóm (không đoán nhóm): {unknown[:5]}")
        base_cfg = {k: v for k, v in cfg.items() if not k.startswith("__")}
        X = X_train.reset_index(drop=True)
        y = np.asarray(y_train, dtype=np.int8)
        n = len(X)
        self.input_columns_ = list(X.columns)
        self.mod_cols_ = modality_columns(self.group_map, X.columns)
        self.group_cols_ = {g: sorted(c for c, gg in self.group_map.items() if gg == g and c in set(X.columns)) for g in self.mod_cols_}
        self.prior_ = float(y.mean()) if n else float("nan")
        pres = self._present(X)
        ts = _naive_ns(meta["event_ts"])
        blk = inner_blocks(ts, self.inner_k)

        # 1) mô hình nền trên toàn bộ train (dùng khi chấm val/test)
        full: dict[str, LGBMModel] = {}
        for gi, g in enumerate(self.mod_cols_):
            rows = np.flatnonzero(pres[g])
            m = self._fit_base(g, X, y, rows, base_cfg, self.seed + 101 * (gi + 1))
            if m is None:
                self.skipped_[g] = f"< {MIN_BASE_POS} hàng dương (hoặc không hàng âm) khi nhóm có mặt trong train"
            else:
                full[g] = m
        self.base_ = full
        if not full:
            self.degenerate_ = True  # không nhóm nào học được: trả về tần suất dương của train
            return self

        # 2) điểm OOF theo khối thời gian có purge/embargo
        oof = {g: np.full(n, np.nan) for g in full}
        for b in range(self.inner_k):
            hold = blk == b
            if not hold.any():
                continue
            ok = inner_train_mask(ts, hold)
            for gi, g in enumerate(full):
                tr_rows = np.flatnonzero(ok & pres[g])
                ho_rows = np.flatnonzero(hold & pres[g])
                self.inner_log_.append(dict(group=g, block=b, train_pos=tr_rows.copy(), hold_pos=ho_rows.copy()))
                if len(ho_rows) == 0:
                    continue
                m = self._fit_base(g, X, y, tr_rows, base_cfg, self.seed + 1000 * (b + 1) + 101 * (gi + 1))
                if m is None:
                    continue  # khối không đủ dương để học nền: OOF = NaN (coi như thiếu modality)
                oof[g][ho_rows] = m.predict_proba(X.iloc[ho_rows][self.group_cols_[g]])

        self.oof_scores_ = oof
        # 3) meta-learner trên điểm OOF
        Z = self._meta_matrix(oof, n)
        self.meta_ = LogisticModel(self.seed).fit(Z, y, None, None, {})
        return self

    # ---- predict -------------------------------------------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.input_columns_:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        if self.degenerate_:
            return np.full(len(X), self.prior_)
        Xr = X.reset_index(drop=True)
        pres = self._present(Xr)
        sc = {}
        for g, m in self.base_.items():
            p = np.full(len(Xr), np.nan)
            rows = np.flatnonzero(pres[g])
            if len(rows):
                p[rows] = m.predict_proba(Xr.iloc[rows][self.group_cols_[g]])
            sc[g] = p
        return self.meta_.predict_proba(self._meta_matrix(sc, len(Xr)))

    # ---- chẩn đoán -----------------------------------------------------------------------------------------
    def meta_weights(self) -> dict[str, float]:
        """Hệ số meta (thang chuẩn hoá của M1) theo nhóm; nhóm bị bỏ/không có hệ số => vắng mặt."""
        if self.meta_ is None or self.meta_.model is None:
            return {}
        coef = dict(zip(self.meta_.feature_names_, self.meta_.model.coef_.ravel().tolist()))
        return {k[len(META_PREFIX):]: v for k, v in coef.items() if k.startswith(META_PREFIX) and not k.endswith("__isna")}


def late_fusion_factory(group_map: Mapping[str, str], inner_k: int = INNER_K):
    gm = dict(group_map)
    return lambda seed: LateFusionModel(seed, gm, inner_k)
