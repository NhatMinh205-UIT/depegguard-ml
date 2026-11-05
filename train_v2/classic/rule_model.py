# -*- coding: utf-8 -*-
"""
rule_model.py — M0: luật cơ sở (SPEC §4). KHÔNG HỌC GÌ.

    Rule(t) = 1 nếu |A_dev_signed(t)| >= θ_rule, ngược lại 0        (A_dev_signed = P_t - 1, tỷ lệ)

Điểm của M0 chính là |A_dev_signed|. Ngưỡng θ_rule do `runner.run_folds` chọn trên hàng ÂM của validation
(nhỏ nhất sao cho FPR <= 1%, tie-safe) rồi đóng băng khi chấm test. Với một điểm số đơn điệu, ngưỡng nhỏ nhất thoả
FPR <= 1% cũng là ngưỡng cho Recall cao nhất tại FPR <= 1%, nên đó đúng là "quét θ_rule để tối ưu Recall@FPR=1%"
mà SPEC §4 yêu cầu (test `test_theta_equals_bruteforce_sweep` chứng minh bằng vét cạn).

Quy ước cố định (tiền đăng ký, không chỉnh sau khi thấy kết quả):
  - `probabilistic = False`: runner không hiệu chỉnh Platt; aggregate_oof(probabilistic=False) bỏ Brier/ECE.
  - Thiếu A_dev_signed => luật không thể bắn => điểm = -1 (thấp hơn mọi |dev| >= 0). Đây KHÔNG phải điền 0 vào dữ liệu:
    điểm -1 nằm ngoài miền giá trị thật và không bao giờ >= θ (θ >= 0). Số hàng thiếu được báo trong `n_missing_`.
  - `transform`: "abs" (SPEC, mặc định, chính) | "neg" (= -dev: chỉ bắn khi dưới peg; dùng cho chiều down) |
    "pos" (= +dev; chiều up). "neg"/"pos" KHÔNG phải baseline chính; chỉ được dùng nếu Minh đăng ký thêm trước khi có kết quả thật.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from train_v2.common.interfaces import Model

DEFAULT_CFG: dict[str, Any] = dict(column="A_dev_signed", transform="abs")
MISSING_SCORE = -1.0
_TRANSFORMS = {"abs": np.abs, "neg": np.negative, "pos": lambda v: v}

# Tiền đăng ký (SPEC §4, D7 đã duyệt 2026-11-04):
#   - M0 là baseline chính, dùng "abs" cho mọi chiều (đúng chữ SPEC §4).
#   - M0-dir là baseline phụ, dùng "neg" cho `down` (cảnh báo khi P_t < 1-θ_rule) và "pos" cho `up`.
# Hai biến thể dùng cùng θ chọn trên validation; report cạnh M0 ở MỌI bảng, không được chọn bản tốt hơn sau khi thấy test.
REGISTERED: dict[str, dict] = {
    "M0":          {"transform": "abs", "doc": "SPEC §4 baseline chính |A_dev_signed| ≥ θ_rule"},
    "M0_dir_down": {"transform": "neg", "doc": "D7 phụ: cảnh báo khi A_dev_signed ≤ -θ_rule (dưới peg)"},
    "M0_dir_up":   {"transform": "pos", "doc": "D7 phụ:  cảnh báo khi A_dev_signed ≥ θ_rule (trên peg)"},
}



class RuleModel(Model):
    name = "M0_rule"
    probabilistic = False

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.cfg: dict[str, Any] = dict(DEFAULT_CFG)
        self.n_missing_ = 0
        self.fitted_ = False

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, X_val: Optional[pd.DataFrame],
            y_val: Optional[np.ndarray], cfg: dict[str, Any]) -> "RuleModel":
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        if self.cfg["transform"] not in _TRANSFORMS:
            raise ValueError(f"transform phải thuộc {sorted(_TRANSFORMS)}, nhận {self.cfg['transform']!r}")
        if self.cfg["column"] not in X_train.columns:
            raise KeyError(f"M0 cần cột {self.cfg['column']!r} trong feature (allowlist) nhưng không có")
        self.fitted_ = True  # không học tham số nào; X_train/y_train/X_val/y_val cố ý không dùng
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Trả về ĐIỂM của luật (không phải xác suất), cùng thứ tự hàng với X."""
        if not self.fitted_:
            raise RuntimeError("Gọi fit() trước")
        v = X[self.cfg["column"]].to_numpy(dtype=np.float64)
        nan = np.isnan(v)
        s = _TRANSFORMS[self.cfg["transform"]](v)
        s = np.where(nan, MISSING_SCORE, s)
        self.n_missing_ = int(nan.sum())
        if np.isinf(s).any():
            raise ValueError("A_dev_signed có giá trị vô hạn")
        return s


def rule_factory(variant: str = "M0"):
    """Trả về `factory(seed)` tạo mô hình RuleModel đã đóng băng transform theo biến thể đăng ký.
    Dùng để chạy M0 và M0_dir_down CẠNH nhau trên cùng ô (runner gọi factory(seed) rồi fit(cfg={}))."""
    if variant not in REGISTERED:
        raise KeyError(f"Biến thể {variant!r} không đăng ký; chọn từ {sorted(REGISTERED)}")
    transform = REGISTERED[variant]["transform"]

    class _R(RuleModel):
        name = variant
        def fit(self, X_train, y_train, X_val, y_val, cfg):  # type: ignore[override]
            return super().fit(X_train, y_train, X_val, y_val, {**(cfg or {}), "transform": transform})  # biến thể đăng ký ưu tiên transform
    _R.__name__ = f"Rule_{variant}"
    return _R
