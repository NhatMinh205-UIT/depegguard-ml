# -*- coding: utf-8 -*-
"""M1 (Logistic): tiền xử lý chỉ từ train (không rò rỉ), NaN không bị điền 0 thô, cắt đuôi, cột nhị phân, tín hiệu, đối chứng."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from train_v2.classic.logit_model import ISNA, LogisticModel
from train_v2.common import paths
from train_v2.common.folds import make_folds
from train_v2.common.make_synth_xy import make_synth_cell
from train_v2.common.runner import feature_columns, run_folds, summarize_oof

ES = paths.load_eval_scoring()


def _frame(n=4000, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({
        "x1": r.normal(5.0, 2.0, n),                      # trung bình != 0 (để phân biệt NaN->mean với NaN->0)
        "x2": r.normal(0, 1, n),
        "flag_missing": (r.random(n) < 0.3).astype(float),  # cột nhị phân
        "const": 3.0,
        "allnan": np.nan,
        "sparse": np.where(r.random(n) < 0.0005, 1e6, 0.0),   # 99.9% là 0 => hằng sau khi cắt đuôi
    })
    X.loc[r.random(n) < 0.2, "x1"] = np.nan
    y = (r.random(n) < 1 / (1 + np.exp(-(1.5 * (X["x2"] - 1) + 0.4 * X["flag_missing"] - 3.0)))).astype(int)
    return X, y.to_numpy()


# ------------------------------------------------------------------ tiền xử lý
def test_dropped_columns_and_indicators():
    X, y = _frame()
    m = LogisticModel(1).fit(X, y, None, None, {})
    assert set(m.dropped_) == {"const", "allnan", "sparse"}
    assert "flag_missing" in m.binary_ and "flag_missing" not in m.cont_
    assert m.isna_cols_ == ["x1"] and "x1" + ISNA in m.feature_names_
    p = m.predict_proba(X)
    assert np.isfinite(p).all() and ((0 < p) & (p < 1)).all()


def test_nan_is_imputed_with_train_mean_not_raw_zero():
    X, y = _frame()
    m = LogisticModel(1).fit(X, y, None, None, {})
    row = X.iloc[:1].copy()
    nan_row, zero_row = row.copy(), row.copy()
    nan_row["x1"], zero_row["x1"] = np.nan, 0.0
    Zn, Zz = m._transform(nan_row), m._transform(zero_row)
    j = m.feature_names_.index("x1")
    assert Zn[0, j] == 0.0                          # trung bình train (đã cắt) -> z = 0
    assert Zz[0, j] < -1.5                          # giá trị thật 0 nằm xa trung bình (~5): KHÔNG bị coi là thiếu
    assert Zn[0, m.feature_names_.index("x1" + ISNA)] == 1.0 and Zz[0, m.feature_names_.index("x1" + ISNA)] == 0.0


def test_clipping_uses_train_percentiles_and_tames_explosions():
    X, y = _frame()
    X.loc[X.index[:3], "x2"] = [1e8, -1e8, 5e7]     # cột "nổ" trong train
    m = LogisticModel(1).fit(X, y, None, None, {})
    assert m.hi_["x2"] < 10 and m.lo_["x2"] > -10   # biên là phân vị train, không bị 1e8 kéo
    t = X.iloc[:1].copy(); t2 = t.copy()
    t["x2"], t2["x2"] = 1e12, m.hi_["x2"]
    assert m.predict_proba(t)[0] == pytest.approx(m.predict_proba(t2)[0])   # test ngoài biên bị cắt về biên train
    assert np.isfinite(m.predict_proba(X)).all()


def test_binary_columns_are_not_standardised():
    X, y = _frame()
    m = LogisticModel(1).fit(X, y, None, None, {})
    Z = m._transform(X)
    j = m.feature_names_.index("flag_missing")
    assert np.array_equal(Z[:, j], X["flag_missing"].to_numpy())


# ------------------------------------------------------------------ KHÔNG RÒ RỈ
def test_stats_come_from_train_only():
    X, y = _frame()
    tr, te = X.iloc[:3000], X.iloc[3000:].copy()
    a = LogisticModel(1).fit(tr, y[:3000], te, y[3000:], {})
    te2 = te.copy(); te2["x1"] = 1e9; te2["x2"] = -1e9                 # phá nát val/test
    b = LogisticModel(1).fit(tr, y[:3000], te2, y[3000:], {})
    assert a.mean_ == b.mean_ and a.lo_ == b.lo_ and a.hi_ == b.hi_ and a.std_ == b.std_
    assert np.array_equal(a.model.coef_, b.model.coef_)                # X_val không ảnh hưởng gì tới việc học


def test_row_independence_no_batch_statistics():
    X, y = _frame()
    m = LogisticModel(1).fit(X.iloc[:3000], y[:3000], None, None, {})
    te = X.iloc[3000:]
    full = m.predict_proba(te)
    part = m.predict_proba(te.iloc[10:20])
    assert np.array_equal(full[10:20], part)                            # điểm một hàng không phụ thuộc hàng khác


def test_fault_injection_leaky_variant_is_detected():
    """Tiêm lỗi: bản 'rò rỉ' fit thống kê trên train+test phải cho thống kê KHÁC => các test trên có khả năng bắt lỗi."""
    class Leaky(LogisticModel):
        def fit(self, X_train, y_train, X_val, y_val, cfg):
            from sklearn.linear_model import LogisticRegression
            both = pd.concat([X_train, X_val])
            self._fit_prep(both, {**__import__("train_v2.classic.logit_model", fromlist=["DEFAULT_CFG"]).DEFAULT_CFG, **(cfg or {})})
            self.model = LogisticRegression(max_iter=500).fit(self._transform(X_train), y_train)
            return self

    X, y = _frame()
    tr, te = X.iloc[:3000], X.iloc[3000:].copy()
    te["x2"] = te["x2"] + 50.0                                         # test lệch phân phối
    clean = LogisticModel(1).fit(tr, y[:3000], te, y[3000:], {})
    leaky = Leaky(1).fit(tr, y[:3000], te, y[3000:], {})
    assert clean.mean_["x2"] != leaky.mean_["x2"]


# ------------------------------------------------------------------ lỗi đầu vào
def test_bad_inputs_raise():
    X, y = _frame()
    m = LogisticModel(1).fit(X, y, None, None, {})
    with pytest.raises(ValueError, match="cột"):
        m.predict_proba(X[["x2", "x1"] + [c for c in X.columns if c not in ("x1", "x2")]])
    with pytest.raises(ValueError, match="một lớp"):
        LogisticModel(1).fit(X, np.zeros(len(X), int), None, None, {})
    with pytest.raises(ValueError, match="phân vị"):
        LogisticModel(1).fit(X, y, None, None, {"clip_lo": 99, "clip_hi": 1})
    Xi = X.copy(); Xi.loc[0, "x2"] = np.inf
    with pytest.raises(ValueError, match="vô hạn"):
        LogisticModel(1).fit(Xi, y, None, None, {})
    with pytest.raises(RuntimeError):
        LogisticModel(1).predict_proba(X)


def test_deterministic_and_coef_table():
    X, y = _frame()
    a = LogisticModel(7).fit(X, y, None, None, {}); b = LogisticModel(7).fit(X, y, None, None, {})
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    t = a.coef_table()
    assert t["abs_coef"].is_monotonic_decreasing and t.iloc[0]["feature"] == "x2"   # x2 là cột mang tín hiệu


# ------------------------------------------------------------------ qua runner trên dữ liệu giả
@pytest.fixture(scope="module")
def world():
    cell = make_synth_cell(n_days=700, horizon_h=24)
    return cell, make_folds(cell, "loeo")


def test_signal_recovered_and_no_convergence_warning(world):
    cell, folds = world
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                  # ConvergenceWarning => lỗi
        oof = run_folds(cell, folds, LogisticModel)
    r = summarize_oof(oof)
    assert r["pr_auc_over_prevalence"] > 4
    assert oof["calibrated"].mean() > 0.9


def test_shuffled_labels_collapse(world):
    cell, folds = world
    real = summarize_oof(run_folds(cell, folds, LogisticModel))
    shuf = summarize_oof(run_folds(cell, folds, LogisticModel, permute_train_labels=True))
    assert shuf["pr_auc_over_prevalence"] < 0.4 * real["pr_auc_over_prevalence"] and shuf["pr_auc_over_prevalence"] < 3


def test_runner_keeps_nan_for_model_input(world):
    """Runner đưa NaN nguyên vẹn cho mô hình (cây cần NaN); chỉ M1 tự xử lý trong fit()."""
    cell, _ = world
    assert cell[feature_columns(cell)].isna().any().any()
