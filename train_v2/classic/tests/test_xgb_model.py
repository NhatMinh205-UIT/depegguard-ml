# -*- coding: utf-8 -*-
"""M2′ (XGBoost): NaN giữ nguyên, không early stopping, tái lập, tín hiệu thật, nhãn xáo trộn, gần M2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.classic.xgb_model import DEFAULT_CFG, XGBModel  # noqa: E402
from train_v2.common.folds import make_folds  # noqa: E402
from train_v2.common.make_synth_xy import make_synth_cell  # noqa: E402
from train_v2.common.runner import run_folds, summarize_oof  # noqa: E402


def test_nan_is_a_value_not_zero():
    """Thiếu dữ liệu mang tín hiệu (dương hay thiếu x): dự đoán cho NaN phải khác dự đoán cho x = 0 (không bị điền 0)."""
    r = np.random.default_rng(0)
    n = 6000
    y = (r.random(n) < 0.15).astype(int)
    x = r.normal(0, 1, n)
    x[(y == 1) & (r.random(n) < 0.9)] = np.nan
    X = pd.DataFrame({"x": x, "z": r.normal(0, 1, n)})
    m = XGBModel(1).fit(X, y, None, None, {})
    p_nan = m.predict_proba(pd.DataFrame({"x": [np.nan], "z": [0.0]}))[0]
    p_zero = m.predict_proba(pd.DataFrame({"x": [0.0], "z": [0.0]}))[0]
    assert p_nan > 3 * p_zero and p_nan > 0.5


def test_val_is_ignored_and_no_early_stopping():
    r = np.random.default_rng(1)
    X = pd.DataFrame(r.normal(size=(3000, 4)), columns=list("abcd"))
    y = (r.random(3000) < 0.1).astype(int)
    a = XGBModel(3).fit(X, y, X.iloc[:500], y[:500], {"n_estimators": 60})
    b = XGBModel(3).fit(X, y, X.iloc[:500] * 1e6, 1 - y[:500], {"n_estimators": 60})   # validation phá nát
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
    assert a.model.get_booster().num_boosted_rounds() == 60                            # đủ số cây đã đăng ký


def test_deterministic_and_column_check():
    r = np.random.default_rng(2)
    X = pd.DataFrame(r.normal(size=(2000, 3)), columns=list("abc"))
    y = (X["a"] + r.normal(size=2000) > 1.5).astype(int).to_numpy()
    a = XGBModel(5).fit(X, y, None, None, {"n_estimators": 40}).predict_proba(X)
    b = XGBModel(5).fit(X, y, None, None, {"n_estimators": 40}).predict_proba(X)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="cột"):
        XGBModel(5).fit(X, y, None, None, {"n_estimators": 10}).predict_proba(X[["b", "a", "c"]])
    with pytest.raises(ValueError, match="một lớp"):
        XGBModel(5).fit(X, np.zeros(2000, int), None, None, {})
    with pytest.raises(RuntimeError):
        XGBModel(5).predict_proba(X)


def test_capacity_matches_m2_documented_defaults():
    assert DEFAULT_CFG["n_estimators"] == 200 and DEFAULT_CFG["max_depth"] == 4 and DEFAULT_CFG["learning_rate"] == 0.05


@pytest.fixture(scope="module")
def world():
    cell = make_synth_cell(n_days=700, horizon_h=24)
    return cell, make_folds(cell, "loeo")


def test_signal_shuffle_and_close_to_m2(world):
    cell, folds = world
    real = summarize_oof(run_folds(cell, folds, XGBModel, dict(n_estimators=80)))
    shuf = summarize_oof(run_folds(cell, folds, XGBModel, dict(n_estimators=80), permute_train_labels=True))
    m2 = summarize_oof(run_folds(cell, folds, LGBMModel, dict(n_estimators=80)))
    assert real["pr_auc_over_prevalence"] > 4
    assert shuf["pr_auc_over_prevalence"] < 0.4 * real["pr_auc_over_prevalence"]
    assert abs(real["pr_auc_pooled"] - m2["pr_auc_pooled"]) < 0.1        # cùng họ cây, dung lượng tương đương => gần nhau
