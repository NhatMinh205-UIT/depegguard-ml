# -*- coding: utf-8 -*-
"""Baseline RQ3-E1 per-coin XGBoost: không dùng láng giềng, fallback khi coin thiếu dương, chạy qua runner."""
import numpy as np
import pytest

pytest.importorskip("xgboost")

from train_v2.common.folds import make_folds
from train_v2.common.make_synth_xy import make_synth_cell
from train_v2.common.runner import feature_columns, run_folds
from train_v2.graph import PerCoinXGBModel
from train_v2.graph.percoin_xgb import MIN_COIN_POS

FAST = dict(n_estimators=30)


@pytest.fixture(scope="module")
def cell():
    return make_synth_cell(n_days=400, horizon_h=24)


@pytest.fixture(scope="module")
def parts(cell):
    f = max(make_folds(cell, "loeo"), key=lambda f: len(f.train_idx))
    feats = feature_columns(cell)
    ctx = dict(coin=cell["coin"].to_numpy())
    return dict(ctx=ctx, Xtr=cell.iloc[f.train_idx][feats], ytr=cell["y"].to_numpy()[f.train_idx], Xte=cell.iloc[f.test_idx][feats])


def test_fit_predict_and_needs_context(parts):
    with pytest.raises(ValueError, match="__context"):
        PerCoinXGBModel(1).fit(parts["Xtr"], parts["ytr"], None, None, FAST)
    m = PerCoinXGBModel(1).fit(parts["Xtr"], parts["ytr"], None, None, {**FAST, "__context": parts["ctx"]})
    p = m.predict_proba(parts["Xte"])
    assert p.shape == (len(parts["Xte"]),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_coin_with_few_positives_falls_back_to_pooled(parts):
    y = parts["ytr"].copy()
    coins = parts["ctx"]["coin"][parts["Xtr"].index.to_numpy()]
    victim = sorted(set(coins))[0]
    pos = np.flatnonzero((coins == victim) & (y == 1))
    y[pos[MIN_COIN_POS - 1:]] = 0                       # còn < MIN_COIN_POS dương
    m = PerCoinXGBModel(1).fit(parts["Xtr"], y, None, None, {**FAST, "__context": parts["ctx"]})
    assert victim in m.fallback_coins_ and victim not in m.models_


def test_prediction_for_a_coin_ignores_other_coins_rows(parts):
    """Điểm của hàng chỉ phụ thuộc đặc trưng của chính hàng đó (và mô hình của coin) — không phụ thuộc hàng khác."""
    m = PerCoinXGBModel(1).fit(parts["Xtr"], parts["ytr"], None, None, {**FAST, "__context": parts["ctx"]})
    X = parts["Xte"]
    full = m.predict_proba(X)
    sub = m.predict_proba(X.iloc[::3])
    assert np.allclose(full[::3], sub)


@pytest.mark.slow
def test_runner_loeo(cell):
    oof = run_folds(cell, make_folds(cell, "loeo"), lambda s: PerCoinXGBModel(s), FAST)
    assert len(oof) > 0 and np.isfinite(oof["score"]).all()
