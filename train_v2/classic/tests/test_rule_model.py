# -*- coding: utf-8 -*-
"""M0 (luật |A_dev_signed|): điểm, giá trị thiếu, không học, θ = vét cạn, θ không đụng test, đi qua runner + aggregate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from train_v2.classic.rule_model import MISSING_SCORE, RuleModel
from train_v2.common import paths
from train_v2.common.folds import make_folds
from train_v2.common.make_synth_xy import make_synth_cell
from train_v2.common.runner import feature_columns, run_folds, theta_from_val_negatives
from train_v2.metrics import aggregate as AG

ES = paths.load_eval_scoring()


@pytest.fixture(scope="module")
def world():
    cell = make_synth_cell(n_days=700, horizon_h=24)
    folds = make_folds(cell, "loeo")
    return cell, folds


def _X(vals):
    return pd.DataFrame({"A_dev_signed": np.asarray(vals, dtype=np.float64), "other": 1.0})


# ------------------------------------------------------------------ điểm của luật
def test_score_is_abs_deviation_and_missing_is_below_all():
    m = RuleModel().fit(_X([0.0]), np.array([0]), None, None, {})
    s = m.predict_proba(_X([-0.012, 0.003, 0.0, np.nan, -0.0004]))
    assert s[:3].tolist() == pytest.approx([0.012, 0.003, 0.0]) and s[4] == pytest.approx(0.0004)
    assert s[3] == MISSING_SCORE and MISSING_SCORE < 0 and m.n_missing_ == 1


def test_transform_options_and_validation():
    X = _X([-0.01, 0.02])
    neg = RuleModel().fit(X, np.array([0, 1]), None, None, {"transform": "neg"}).predict_proba(X)
    pos = RuleModel().fit(X, np.array([0, 1]), None, None, {"transform": "pos"}).predict_proba(X)
    assert neg.tolist() == pytest.approx([0.01, -0.02]) and pos.tolist() == pytest.approx([-0.01, 0.02])
    with pytest.raises(ValueError, match="transform"):
        RuleModel().fit(X, np.array([0, 1]), None, None, {"transform": "sqrt"})
    with pytest.raises(KeyError, match="A_dev_signed"):
        RuleModel().fit(X.drop(columns=["A_dev_signed"]), np.array([0, 1]), None, None, {})
    with pytest.raises(RuntimeError):
        RuleModel().predict_proba(X)
    with pytest.raises(ValueError, match="vô hạn"):
        RuleModel().fit(X, np.array([0, 1]), None, None, {}).predict_proba(_X([np.inf]))


def test_rule_learns_nothing_labels_are_ignored():
    X = _X(np.random.default_rng(0).normal(0, 0.01, 500))
    y1 = np.random.default_rng(1).integers(0, 2, 500)
    y2 = np.random.default_rng(2).integers(0, 2, 500)
    a = RuleModel().fit(X, y1, X, y1, {}).predict_proba(X)
    b = RuleModel().fit(X, y2, X, y2, {}).predict_proba(X)
    assert (a == b).all()


# ------------------------------------------------------------------ θ_rule = vét cạn trên validation
def _bruteforce(score, y):
    """Quét MỌI ngưỡng ứng viên; chọn ngưỡng có recall cao nhất với FPR <= 1% (ngưỡng nhỏ nhất khi hoà)."""
    neg, pos = score[y == 0], score[y == 1]
    best = (-1.0, None)
    for th in np.unique(score):
        if (neg >= th).mean() <= 0.01 + 1e-12:
            rec = (pos >= th).mean() if len(pos) else 0.0
            if rec > best[0] + 1e-15 or (abs(rec - best[0]) <= 1e-15 and th < best[1]):
                best = (rec, th)
    return best


def test_theta_equals_bruteforce_sweep(world):
    cell, folds = world
    oof = run_folds(cell, folds, RuleModel)
    by = {f.fold_id: f for f in folds}
    X = cell[feature_columns(cell)]
    checked = 0
    for fid, g in oof.groupby("fold_id"):
        f = by[fid]
        if len(f.val_idx) == 0:
            continue
        sv = RuleModel().fit(X, np.zeros(len(X)), None, None, {}).predict_proba(X.iloc[f.val_idx])
        yv = cell["y"].to_numpy()[f.val_idx]
        theta = g["theta"].iloc[0]
        neg = sv[yv == 0]
        assert (neg >= theta).mean() <= 0.01 + 1e-12           # FPR trên validation không vượt 1%
        rec_runner = (sv[yv == 1] >= theta).mean() if yv.sum() else 0.0
        rec_best, th_best = _bruteforce(sv, yv)
        assert rec_runner == pytest.approx(rec_best)            # không có ngưỡng nào hơn mà vẫn FPR <= 1%
        checked += 1
    assert checked >= 5


def test_theta_is_tie_safe():
    s = np.array([0.0] * 90 + [0.5] * 10)       # 10% âm trùng điểm 0.5: không thể bắn ở 0.5 mà FPR <= 1%
    y = np.zeros(100, int)
    th = theta_from_val_negatives(s, y, 0.01)
    assert (s >= th).mean() <= 0.01 and th > 0.5


# ------------------------------------------------------------------ không đụng test, không Platt
def test_theta_does_not_depend_on_test_labels(world):
    cell, folds = world
    base = run_folds(cell, folds, RuleModel)
    c2 = cell.copy(); c2.attrs = cell.attrs
    f0 = folds[0]
    y = c2["y"].to_numpy().copy()
    y[f0.test_idx] = np.random.default_rng(3).integers(0, 2, len(f0.test_idx))   # đổi nhãn TEST của fold 0
    c2["y"] = y
    alt = run_folds(c2, folds, RuleModel)
    t0 = base[base["fold_id"] == f0.fold_id]["theta"].iloc[0]
    t1 = alt[alt["fold_id"] == f0.fold_id]["theta"].iloc[0]
    assert t0 == t1


def test_runner_does_not_calibrate_rule_scores(world):
    cell, folds = world
    oof = run_folds(cell, folds, RuleModel)
    assert not oof["calibrated"].any()
    raw = np.abs(cell["A_dev_signed"].to_numpy(dtype=np.float64))[oof["row"].to_numpy()]
    raw = np.where(np.isnan(raw), MISSING_SCORE, raw)
    assert np.array_equal(oof["score"].to_numpy(), raw)       # điểm trong OOF = |dev| thô
    alert = oof["score"] >= oof["theta"]
    assert (alert == (raw >= oof["theta"])).all()             # bắn đúng khi |dev| >= θ_rule


def test_missing_rows_never_alert(world):
    cell, folds = world
    oof = run_folds(cell, folds, RuleModel)
    miss = cell["A_dev_signed"].isna().to_numpy()[oof["row"].to_numpy()]
    assert miss.sum() > 0 and not (oof.loc[miss, "score"] >= oof.loc[miss, "theta"]).any()


# ------------------------------------------------------------------ qua aggregate (probabilistic=False)
def test_rule_oof_aggregates_without_probability_metrics(world):
    cell, folds = world
    oof = run_folds(cell, folds, RuleModel)
    r = AG.aggregate_oof(oof, cell.attrs["events"], horizon_h=24, n_boot=40, probabilistic=False)
    assert "brier" not in r["metrics"] and "ece" not in r["metrics"] and r["reliability"] is None
    prev = r["metrics"]["prevalence"]["point"]
    assert r["metrics"]["pr_auc"]["point"] > 2 * prev                 # tín hiệu giả có thật trong |dev|
    assert r["metrics"]["fpr_realized_fpr1"]["point"] < 0.05         # FPR thực tế quanh mục tiêu, không phình
    assert r["metrics"]["pr_auc"]["point"] == ES.pr_auc(oof["y"], oof["score"])
