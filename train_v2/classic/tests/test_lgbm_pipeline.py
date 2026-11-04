# -*- coding: utf-8 -*-
"""Đường ống LightGBM end-to-end trên dữ liệu GIẢ (có đáp án biết trước)."""
import numpy as np
import pytest

from train_v2.classic.lgbm_model import LGBMModel
from train_v2.common.folds import make_folds, validate_folds
from train_v2.common.make_synth_xy import make_synth_cell
from train_v2.common.runner import feature_columns, run_folds, summarize_oof, theta_from_val_negatives

pytest.importorskip("lightgbm")
FAST = dict(n_estimators=60)


@pytest.fixture(scope="module")
def cell():
    return make_synth_cell(n_days=800, horizon_h=24)


@pytest.fixture(scope="module")
def folds(cell):
    f = make_folds(cell, "loeo")
    assert validate_folds(cell, f) == []
    return f


@pytest.fixture(scope="module")
def oof(cell, folds):
    return run_folds(cell, folds, LGBMModel, FAST)


def test_real_signal_beats_prevalence(oof):
    r = summarize_oof(oof)
    assert r["pr_auc_over_prevalence"] > 5
    assert r["event_recall_at_theta"] > 0.5


def test_shuffled_labels_collapse_to_chance(cell, folds, oof):
    r_real = summarize_oof(oof)
    r_shuf = summarize_oof(run_folds(cell, folds, LGBMModel, FAST, permute_train_labels=True))
    assert r_shuf["pr_auc_over_prevalence"] < 3
    assert r_real["pr_auc_over_prevalence"] > 3 * r_shuf["pr_auc_over_prevalence"]


def test_each_test_row_scored_once_per_fold_and_inside_test(cell, folds, oof):
    by = {f.fold_id: set(f.test_idx.tolist()) for f in folds}
    for fid, g in oof.groupby("fold_id"):
        assert len(g) == len(g["row"].unique())
        assert set(g["row"]) == by[fid]


def test_theta_uses_validation_negatives_only(oof):
    # theta là hằng số trong mỗi fold và FPR thực tại theta trên OOF gần 1% (không dò bằng test)
    assert (oof.groupby("fold_id")["theta"].nunique() <= 1).all()
    r = summarize_oof(oof)
    assert r["fpr_at_theta"] < 0.05


def test_theta_function_exact():
    s = np.r_[np.linspace(0, 1, 1000), 5.0]
    y = np.r_[np.zeros(1000), 1]
    th = theta_from_val_negatives(s, y, 0.01)
    assert (s[:1000] >= th).mean() <= 0.01 and (s[:1000] >= th).mean() > 0.005


def test_theta_with_heavy_ties_never_exceeds_target():
    s = np.r_[np.zeros(900), np.full(100, 0.5), 9.0]  # 10% hàng âm trùng điểm 0.5
    y = np.r_[np.zeros(1000), 1]
    th = theta_from_val_negatives(s, y, 0.01)
    assert (s[:1000] >= th).mean() <= 0.01


def test_features_exclude_meta(cell):
    assert not {"coin", "event_ts", "y", "onset_ts"} & set(feature_columns(cell))


def test_predict_requires_same_columns(cell):
    m = LGBMModel(1).fit(cell[feature_columns(cell)].iloc[:5000], cell["y"].to_numpy()[:5000].clip(0, 1), None, None, FAST)
    with pytest.raises(ValueError):
        m.predict_proba(cell[feature_columns(cell)[::-1]].iloc[:10])
