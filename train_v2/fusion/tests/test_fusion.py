# -*- coding: utf-8 -*-
"""M4a Early Fusion và M4b Late Fusion trên dữ liệu GIẢ: ngữ nghĩa chỉ báo, OOF không rò rỉ, thiếu modality, runner."""
import numpy as np
import pandas as pd
import pytest

from train_v2.classic.lgbm_model import LGBMModel
from train_v2.common.folds import EMBARGO_H, PURGE_H, make_folds, validate_folds
from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell
from train_v2.common.runner import feature_columns, run_folds, summarize_oof
from train_v2.fusion import EarlyFusionModel, LateFusionModel, early_fusion_factory, late_fusion_factory
from train_v2.fusion import late_fusion as LF
from train_v2.fusion.early_fusion import HAS_PREFIX, modality_columns, modality_present

pytest.importorskip("lightgbm")
FAST = dict(n_estimators=40)
_H = np.timedelta64(1, "h")


@pytest.fixture(scope="module")
def cell():
    return make_synth_cell(n_days=600, horizon_h=24)


@pytest.fixture(scope="module")
def folds(cell):
    f = make_folds(cell, "loeo")
    assert validate_folds(cell, f) == []
    return f


@pytest.fixture(scope="module")
def train_parts(cell, folds):
    f = max(folds, key=lambda f: len(f.train_idx))
    feats = feature_columns(cell)
    tr = cell.iloc[f.train_idx]
    return dict(fold=f, X=tr[feats], y=tr["y"].to_numpy(), meta=tr[["coin", "event_ts", "onset_ts"]].reset_index(drop=True),
                Xte=cell.iloc[f.test_idx][feats], feats=feats)


@pytest.fixture(scope="module")
def late(train_parts):
    p = train_parts
    return LateFusionModel(7, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, {**FAST, "__meta_train": p["meta"]})


# ------------------------------------------------------------------ chỉ báo modality
def test_modality_columns_exclude_flags_and_include_extra_groups():
    gm = {**SYNTH_GROUP_MAP, "A_zscore_missing": "A"}
    cols = list(gm)
    mc = modality_columns(gm, cols)
    assert "A_zscore_missing" not in mc["A"]
    assert set(mc) == {"A", "B", "C", "D", "E_macro", "E_news", "N"}
    assert list(mc)[:6] == ["A", "B", "C", "D", "E_macro", "E_news"]  # thứ tự SPEC trước, nhóm lạ sau


def test_presence_is_rowwise_any_nonnan_and_ignores_flag_columns():
    gm = {"a1": "A", "a2": "A", "a1_missing": "A", "b1": "B"}
    X = pd.DataFrame({"a1": [np.nan, 1.0, np.nan], "a2": [np.nan, np.nan, 2.0], "a1_missing": [1.0, 0.0, 1.0],
                      "b1": [np.nan, np.nan, 3.0]})
    pres = modality_present(X, modality_columns(gm, X.columns))
    assert pres["A"].tolist() == [False, True, True]     # cờ _missing (luôn khác NaN) không làm nhóm "có mặt"
    assert pres["B"].tolist() == [False, False, True]


def test_early_fusion_adds_one_indicator_per_group_and_keeps_nan(train_parts):
    p = train_parts
    m = EarlyFusionModel(3, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, FAST)
    aug = m._augment(p["Xte"])
    added = [c for c in aug.columns if c.startswith(HAS_PREFIX)]
    assert sorted(added) == sorted(HAS_PREFIX + g for g in ("A", "B", "C", "D", "E_macro", "E_news", "N"))
    assert aug.shape[1] == p["Xte"].shape[1] + 7
    assert aug[p["feats"]].equals(p["Xte"])                                    # cột gốc không bị đổi/điền
    assert aug.loc[p["Xte"]["E_news_tone"].isna() & p["Xte"]["E_news_count"].isna(), HAS_PREFIX + "E_news"].eq(0).all()
    assert np.isnan(m.predict_proba(p["Xte"])).sum() == 0


def test_early_fusion_rejects_unknown_columns_and_changed_order(train_parts):
    p = train_parts
    with pytest.raises(ValueError, match="bản đồ nhóm"):
        EarlyFusionModel(1, {k: v for k, v in SYNTH_GROUP_MAP.items() if k != "A_imb"}).fit(p["X"], p["y"], None, None, FAST)
    m = EarlyFusionModel(1, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, FAST)
    with pytest.raises(ValueError, match="Thứ tự"):
        m.predict_proba(p["Xte"][p["feats"][::-1]])


def test_early_fusion_ignores_val_and_is_deterministic(train_parts):
    p = train_parts
    a = EarlyFusionModel(5, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, FAST).predict_proba(p["Xte"])
    b = EarlyFusionModel(5, SYNTH_GROUP_MAP).fit(p["X"], p["y"], p["Xte"], np.zeros(len(p["Xte"]), int), FAST).predict_proba(p["Xte"])
    assert np.array_equal(a, b)


# ------------------------------------------------------------------ khối thời gian bên trong (late)
def test_inner_blocks_same_timestamp_same_block_and_balanced():
    ts = np.repeat(pd.date_range("2024-01-01", periods=400, freq="h").to_numpy().astype("datetime64[ns]"), 3)
    blk = LF.inner_blocks(ts, 4)
    assert set(blk) == {0, 1, 2, 3}
    assert (pd.Series(blk).groupby(pd.Series(ts)).nunique() == 1).all()
    sizes = np.bincount(blk)
    assert sizes.max() - sizes.min() <= 3 * 3
    assert (np.diff(blk[np.argsort(ts, kind="stable")]) >= 0).all()      # khối liền kề theo thời gian


def test_inner_train_mask_applies_purge_and_embargo_exactly():
    ts = pd.date_range("2024-01-01", periods=24 * 30, freq="h").to_numpy().astype("datetime64[ns]")
    hold = (ts >= ts[200]) & (ts <= ts[300])
    ok = LF.inner_train_mask(ts, hold)
    lo, hi = ts[200], ts[300]
    assert not ok[hold].any()
    assert not ok[(ts >= lo - (PURGE_H + EMBARGO_H) * _H) & (ts <= hi + EMBARGO_H * _H)].any()
    assert ok[ts < lo - (PURGE_H + EMBARGO_H) * _H - _H].all()
    assert ok[ts > hi + EMBARGO_H * _H].all()


def test_late_inner_oof_never_trains_on_heldout_or_inside_purge_zone(late, train_parts):
    ts = LF._naive_ns(train_parts["meta"]["event_ts"])
    assert late.inner_log_, "phải có nhật ký khối trong"
    for e in late.inner_log_:
        tr, ho = e["train_pos"], e["hold_pos"]
        assert len(np.intersect1d(tr, ho)) == 0
        if len(ho) and len(tr):
            lo, hi = ts[ho].min(), ts[ho].max()
            # khối là liền kề theo thời gian nhưng theo-nhóm chỉ giữ hàng "có mặt"; vùng loại tính trên cả khối
            assert not (((ts[tr] >= lo - (PURGE_H + EMBARGO_H) * _H) & (ts[tr] <= hi + EMBARGO_H * _H)).any())
    assert {e["block"] for e in late.inner_log_} == set(range(late.inner_k))


def test_late_oof_score_of_a_row_does_not_depend_on_labels_of_its_own_block(train_parts):
    """Đổi (hoán vị) nhãn của các hàng trong khối 0 => điểm OOF của khối 0 không đổi (mô hình nền không thấy nhãn khối đó)."""
    p = train_parts
    cfg = {**FAST, "__meta_train": p["meta"]}
    a = LateFusionModel(11, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, dict(cfg))
    ts = LF._naive_ns(p["meta"]["event_ts"])
    blk0 = LF.inner_blocks(ts, a.inner_k) == 0
    y2 = p["y"].copy()
    y2[blk0] = np.random.default_rng(0).permutation(y2[blk0])
    assert (y2 != p["y"]).any()
    b = LateFusionModel(11, SYNTH_GROUP_MAP).fit(p["X"], y2, None, None, dict(cfg))
    assert set(a.oof_scores_) == set(b.oof_scores_)
    for g in a.oof_scores_:
        assert np.array_equal(a.oof_scores_[g][blk0], b.oof_scores_[g][blk0], equal_nan=True), g
    assert any(not np.array_equal(a.oof_scores_[g][~blk0], b.oof_scores_[g][~blk0], equal_nan=True) for g in a.oof_scores_)  # đối chứng


def test_stacking_in_sample_would_inflate_noise_group_oof_does_not(late, train_parts):
    """Lỗi cố ý: nếu dùng điểm TRONG MẪU của mô hình nền, nhóm nhiễu 'N' trông có tín hiệu; OOF thì không."""
    from train_v2.classic.logit_model import LogisticModel
    from sklearn.metrics import roc_auc_score

    p = train_parts
    y = p["y"]
    cols = late.group_cols_["N"]
    pres = ~p["X"][cols].isna().all(axis=1).to_numpy()
    insample = late.base_["N"].predict_proba(p["X"][cols].reset_index(drop=True))
    oof = late.oof_scores_["N"]
    ok = pres & ~np.isnan(oof)
    auc_in, auc_oof = roc_auc_score(y[ok], insample[ok]), roc_auc_score(y[ok], oof[ok])
    assert auc_in > auc_oof + 0.05
    assert abs(auc_oof - 0.5) < 0.12


def test_meta_weights_signal_group_beats_noise_group(late):
    w = late.meta_weights()
    assert "A" in w and "N" in w
    assert w["A"] > 0.5
    assert w["A"] > 3 * abs(w["N"])


# ------------------------------------------------------------------ thiếu modality / suy biến
def test_group_without_enough_positives_is_skipped_and_prediction_still_works(train_parts):
    p = train_parts
    X = p["X"].copy()
    news = [c for c, g in SYNTH_GROUP_MAP.items() if g == "E_news"]
    X[news] = np.nan                                                    # nhóm tin hoàn toàn vắng trong train
    m = LateFusionModel(2, SYNTH_GROUP_MAP).fit(X, p["y"], None, None, {**FAST, "__meta_train": p["meta"]})
    assert "E_news" in m.skipped_ and "E_news" not in m.base_
    s = m.predict_proba(p["Xte"])                                         # test có tin: nhóm bị bỏ => không ảnh hưởng
    assert s.shape == (len(p["Xte"]),) and np.isfinite(s).all() and ((s > 0) & (s < 1)).all()


def test_all_groups_skipped_falls_back_to_train_prior(train_parts):
    p = train_parts
    X = p["X"].copy()
    X[:] = np.nan
    m = LateFusionModel(2, SYNTH_GROUP_MAP).fit(X, p["y"], None, None, {**FAST, "__meta_train": p["meta"]})
    assert m.degenerate_
    s = m.predict_proba(p["Xte"].assign(**{c: np.nan for c in p["feats"]}))
    assert np.allclose(s, p["y"].mean())


def test_row_with_missing_modality_gets_valid_score(late, train_parts):
    X = train_parts["Xte"].copy()
    news = [c for c, g in SYNTH_GROUP_MAP.items() if g == "E_news"]
    X[news] = np.nan
    s = late.predict_proba(X)
    assert np.isfinite(s).all()


def test_late_requires_meta_and_checks_alignment(train_parts):
    p = train_parts
    with pytest.raises(ValueError, match="__meta_train"):
        LateFusionModel(1, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, FAST)
    with pytest.raises(ValueError, match="không khớp"):
        LateFusionModel(1, SYNTH_GROUP_MAP).fit(p["X"], p["y"], None, None, {**FAST, "__meta_train": p["meta"].iloc[:-1]})


def test_late_ignores_val_deterministic_and_checks_columns(train_parts, late):
    p = train_parts
    a = late.predict_proba(p["Xte"])
    b = LateFusionModel(7, SYNTH_GROUP_MAP).fit(p["X"], p["y"], p["Xte"], np.zeros(len(p["Xte"]), int),
                                                {**FAST, "__meta_train": p["meta"]}).predict_proba(p["Xte"])
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="Thứ tự"):
        late.predict_proba(p["Xte"][p["feats"][::-1]])


# ------------------------------------------------------------------ runner
class _Spy(LGBMModel):
    needs_meta = True
    seen = []

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        _Spy.seen.append((X_train.index.to_numpy().copy(), cfg.get("__meta_train")))
        return super().fit(X_train, y_train, X_val, y_val, {k: v for k, v in cfg.items() if not k.startswith("__")})


def test_runner_passes_train_meta_only_and_aligned(cell, folds):
    _Spy.seen = []
    run_folds(cell, folds[:2], _Spy, FAST)
    assert len(_Spy.seen) == 2
    for (idx, meta), f in zip(_Spy.seen, folds[:2]):
        assert list(meta.columns) == ["coin", "event_ts", "onset_ts"]
        assert len(meta) == len(f.train_idx) == len(idx)
        assert (meta["event_ts"].to_numpy() == cell["event_ts"].to_numpy()[f.train_idx]).all()
        assert (meta["coin"].to_numpy() == cell["coin"].to_numpy()[f.train_idx]).all()
        assert set(f.train_idx).isdisjoint(f.test_idx)


def test_runner_does_not_pass_meta_to_ordinary_models(cell, folds):
    got = []

    class Plain(LGBMModel):
        def fit(self, X_train, y_train, X_val, y_val, cfg):
            got.append("__meta_train" in cfg)
            return super().fit(X_train, y_train, X_val, y_val, cfg)

    run_folds(cell, folds[:1], Plain, FAST)
    assert got == [False]


@pytest.fixture(scope="module")
def oof_early(cell, folds):
    return run_folds(cell, folds, early_fusion_factory(SYNTH_GROUP_MAP), FAST)


@pytest.fixture(scope="module")
def oof_late(cell, folds):
    return run_folds(cell, folds, late_fusion_factory(SYNTH_GROUP_MAP), FAST)


@pytest.mark.parametrize("which", ["oof_early", "oof_late"])
def test_end_to_end_loeo_beats_prevalence_and_scores_each_test_row_once(which, request, folds):
    oof = request.getfixturevalue(which)
    r = summarize_oof(oof)
    assert r["pr_auc_over_prevalence"] > 4
    assert r["event_recall_at_theta"] > 0.4
    by = {f.fold_id: set(f.test_idx.tolist()) for f in folds}
    for fid, g in oof.groupby("fold_id"):
        assert set(g["row"]) == by[fid] and len(g) == len(by[fid])
    assert (oof.groupby("fold_id")["theta"].nunique() <= 1).all()


def test_fusion_theta_and_calibration_do_not_move_when_test_features_change(cell, folds):
    """θ và Platt của fold 0 chỉ phụ thuộc train/val: xáo giá trị feature của hàng TEST không được đổi theta."""
    f0 = folds[0]
    c2 = cell.copy()
    feats = feature_columns(cell)
    perm = np.random.default_rng(1).permutation(len(f0.test_idx))
    c2.iloc[f0.test_idx, [c2.columns.get_loc(c) for c in feats]] = cell.iloc[f0.test_idx[perm]][feats].to_numpy()
    for fac in (early_fusion_factory(SYNTH_GROUP_MAP), late_fusion_factory(SYNTH_GROUP_MAP)):
        a = run_folds(cell, [f0], fac, FAST)
        b = run_folds(c2, [f0], fac, FAST)
        assert a["theta"].iloc[0] == b["theta"].iloc[0] and a["calibrated"].iloc[0] == b["calibrated"].iloc[0]
        assert not np.array_equal(a["score"].to_numpy(), b["score"].to_numpy())  # đối chứng: điểm test có đổi
