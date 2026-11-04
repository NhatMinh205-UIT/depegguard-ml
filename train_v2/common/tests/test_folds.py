"""Test make_synth_xy + folds. Dữ liệu giả; mỗi ràng buộc SPEC §13 có ca PASS và ca tiêm lỗi phải bị bắt."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from train_v2.common import folds as F
from train_v2.common.make_synth_xy import FEATURES, make_synth_cell

H = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def cell():
    return make_synth_cell(n_days=600, horizon_h=24, seed=7)


@pytest.fixture(scope="module")
def all_folds(cell):
    return {s: F.make_folds(cell, s) for s in ("loeo", "loso", "walkforward")}


# ------------------------------------------------------------------ dữ liệu giả
def test_synth_schema_and_labels(cell):
    for c in ("coin", "event_ts", "y", "onset_ts", *FEATURES):
        assert c in cell.columns
    assert cell.attrs["horizon_h"] == 24 and cell.attrs["synthetic"] is True
    pos = cell[cell["y"] == 1]
    assert len(pos) > 0
    d = (pos["onset_ts"] - pos["event_ts"]) / H
    assert ((d > 0) & (d <= 24)).all(), "y=1 phải có onset trong (t, t+24h]"
    assert cell.loc[cell["y"] == 0, "onset_ts"].isna().all()


def test_synth_missing_is_nan_not_zero(cell):
    d = cell[~cell["coin"].isin(["USDC", "USDT"])]["D_reserve_chg"]
    assert d.isna().all(), "D_reserve chỉ có ở USDC/USDT, còn lại phải NaN"
    assert cell["E_news_tone"].isna().mean() > 0.3
    assert cell[FEATURES].dtypes.eq("float32").all()


def test_synth_deterministic():
    a = make_synth_cell(n_days=200, seed=3); b = make_synth_cell(n_days=200, seed=3)
    c = make_synth_cell(n_days=200, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a["A_zscore"].equals(c["A_zscore"])


def test_synth_onset_rows_can_be_missing(cell):
    """Bắt chước elig: có onset không còn hàng tương ứng trong cell => phải dựa vào onset_ts/attrs['events']."""
    have = set(zip(cell["coin"], cell["event_ts"]))
    ev = cell.attrs["events"]
    missing = [(c, t) for c, t in zip(ev["coin"], ev["onset_ts"]) if (c, t) not in have]
    assert len(missing) >= 1


def test_synth_signal_is_learnable(cell):
    """Có tín hiệu thật: A_zscore trung bình cao hơn rõ rệt ở hàng dương so với âm."""
    assert cell.loc[cell["y"] == 1, "A_zscore"].mean() - cell.loc[cell["y"] == 0, "A_zscore"].mean() > 0.5


# ------------------------------------------------------------------ cụm sự kiện
def test_systemic_cluster_spans_coins(cell):
    rid, ev = F.row_clusters(cell)
    multi = ev.groupby("cluster_id")["coin"].nunique()
    assert (multi >= 2).any(), "phải có cụm hệ thống nhiều coin"
    # hàng dương của hai coin khác nhau cùng cụm có cùng cluster_id
    cid = multi[multi >= 2].index[0]
    coins = set(cell.loc[rid == cid, "coin"])
    assert len(coins) >= 2


def test_non_positive_rows_have_no_cluster(cell):
    rid, _ = F.row_clusters(cell)
    assert ((rid >= 0) == (cell["y"].to_numpy() == 1)).all()


# ------------------------------------------------------------------ fold sạch
@pytest.mark.parametrize("scheme", ["loeo", "loso", "walkforward"])
def test_folds_valid(cell, all_folds, scheme):
    fs = all_folds[scheme]
    assert len(fs) >= 3
    assert F.validate_folds(cell, fs) == []


def test_loeo_one_fold_per_systemic_cluster(cell, all_folds):
    _, ev = F.row_clusters(cell)
    assert len(all_folds["loeo"]) == ev["cluster_id"].nunique()


def test_loeo_window_and_purge_independent_check(cell, all_folds):
    """Tính lại độc lập: test = đúng cửa sổ ±7 ngày; train cách cửa sổ >= 48h trước và >= 24h sau."""
    rid, ev = F.row_clusters(cell)
    t = pd.to_datetime(cell["event_ts"], utc=True)
    for f in all_folds["loeo"]:
        cid = f.meta["cluster_id"]
        s, e = ev.loc[ev["cluster_id"] == cid, "onset_ts"].agg(["min", "max"])
        ws, we = s - pd.Timedelta(days=7), e + pd.Timedelta(days=7)
        expect = np.flatnonzero(((t >= ws) & (t <= we)).to_numpy())
        np.testing.assert_array_equal(f.test_idx, expect)
        tt = t.iloc[f.train_idx]
        assert not ((tt >= ws - 48 * H) & (tt <= we + 24 * H)).any()
        assert set(np.flatnonzero(rid == cid)) <= set(f.test_idx), "mọi hàng dương của cụm phải nằm ở test"


def test_loso_test_is_exactly_one_coin(cell, all_folds):
    coins = sorted(cell["coin"].unique())
    assert [f.meta["test_coin"] for f in all_folds["loso"]] == coins
    for f in all_folds["loso"]:
        assert (cell["coin"].to_numpy()[f.test_idx] == f.meta["test_coin"]).all()
        assert len(f.test_idx) == (cell["coin"] == f.meta["test_coin"]).sum()


def test_loso_drops_same_cluster_positives_from_train(cell, all_folds):
    rid, _ = F.row_clusters(cell)
    for f in all_folds["loso"]:
        tc = set(rid[f.test_idx]) - {-1}
        assert not (set(rid[f.train_idx]) & tc)


def test_walkforward_windows(cell, all_folds):
    t = pd.to_datetime(cell["event_ts"], utc=True)
    prev_end = None
    for f in all_folds["walkforward"]:
        ws, we = f.meta["test_window"]
        assert (we - ws) <= pd.Timedelta(days=90)
        if prev_end is not None:
            assert ws > prev_end
        prev_end = we
        assert t.iloc[f.train_idx].max() < ws - 24 * H
        assert t.iloc[f.val_idx].max() < ws - 24 * H
        assert t.iloc[f.train_idx].max() < t.iloc[f.val_idx].min()
    assert t.iloc[all_folds["walkforward"][0].train_idx].min() == t.min()
    # mở rộng: tập train fold sau chứa fold trước
    sizes = [len(f.train_idx) + len(f.val_idx) for f in all_folds["walkforward"]]
    assert sizes == sorted(sizes)


def test_walkforward_min_train_is_one_year(cell, all_folds):
    ws, _ = all_folds["walkforward"][0].meta["test_window"]
    assert ws - pd.to_datetime(cell["event_ts"], utc=True).min() >= pd.Timedelta(days=365)


# ------------------------------------------------------------------ INSUFFICIENT_POS
def test_insufficient_pos_is_flagged_not_dropped(cell, all_folds, monkeypatch):
    # ca tự nhiên: cửa sổ walk-forward cuối thường quá ngắn / ít dương
    for f in all_folds["walkforward"]:
        assert (f.meta["n_pos_test"] < F.MIN_POS) == (f.status == "INSUFFICIENT_POS")
    # ép ngưỡng cao: mọi fold phải bị đánh dấu nhưng VẪN được trả về
    monkeypatch.setattr(F, "MIN_POS", 10**9)
    fs = F.make_folds(cell, "loso")
    assert len(fs) == len(all_folds["loso"])
    assert all(f.status == "INSUFFICIENT_POS" for f in fs)
    assert F.validate_folds(cell, fs) == []


# ------------------------------------------------------------------ tái lập, phạm vi
def test_make_folds_deterministic(cell, all_folds):
    again = F.make_folds(cell, "loeo")
    for a, b in zip(all_folds["loeo"], again):
        np.testing.assert_array_equal(a.train_idx, b.train_idx)
        np.testing.assert_array_equal(a.val_idx, b.val_idx)


def test_scope_start_excludes_early_rows(cell):
    t = pd.to_datetime(cell["event_ts"], utc=True)
    for s in ("loeo", "loso", "walkforward"):
        fs = F.make_folds(cell, s, scope_start="2021-07-01")
        assert fs
        for f in fs:
            for ix in (f.train_idx, f.val_idx, f.test_idx):
                if len(ix):
                    assert t.iloc[ix].min() >= pd.Timestamp("2021-07-01", tz="UTC")
        assert F.validate_folds(cell, fs) == []


def test_required_columns_and_attrs(cell):
    with pytest.raises(KeyError):
        F.make_folds(cell.drop(columns=["onset_ts"]), "loso")
    bad = cell.copy(); bad.attrs = {}
    with pytest.raises(KeyError):
        F.make_folds(bad, "loso")
    with pytest.raises(ValueError):
        F.make_folds(cell, "random_split")  # type: ignore[arg-type]


def test_positive_without_event_raises(cell):
    bad = cell.copy()
    bad.attrs = dict(cell.attrs, events=cell.attrs["events"].iloc[:2])
    with pytest.raises(ValueError):
        F.row_clusters(bad)


# ------------------------------------------------------------------ TIÊM LỖI: validate_folds phải bắt được
def _first(fs, min_pos=1):
    return next(f for f in fs if f.meta["n_pos_test"] >= min_pos and len(f.train_idx) and len(f.val_idx))


def test_fault_row_in_train_and_test(cell, all_folds):
    f = _first(all_folds["loeo"])
    bad = replace(f, train_idx=np.append(f.train_idx, f.test_idx[0]))
    assert any("giao nhau" in e for e in F.validate_folds(cell, [bad]))


def test_fault_train_inside_purge_zone(cell, all_folds):
    f = _first(all_folds["loeo"])
    ws, _ = f.meta["test_window"]
    t = pd.to_datetime(cell["event_ts"], utc=True)
    near = np.flatnonzero(((t > ws - 30 * H) & (t < ws - 2 * H)).to_numpy())
    near = np.setdiff1d(near, np.concatenate([f.val_idx, f.test_idx, f.train_idx]))
    assert len(near)
    bad = replace(f, train_idx=np.append(f.train_idx, near[0]))
    assert any("purge/embargo quanh test" in e for e in F.validate_folds(cell, [bad]))


def test_fault_train_inside_val_purge_zone(cell, all_folds):
    f = _first(all_folds["loeo"])
    a, b = f.meta["val_blocks"][0]
    t = pd.to_datetime(cell["event_ts"], utc=True)
    near = np.flatnonzero(((t > a - 30 * H) & (t < a - 2 * H)).to_numpy())
    near = np.setdiff1d(near, np.concatenate([f.val_idx, f.test_idx, f.train_idx]))
    if len(near) == 0:
        pytest.skip("không có hàng đệm trước khối val này")
    bad = replace(f, train_idx=np.append(f.train_idx, near[0]))
    assert any("quanh val" in e or "quanh test" in e for e in F.validate_folds(cell, [bad]))


def test_fault_cluster_split_across_sides(cell, all_folds):
    rid, _ = F.row_clusters(cell)
    f = _first(all_folds["loeo"])
    pos_test = f.test_idx[rid[f.test_idx] >= 0][0]
    # chuyển một hàng dương của cụm test sang train => cụm nằm ở hai phía
    bad = replace(f, test_idx=f.test_idx[f.test_idx != pos_test], train_idx=np.append(f.train_idx, pos_test))
    errs = F.validate_folds(cell, [bad])
    assert any("ở cả train và test" in e for e in errs)


def test_fault_loso_test_coin_leaks_into_train(cell, all_folds):
    f = all_folds["loso"][0]
    bad = replace(f, train_idx=np.append(f.train_idx, f.test_idx[0]))
    errs = F.validate_folds(cell, [bad])
    assert any("train chứa coin test" in e for e in errs)


def test_fault_walkforward_future_in_train(cell, all_folds):
    f = all_folds["walkforward"][0]
    bad = replace(f, train_idx=np.append(f.train_idx, f.test_idx[-1]))
    assert any("không nằm hoàn toàn trước test" in e for e in F.validate_folds(cell, [bad]))


def test_fault_wrong_status(cell, all_folds):
    f = _first(all_folds["loso"], min_pos=F.MIN_POS)
    bad = replace(f, status="INSUFFICIENT_POS")
    assert any("status không khớp" in e for e in F.validate_folds(cell, [bad]))


def test_fault_index_out_of_range(cell, all_folds):
    f = all_folds["loso"][0]
    bad = replace(f, val_idx=np.append(f.val_idx, len(cell) + 5))
    assert any("ngoài phạm vi" in e for e in F.validate_folds(cell, [bad]))


# ------------------------------------------------------------------ validation có hàng dương, đếm sự kiện
def test_validation_contains_positive_cluster(all_folds):
    for s in ("loeo", "loso"):
        for f in all_folds[s]:
            assert f.meta["val_has_pos"], f"{f.fold_id}: validation không có hàng dương"
            assert f.meta["n_ev_val"] >= 1


def test_stratification_is_what_guarantees_it(cell, monkeypatch):
    """Validation nhỏ (5%) dễ không trúng cụm nào. Có phân tầng thì luôn có; tắt phân tầng thì có fold thiếu."""
    guarded = F.make_folds(cell, "loeo", val_frac=0.05)
    assert all(f.meta["val_has_pos"] for f in guarded)
    monkeypatch.setattr(F, "MIN_CLUSTERS_FOR_VAL_POS", 10**9)
    raw = F.make_folds(cell, "loeo", val_frac=0.05)
    assert not all(f.meta["val_has_pos"] for f in raw), "test mất ý nghĩa: không tạo được fold thiếu dương"
    assert F.validate_folds(cell, raw) == []  # thiếu dương không phải vi phạm ràng buộc, chỉ là cờ


def test_event_counts_in_meta(cell, all_folds):
    rid, _ = F.row_clusters(cell)
    for f in all_folds["loso"] + all_folds["loeo"]:
        assert f.meta["n_ev_test"] == len(set(rid[f.test_idx].tolist()) - {-1})
        assert f.meta["n_ev_train"] == len(set(rid[f.train_idx].tolist()) - {-1})
    d = F.summarize_folds(all_folds["loeo"])
    assert {"n_ev_test", "n_ev_val", "val_has_pos"} <= set(d.columns)
    assert (d["n_ev_test"] >= 1).all(), "mỗi fold LOEO test phải chứa ít nhất cụm của chính nó"


def test_fault_wrong_event_count(cell, all_folds):
    f = all_folds["loeo"][0]
    bad = replace(f, meta=dict(f.meta, n_ev_test=f.meta["n_ev_test"] + 3))
    assert any("n_ev_test" in e for e in F.validate_folds(cell, [bad]))
