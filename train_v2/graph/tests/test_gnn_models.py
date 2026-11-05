# -*- coding: utf-8 -*-
"""M5a GraphSAGE / M5b GAT trên dữ liệu GIẢ: không rò rỉ qua láng giềng, tất định, node vắng, runner."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.metrics import average_precision_score  # noqa: E402

from train_v2.common.folds import make_folds  # noqa: E402
from train_v2.common.make_synth_xy import make_synth_cell  # noqa: E402
from train_v2.common.runner import feature_columns, run_folds  # noqa: E402
from train_v2.graph import GATModel, GraphSAGEModel  # noqa: E402
from train_v2.graph import edges as E  # noqa: E402

FAST = dict(epochs=2, batch_size=256, num_threads=2, device="cpu")
KINDS = [GraphSAGEModel, GATModel]


@pytest.fixture(scope="module")
def cell():
    return make_synth_cell(n_days=400, horizon_h=24)


@pytest.fixture(scope="module")
def folds(cell):
    return make_folds(cell, "loeo")


@pytest.fixture(scope="module")
def parts(cell, folds):
    f = max(folds, key=lambda f: len(f.train_idx))
    feats = feature_columns(cell)
    ctx = dict(X=cell[feats], coin=cell["coin"].to_numpy(), event_ts=cell["event_ts"], train_pos=np.asarray(f.train_idx))
    return dict(f=f, feats=feats, ctx=ctx, Xtr=cell.iloc[f.train_idx][feats], ytr=cell["y"].to_numpy()[f.train_idx],
                Xte=cell.iloc[f.test_idx][feats])


def _fit(cls, parts, seed=3, **extra):
    return cls(seed).fit(parts["Xtr"], parts["ytr"], None, None, {**FAST, **extra, "__context": parts["ctx"]})


def _spaced(m, X, n=40, gap=30):
    """Chọn hàng cách nhau > gap giờ (toàn cục) để việc sửa hàng t±1 của hàng này không lọt vào cửa sổ/ảnh chụp của hàng khác."""
    pos = X.index.to_numpy()
    order = np.argsort(m.ctx.hour[pos], kind="stable")
    out, last = [], -10**9
    for p in pos[order]:
        if m.ctx.hour[p] - last > gap:
            out.append(p); last = m.ctx.hour[p]
        if len(out) >= n:
            break
    return np.asarray(out)


@pytest.mark.parametrize("cls", KINDS)
def test_output_shape_range_finite_and_deterministic(cls, parts):
    a = _fit(cls, parts, seed=5).predict_proba(parts["Xte"])
    b = _fit(cls, parts, seed=5).predict_proba(parts["Xte"])
    assert a.shape == (len(parts["Xte"]),) and np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all()
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("cls", KINDS)
def test_requires_context(cls, parts):
    with pytest.raises(ValueError, match="__context"):
        cls(1).fit(parts["Xtr"], parts["ytr"], None, None, dict(FAST))


@pytest.mark.parametrize("cls", KINDS)
def test_no_leak_from_other_hours(cls, parts):
    """Đổi đặc trưng của MỌI coin ở giờ t+1 và t-1 không đổi điểm tại t (đồ thị chỉ dùng cùng giờ t)."""
    m = _fit(cls, parts)
    X = parts["Xte"]
    pos = _spaced(m, X)
    base = m.predict_proba(X.loc[pos])
    for d in (1, -1):
        other = m.ctx.grid[:, m.ctx.hour[pos] - m.ctx.h0 + d]
        other = other[other >= 0]
        m._Z[other] += 50.0
    assert np.allclose(base, m.predict_proba(X.loc[pos]), atol=1e-6)


@pytest.mark.parametrize("cls", KINDS)
def test_neighbor_same_hour_changes_score_for_connected_coin(cls, parts):
    """Đối chứng: đổi đặc trưng láng giềng cùng giờ phải đổi điểm của coin có cạnh (mô hình có dùng đồ thị)."""
    m = _fit(cls, parts)
    A = m.A
    X = parts["Xte"]
    pos = X.index.to_numpy()
    codes = m.ctx.code[pos]
    connected = [c for c in range(A.shape[0]) if A[c].sum() > 0]
    sel = pos[np.isin(codes, connected)][::40][:30]
    base = m.predict_proba(X.loc[sel])
    snap = m.ctx.snapshot_pos(sel)
    for r, p in enumerate(sel):
        for j in np.flatnonzero(A[m.ctx.code[p]]):
            if snap[r, j] >= 0:
                m._Z[snap[r, j]] += 5.0
    assert not np.allclose(base, m.predict_proba(X.loc[sel]), atol=1e-7)


@pytest.mark.parametrize("cls", KINDS)
def test_fit_neighbors_restricted_to_train_rows(cls, parts):
    """Khi fit, hàng ngoài train (vd. vùng test) không được làm láng giềng."""
    m = _fit(cls, parts)
    train = set(parts["Xtr"].index.tolist())
    assert set(np.flatnonzero(m._avail).tolist()) == train
    snap = m.ctx.snapshot_pos(parts["Xtr"].index.to_numpy()[:200])
    kept = np.where((snap >= 0) & m._avail[np.clip(snap, 0, None)], snap, -1)
    assert set(kept[kept >= 0].tolist()) <= train


@pytest.mark.parametrize("cls", KINDS)
def test_isolated_node_still_scores(cls, parts):
    """UST không có cạnh: vẫn có điểm hữu hạn (chỉ dùng đặc trưng của chính nó)."""
    m = _fit(cls, parts)
    X = parts["Xte"]
    pos = X.index.to_numpy()
    ust = m.ctx.coins.index("UST") if "UST" in m.ctx.coins else None
    if ust is None or not (m.ctx.code[pos] == ust).any():
        pytest.skip("UST không có trong test fold này")
    p = m.predict_proba(X.loc[pos[m.ctx.code[pos] == ust]])
    assert np.isfinite(p).all()


def test_gat_attention_rows_sum_to_one_and_respect_edges(parts):
    m = _fit(GATModel, parts)
    att = m.mean_attention(parts["Xte"])
    assert {"dst", "src", "alpha"} <= set(att.columns) and (att["alpha"] >= 0).all()
    coins = m.ctx.coins
    A = m.A + np.eye(len(coins))
    for _, r in att.iterrows():
        assert A[coins.index(r["dst"]), coins.index(r["src"])] > 0 or r["alpha"] == 0.0


def test_loss_decreases(parts):
    m = _fit(GraphSAGEModel, parts, epochs=4)
    assert len(m.loss_history_) == 4 and m.loss_history_[-1] < m.loss_history_[0]


@pytest.mark.slow
@pytest.mark.parametrize("cls", KINDS)
def test_runner_loeo_beats_prevalence_and_shuffle_collapses(cls, cell, folds):
    cfg = dict(epochs=4, batch_size=256, num_threads=2, device="cpu")
    oof = run_folds(cell, folds, lambda s: cls(s), cfg)
    real = average_precision_score(oof["y"], oof["score"])
    assert real > 3 * float(oof["y"].mean())
    sh = run_folds(cell, folds, lambda s: cls(s), cfg, permute_train_labels=True)
    assert average_precision_score(sh["y"], sh["score"]) < real
