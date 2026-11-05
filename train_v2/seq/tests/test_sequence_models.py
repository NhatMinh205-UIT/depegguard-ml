# -*- coding: utf-8 -*-
"""M3a TCN / M3b LSTM trên dữ liệu GIẢ: nhân quả, tất định, thiếu dữ liệu, runner, tín hiệu thật vs nhãn xáo trộn."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.metrics import average_precision_score  # noqa: E402

from train_v2.common.folds import make_folds  # noqa: E402
from train_v2.common.make_synth_xy import make_synth_cell  # noqa: E402
from train_v2.common.runner import feature_columns, run_folds  # noqa: E402
from train_v2.seq import LSTMModel, TCNModel  # noqa: E402

FAST = dict(epochs=2, batch_size=256, num_threads=2, device="cpu")
KINDS = [TCNModel, LSTMModel]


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
def test_output_shape_range_and_finite(cls, parts):
    p = _fit(cls, parts).predict_proba(parts["Xte"])
    assert p.shape == (len(parts["Xte"]),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize("cls", KINDS)
def test_deterministic_same_seed(cls, parts):
    a = _fit(cls, parts, seed=5).predict_proba(parts["Xte"])
    b = _fit(cls, parts, seed=5).predict_proba(parts["Xte"])
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("cls", KINDS)
def test_requires_context(cls, parts):
    with pytest.raises(ValueError, match="__context"):
        cls(1).fit(parts["Xtr"], parts["ytr"], None, None, dict(FAST))


@pytest.mark.parametrize("cls", KINDS)
def test_causal_future_features_do_not_change_score(cls, parts):
    """Đổi đặc trưng của hàng giờ t+1 (cùng coin) KHÔNG đổi điểm tại t — kiểm tra rò rỉ tương lai trực tiếp."""
    m = _fit(cls, parts)
    X = parts["Xte"]
    pos = _spaced(m, X)
    base = m.predict_proba(X.loc[pos])
    nxt = m.ctx.grid[m.ctx.code[pos], m.ctx.hour[pos] - m.ctx.h0 + 1]
    nxt = nxt[nxt >= 0]
    assert len(nxt) > 0
    m._Z[nxt] += 50.0
    again = m.predict_proba(X.loc[pos])
    assert np.allclose(base, again, atol=1e-6)


@pytest.mark.parametrize("cls", KINDS)
def test_past_features_do_change_score(cls, parts):
    """Đối chứng: đổi hàng giờ t-1 thì điểm phải đổi (mô hình thực sự dùng cửa sổ)."""
    m = _fit(cls, parts)
    X = parts["Xte"]
    pos = _spaced(m, X)
    base = m.predict_proba(X.loc[pos])
    prv = m.ctx.grid[m.ctx.code[pos], m.ctx.hour[pos] - m.ctx.h0 - 1]
    prv = prv[prv >= 0]
    m._Z[prv] += 5.0
    assert not np.allclose(base, m.predict_proba(X.loc[pos]), atol=1e-7)


@pytest.mark.parametrize("cls", KINDS)
def test_nan_input_handled_without_zero_fill(cls, parts):
    ctx = dict(parts["ctx"])
    Xall = ctx["X"].copy()
    col = Xall.columns[0]
    Xall.loc[Xall.index[::7], col] = np.nan
    ctx["X"] = Xall
    m = cls(2).fit(Xall.loc[parts["Xtr"].index], parts["ytr"], None, None, {**FAST, "__context": ctx})
    p = m.predict_proba(Xall.loc[parts["Xte"].index])
    assert np.isfinite(p).all()
    assert np.isfinite(m._Z).all()


@pytest.mark.parametrize("cls", KINDS)
def test_val_is_ignored_and_window_cap(cls, parts):
    a = _fit(cls, parts, seed=9).predict_proba(parts["Xte"])
    bad_val = parts["Xte"].iloc[:50]
    b = cls(9).fit(parts["Xtr"], parts["ytr"], bad_val, np.ones(50), {**FAST, "__context": parts["ctx"]}).predict_proba(parts["Xte"])
    assert np.allclose(a, b, atol=1e-6)
    with pytest.raises(ValueError, match="24h"):
        _fit(cls, parts, window=48)


@pytest.mark.parametrize("cls", KINDS)
def test_column_order_check(cls, parts):
    m = _fit(cls, parts)
    with pytest.raises(ValueError):
        m.predict_proba(parts["Xte"][parts["feats"][::-1]])


def test_loss_decreases_and_epochs_fixed(parts):
    m = _fit(TCNModel, parts, epochs=4)
    assert len(m.loss_history_) == 4 and m.loss_history_[-1] < m.loss_history_[0]


@pytest.mark.slow
@pytest.mark.parametrize("cls", KINDS)
def test_runner_loeo_beats_prevalence_and_shuffle_collapses(cls, cell, folds):
    cfg = dict(epochs=4, batch_size=256, num_threads=2, device="cpu")
    oof = run_folds(cell, folds, lambda s: cls(s), cfg)
    real = average_precision_score(oof["y"], oof["score"])
    prev = float(oof["y"].mean())
    assert real > 3 * prev
    sh = run_folds(cell, folds, lambda s: cls(s), cfg, permute_train_labels=True)
    assert average_precision_score(sh["y"], sh["score"]) < real
