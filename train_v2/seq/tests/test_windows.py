# -*- coding: utf-8 -*-
"""Cửa sổ/ảnh chụp (numpy thuần, không cần torch): chỉ nhìn quá khứ, cùng coin, không chạm vùng test của fold thật."""
import numpy as np
import pandas as pd
import pytest

from train_v2.common.folds import make_folds
from train_v2.common.make_synth_xy import make_synth_cell
from train_v2.seq.windows import CellContext, windows_clear_of


@pytest.fixture(scope="module")
def cell():
    return make_synth_cell(n_days=400, horizon_h=24)


@pytest.fixture(scope="module")
def ctx(cell):
    return CellContext(cell["coin"].to_numpy(), cell["event_ts"])


def test_window_only_past_and_same_coin(cell, ctx):
    pos = np.arange(0, len(cell), 37)
    T = 24
    w = ctx.window_pos(pos, T)
    assert w.shape == (len(pos), T)
    assert (w[:, -1] == np.where(w[:, -1] >= 0, pos, -1)).all()          # cột cuối = chính hàng t
    h = ctx.hour
    for r, p in enumerate(pos):
        got = w[r][w[r] >= 0]
        assert (h[got] <= h[p]).all() and (h[got] >= h[p] - (T - 1)).all()
        assert (ctx.code[got] == ctx.code[p]).all()


def test_window_is_oldest_to_newest_and_marks_absent(ctx, cell):
    p = int(np.flatnonzero(ctx.hour == ctx.h0 + 3)[0])                  # sát đầu chuỗi: giờ trước đó không tồn tại
    w = ctx.window_pos([p], 24)[0]
    assert (w[:20] == -1).all() and w[-1] == p
    ok = w[w >= 0]
    assert (np.diff(ctx.hour[ok]) > 0).all()


def test_snapshot_same_hour_all_coins(ctx, cell):
    pos = np.arange(5, len(cell), 101)
    s = ctx.snapshot_pos(pos)
    assert s.shape == (len(pos), len(ctx.coins))
    for r, p in enumerate(pos):
        got = s[r][s[r] >= 0]
        assert (ctx.hour[got] == ctx.hour[p]).all()
        assert s[r, ctx.code[p]] == p                                    # node của chính hàng nằm đúng cột


def test_duplicate_coin_hour_rejected():
    ts = pd.to_datetime(["2021-01-01 00:00", "2021-01-01 00:00"], utc=True)
    with pytest.raises(ValueError):
        CellContext(["DAI", "DAI"], ts)


def test_non_hourly_timestamp_rejected():
    ts = pd.to_datetime(["2021-01-01 00:30"], utc=True)
    with pytest.raises(ValueError):
        CellContext(["DAI"], ts)


def test_train_windows_clear_of_test_on_real_fold_design(cell, ctx):
    """Thiết kế fold (purge 24h + embargo 24h) bảo đảm cửa sổ 24h của mẫu train không chứa hàng test."""
    for f in make_folds(cell, "loeo"):
        if len(f.test_idx) == 0 or len(f.train_idx) == 0:
            continue
        assert windows_clear_of(ctx, f.train_idx, f.test_idx, 24)
