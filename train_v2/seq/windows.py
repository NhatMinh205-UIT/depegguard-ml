# -*- coding: utf-8 -*-
"""
windows.py — cửa sổ thời gian và ảnh chụp (snapshot) đồ thị tạo TẠI CHỖ theo chỉ số hàng (không dựng sẵn tensor).

`CellContext` lập một lưới (coin × giờ) -> vị trí hàng của `cell`. Từ đó:
  * `window_pos(pos, T)`: với mỗi hàng t, vị trí hàng CỦA CÙNG COIN ở giờ t-(T-1)…t (cũ → mới); -1 = giờ đó không có hàng
    (hàng bị `elig` loại, hay coin chưa/không còn niêm yết). Không bao giờ chứa giờ > t (đúng theo cấu tạo, có test).
  * `snapshot_pos(pos)`: với mỗi hàng t, vị trí hàng của MỌI coin ở ĐÚNG giờ t (dùng cho đồ thị); -1 = vắng.
Chống rò rỉ (SPEC §13): cửa sổ T ≤ 24h; thiết kế fold loại vùng [lo-48h, hi+24h] khỏi train, nên mẫu train (t > hi+24h) có cửa sổ bắt đầu
sau hi => không chứa hàng của vùng test. `windows_clear_of(...)` kiểm điều này trên fold thật.
Dữ liệu thiếu: giờ vắng KHÔNG điền 0 như giá trị thật; mô hình thêm kênh "giờ vắng" và dùng trung bình train (z=0) như M1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _hours(event_ts) -> np.ndarray:
    s = pd.to_datetime(pd.Series(np.asarray(event_ts)), utc=True).dt.tz_localize(None)
    h = s.to_numpy().astype("datetime64[h]")
    if (h.astype("datetime64[ns]") != s.to_numpy().astype("datetime64[ns]")).any():
        raise ValueError("event_ts phải nằm đúng đầu giờ (lưới 1 giờ)")
    return h.astype(np.int64)


class CellContext:
    def __init__(self, coin, event_ts) -> None:
        coin = np.asarray(coin, dtype=object)
        self.coins: list[str] = sorted(set(coin.tolist()))
        cmap = {c: i for i, c in enumerate(self.coins)}
        self.code = np.fromiter((cmap[c] for c in coin), dtype=np.int64, count=len(coin))
        self.hour = _hours(event_ts)
        self.h0 = int(self.hour.min())
        span = int(self.hour.max()) - self.h0 + 1
        self.grid = np.full((len(self.coins), span), -1, dtype=np.int64)
        off = self.hour - self.h0
        if (self.grid[self.code, off] != -1).any():
            raise ValueError("Có hàng trùng (coin, giờ)")
        self.grid[self.code, off] = np.arange(len(coin))
        if (self.grid >= 0).sum() != len(coin):
            raise ValueError("Có hàng trùng (coin, giờ)")
        self.n = len(coin)

    def window_pos(self, pos, T: int) -> np.ndarray:
        pos = np.asarray(pos, dtype=np.int64)
        c, h = self.code[pos], self.hour[pos] - self.h0
        offs = h[:, None] + np.arange(-(T - 1), 1)[None, :]
        ok = offs >= 0
        return np.where(ok, self.grid[c[:, None], np.clip(offs, 0, self.grid.shape[1] - 1)], -1)

    def snapshot_pos(self, pos) -> np.ndarray:
        pos = np.asarray(pos, dtype=np.int64)
        return self.grid[:, self.hour[pos] - self.h0].T          # (len(pos), n_coins)


def windows_clear_of(ctx: CellContext, train_pos, other_pos, T: int) -> bool:
    """True nếu không cửa sổ nào của hàng train chứa một hàng thuộc `other_pos` (vd. vùng test)."""
    w = ctx.window_pos(train_pos, T)
    return not np.isin(w[w >= 0], np.asarray(other_pos)).any()
