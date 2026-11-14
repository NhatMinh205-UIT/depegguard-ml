# -*- coding: utf-8 -*-
r"""
dyn_models.py — R5 (PLAN_DYN_GNN_R5): GraphSAGE/GAT với TRỌNG SỐ CẠNH THEO THỜI GIAN. Ngoài train_v2/, không sửa mã run1.

Chỉ thay trọng số của hai họ cạnh trong đồ thị run1 (topology không đổi):
  * `shared_pool` giữa DAI/USDC/USDT (3pool, trực tiếp): hệ số w_pool(t) theo |B_curve_imbal_3pool|;
  * `collateral_exposure` USDC->DAI: hệ số w_col(t) theo C_maker_usdc_share.
Hàm trọng số (ĐĂNG KÝ TRƯỚC, không đổi): w = clip(x_t / median_train(x), LO, HI), LO=0,25, HI=4. x thiếu -> w=1.
Hệ số nhân của cạnh (dst,src): Wm = (1 + (w_pool-1)*M_pool[dst,src]) * (1 + (w_col-1)*M_col[dst,src]); mọi cạnh khác Wm = 1.
  - SAGE: tổng hợp trung bình CÓ TRỌNG SỐ (chia cho tổng trọng số láng giềng đang hiện diện; không láng giềng -> 0 như run1).
    Vì chuẩn hóa theo tổng trọng số, chỉ trọng số TƯƠNG ĐỐI giữa các láng giềng của một nút mới có tác dụng.
  - GAT: cộng log(Wm) vào logit chú ý trước softmax (tương đương nhân chú ý chưa chuẩn hóa với Wm).
Khi w ≡ 1 (cfg `dyn_unit=True`) mô hình PHẢI tái lập đúng M5a/M5b của run1 (cổng G1): cùng thứ tự khởi tạo tham số, cùng dòng RNG.
x_t lấy từ các hàng đồng giờ t của snapshot (đã che hàng ngoài train khi fit), nên không dùng thông tin sau t.
"""
from __future__ import annotations

import numpy as np

from train_v2.graph import edges as E
from train_v2.graph import gnn_models as GM
from train_v2.seq.sequence_models import _torch

COL_POOL, COL_COL = "B_curve_imbal_3pool", "C_maker_usdc_share"
LO, HI = 0.25, 4.0
POOL_COINS = ("DAI", "USDC", "USDT")


def make_net_dyn(kind: str, c_in: int, A: np.ndarray, p: dict, holder: dict):
    """Sao chép make_net của run1 (cùng thứ tự tạo tham số), chỉ thêm hệ số cạnh `holder['wm']` (B,dst,src) vào tầng truyền thông điệp."""
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    n = A.shape[0]
    adj = torch.tensor(A)
    eye = torch.eye(n)

    class SAGELayer(nn.Module):
        def __init__(self, d):
            super().__init__(); self.w_self, self.w_nb = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        def forward(self, h, present):
            a = adj.to(h.device)[None] * present[:, None, :]                  # láng giềng đang hiện diện (nhị phân như run1)
            m = adj.to(h.device)[None] * holder["wm"] * present[:, None, :]   # có trọng số
            cnt = a.sum(-1, keepdim=True)
            deg = torch.where(cnt > 0, m.sum(-1, keepdim=True), torch.ones_like(cnt))
            nb = torch.bmm(m, h) / deg
            return F.relu(self.w_self(h) + self.w_nb(nb))

    class GATLayer(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            assert d % heads == 0
            self.h, self.f = heads, d // heads
            self.w = nn.Linear(d, d, bias=False)
            self.a_src, self.a_dst = nn.Parameter(torch.randn(heads, self.f) * 0.1), nn.Parameter(torch.randn(heads, self.f) * 0.1)
            self.drop = nn.Dropout(p["dropout"]); self.last_alpha = None
        def forward(self, h, present):
            B = h.shape[0]
            wh = self.w(h).view(B, n, self.h, self.f)
            es, ed = (wh * self.a_src).sum(-1), (wh * self.a_dst).sum(-1)
            e = F.leaky_relu(ed[:, :, None, :] + es[:, None, :, :], 0.2)
            e = e + torch.log(holder["wm"])[..., None]                          # R5: trọng số cạnh theo thời gian
            allow = ((adj.to(h.device) + eye.to(h.device)).clamp(max=1.0)[None] * present[:, None, :] * present[:, :, None]) > 0
            e = e.masked_fill(~allow[..., None], float("-inf"))
            alpha = torch.softmax(e, dim=2)
            alpha = torch.nan_to_num(alpha, nan=0.0)
            self.last_alpha = alpha.detach()
            out = torch.einsum("bdsh,bshf->bdhf", self.drop(alpha), wh).reshape(B, n, self.h * self.f)
            return F.elu(out)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            d = p["hidden"]
            self.inp, self.drop = nn.Linear(c_in, d), nn.Dropout(p["dropout"])
            self.layers = nn.ModuleList([SAGELayer(d) if kind == "sage" else GATLayer(d, p["heads"]) for _ in range(p["layers"])])
            self.head = nn.Linear(d, 1)
        def forward(self, x, present, own):
            h = self.drop(F.relu(self.inp(x))) * present[..., None]
            for L in self.layers:
                h = self.drop(L(h, present)) * present[..., None]
            logit = self.head(h).squeeze(-1)
            return logit.gather(1, own[:, None]).squeeze(1)

    return Net()


def _mean_finite(v):
    """Trung bình theo hàng bỏ NaN; hàng toàn NaN -> NaN (không cảnh báo)."""
    ok = np.isfinite(v)
    cnt = ok.sum(axis=1)
    tot = np.where(ok, v, 0.0).sum(axis=1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


class _DynMixin:
    """Ghi đè fit/_batch của _GraphBase: giữ nguyên huấn luyện, chỉ thêm tính Wm cho mỗi snapshot."""
    dyn_unit_default = False

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        cfg = dict(cfg or {})
        ctx = cfg.get("__context")
        if ctx is None:
            raise ValueError(f"{self.name} cần cfg['__context'] (dùng run_folds)")
        self._dyn_unit = bool(cfg.get("dyn_unit", self.dyn_unit_default))
        X = ctx["X"]
        for c in (COL_POOL, COL_COL):
            if c not in X.columns:
                raise ValueError(f"Cột {c} không nằm trong tập đặc trưng FULL — R5 dừng")
        self._xp = np.append(X[COL_POOL].to_numpy(dtype=np.float64), np.nan)   # hàng đệm cuối (vắng) = NaN
        self._xc = np.append(X[COL_COL].to_numpy(dtype=np.float64), np.nan)
        pos = X_train.index.to_numpy(dtype=np.int64)
        self._med_p = float(np.nanmedian(self._xp[pos])) if np.isfinite(self._xp[pos]).any() else float("nan")
        self._med_c = float(np.nanmedian(self._xc[pos])) if np.isfinite(self._xc[pos]).any() else float("nan")
        if not self._dyn_unit and not (self._med_p > 0 and self._med_c > 0):
            raise ValueError(f"Trung vị train không dương (pool={self._med_p}, collateral={self._med_c}) — không định nghĩa được w")
        self._holder = {}
        orig = GM.make_net
        GM.make_net = lambda kind, c_in, A, p: make_net_dyn(kind, c_in, A, p, self._holder)
        try:
            out = super().fit(X_train, y_train, X_val, y_val, cfg)
        finally:
            GM.make_net = orig
        return out

    def _masks(self):
        if getattr(self, "_mp", None) is not None:
            return
        coins = self.ctx.coins
        for c in (*POOL_COINS,):
            if c not in coins:
                raise ValueError(f"Thiếu coin {c} trong ô")
        self._ip = [coins.index(c) for c in POOL_COINS]
        self._idai = coins.index("DAI")
        Ap = E.adjacency(coins, ("shared_pool",), False)
        Mp = np.zeros_like(Ap)
        for i in self._ip:
            for j in self._ip:
                if i != j:
                    Mp[i, j] = Ap[i, j]
        self._mp = Mp
        self._mc = E.adjacency(coins, ("collateral_exposure",), True)       # [dst=DAI, src=USDC] = 1

    def _batch(self, pos, use_avail):
        torch = _torch()
        out = super()._batch(pos, use_avail)
        self._masks()
        pos = np.asarray(pos, dtype=np.int64)
        snap = self.ctx.snapshot_pos(pos)
        if use_avail:
            snap = np.where((snap >= 0) & self._avail[np.clip(snap, 0, None)], snap, -1)
        B, n = snap.shape
        if self._dyn_unit:
            wm = np.ones((B, n, n), dtype=np.float32)
        else:
            pad = len(self._xp) - 1
            r = np.where(snap >= 0, snap, pad)
            xp = _mean_finite(np.where(snap[:, self._ip] >= 0, self._xp[r[:, self._ip]], np.nan))
            xc = self._xc[r[:, self._idai]]
            wp = np.where(np.isfinite(xp), np.clip(xp / self._med_p, LO, HI), 1.0)
            wc = np.where(np.isfinite(xc), np.clip(xc / self._med_c, LO, HI), 1.0)
            wm = ((1.0 + (wp - 1.0)[:, None, None] * self._mp[None]) * (1.0 + (wc - 1.0)[:, None, None] * self._mc[None])).astype(np.float32)
            # kiểm nhân quả theo cấu tạo: mọi hàng dùng để tính w nằm ĐÚNG giờ t của mẫu
            used = snap[snap >= 0]
            hrs = np.broadcast_to(self.ctx.hour[pos][:, None], snap.shape)[snap >= 0]
            if (self.ctx.hour[used] != hrs).any():
                raise RuntimeError("Nhân quả: có hàng dùng cho w không cùng giờ t")
        self._holder["wm"] = torch.from_numpy(wm).to(self.device)
        return out

    def weight_stats(self, X_pos):
        """Mô tả (không dùng huấn luyện): phân vị của w_pool, w_col trên các hàng X_pos (vị trí hàng)."""
        pos = np.asarray(X_pos, dtype=np.int64)
        snap = self.ctx.snapshot_pos(pos)
        pad = len(self._xp) - 1
        r = np.where(snap >= 0, snap, pad)
        self._masks()
        xp = _mean_finite(np.where(snap[:, self._ip] >= 0, self._xp[r[:, self._ip]], np.nan))
        xc = self._xc[r[:, self._idai]]
        wp = np.where(np.isfinite(xp), np.clip(xp / self._med_p, LO, HI), 1.0)
        wc = np.where(np.isfinite(xc), np.clip(xc / self._med_c, LO, HI), 1.0)
        return wp, wc


class DynGraphSAGE(_DynMixin, GM.GraphSAGEModel):
    name = "M5a_dyn"
    kind = "sage"


class DynGAT(_DynMixin, GM.GATModel):
    name = "M5b_dyn"
    kind = "gat"
