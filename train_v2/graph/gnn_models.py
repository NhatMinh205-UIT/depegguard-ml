# -*- coding: utf-8 -*-
"""
gnn_models.py — M5a GraphSAGE và M5b GAT (static, SPEC §12.3). PyTorch thuần với ma trận kề dày (≤ 7 node), không cần torch_geometric.

Mẫu = một hàng (coin c, giờ t). Ảnh chụp đồ thị tại t: mọi coin có hàng tại ĐÚNG giờ t (đặc trưng có sẵn ≤ t); coin vắng bị che.
Điểm của hàng = logit của node c sau 2 tầng truyền thông điệp trên đồ thị `edges.adjacency` (chỉ cạnh có nguồn).
Tiền xử lý như M1/M3 (D9), fit chỉ trên train. Huấn luyện: epoch cố định, không early stopping (D13), pos_weight như M3.
Khi FIT, node láng giềng chỉ gồm hàng thuộc train (không dùng đặc trưng của hàng ngoài train, quan trọng cho LOSO); khi chấm điểm dùng mọi hàng cùng giờ.
`needs_context=True`. `attention_` (GAT) lưu trọng số chú ý trung bình theo cạnh để chẩn đoán (chú ý ≠ nhân quả, SPEC §12.6).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from train_v2.common.interfaces import Model
from train_v2.seq.sequence_models import _torch, fit_prep, pick_device, pos_weight
from train_v2.seq.windows import CellContext

from . import edges as E

DEFAULT_CFG: dict[str, Any] = dict(
    hidden=32, layers=2, dropout=0.2, heads=2,        # GAT: heads × (hidden/heads) = hidden
    epochs=8, batch_size=512, lr=1e-3, weight_decay=1e-4, pos_weight_cap=30.0, grad_clip=1.0,
    kinds=E.KINDS, include_indirect=True, device="auto", num_threads=2,
)


def make_net(kind: str, c_in: int, A: np.ndarray, p: dict):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    n = A.shape[0]
    adj = torch.tensor(A)                                   # adj[dst, src]
    eye = torch.eye(n)

    class SAGELayer(nn.Module):
        def __init__(self, d):
            super().__init__(); self.w_self, self.w_nb = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        def forward(self, h, present):                      # h: (B,n,d), present: (B,n)
            m = adj.to(h.device)[None] * present[:, None, :]            # chỉ láng giềng đang hiện diện
            deg = m.sum(-1, keepdim=True).clamp(min=1.0)
            nb = torch.bmm(m, h) / deg                                   # trung bình láng giềng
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
            wh = self.w(h).view(B, n, self.h, self.f)                    # (B,n,H,F)
            es, ed = (wh * self.a_src).sum(-1), (wh * self.a_dst).sum(-1)  # (B,n,H)
            e = F.leaky_relu(ed[:, :, None, :] + es[:, None, :, :], 0.2)   # (B,dst,src,H)
            allow = ((adj.to(h.device) + eye.to(h.device)).clamp(max=1.0)[None] * present[:, None, :] * present[:, :, None]) > 0
            e = e.masked_fill(~allow[..., None], float("-inf"))
            alpha = torch.softmax(e, dim=2)                              # mỗi node dst có ≥1 nguồn (chính nó) khi hiện diện
            alpha = torch.nan_to_num(alpha, nan=0.0)                     # node vắng: toàn -inf -> 0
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
        def forward(self, x, present, own):                 # x: (B,n,c_in), present: (B,n) float, own: (B,) long
            h = self.drop(F.relu(self.inp(x))) * present[..., None]
            for L in self.layers:
                h = self.drop(L(h, present)) * present[..., None]
            logit = self.head(h).squeeze(-1)                # (B,n)
            return logit.gather(1, own[:, None]).squeeze(1)

    return Net()


class _GraphBase(Model):
    kind = "sage"
    probabilistic = True
    needs_context = True

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.cfg: dict[str, Any] = dict(DEFAULT_CFG)
        self.columns: list[str] = []
        self.prep = None
        self.ctx: Optional[CellContext] = None
        self._Z: Optional[np.ndarray] = None
        self._avail: Optional[np.ndarray] = None    # hàng được phép làm láng giềng (khi fit = train)
        self.net = None
        self.device = None
        self.A: Optional[np.ndarray] = None
        self.loss_history_: list[float] = []
        self.attention_: Optional[pd.DataFrame] = None

    def _batch(self, pos: np.ndarray, use_avail: bool):
        torch = _torch()
        snap = self.ctx.snapshot_pos(pos)                                  # (B, n_coins)
        if use_avail:
            snap = np.where((snap >= 0) & self._avail[np.clip(snap, 0, None)], snap, -1)
        present = snap >= 0
        x = self._Z[np.where(present, snap, self._Z.shape[0] - 1)]         # (B, n, C); vắng -> hàng 0
        x = np.concatenate([x, present[..., None].astype(np.float32)], axis=2)
        own = self.ctx.code[pos]
        return (torch.from_numpy(x).to(self.device), torch.from_numpy(present.astype(np.float32)).to(self.device),
                torch.from_numpy(own.astype(np.int64)).to(self.device))

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        torch = _torch()
        cfg = dict(cfg or {})
        context = cfg.pop("__context", None)
        if context is None:
            raise ValueError(f"{self.name} cần cfg['__context'] (dùng run_folds)")
        self.cfg = {**DEFAULT_CFG, **{k: v for k, v in cfg.items() if not k.startswith("__")}}
        y = np.asarray(y_train, dtype=np.float32)
        if len(np.unique(y)) < 2:
            raise ValueError("Train chỉ có một lớp")
        self.columns = list(X_train.columns)
        self.prep = fit_prep(X_train)
        Xall = context["X"]
        if list(Xall.columns) != self.columns:
            raise ValueError("Cột ngữ cảnh khác cột train")
        Z = self.prep._transform(Xall).astype(np.float32)
        self._Z = np.vstack([Z, np.zeros((1, Z.shape[1]), np.float32)])
        self.ctx = CellContext(context["coin"], context["event_ts"])
        self.A = E.adjacency(self.ctx.coins, self.cfg["kinds"], self.cfg["include_indirect"])
        pos = X_train.index.to_numpy(dtype=np.int64)
        self._avail = np.zeros(self.ctx.n, dtype=bool); self._avail[pos] = True
        torch.manual_seed(self.seed); torch.set_num_threads(int(self.cfg["num_threads"]))
        self.device = pick_device(torch, self.cfg["device"])
        self.net = make_net(self.kind, self._Z.shape[1] + 1, self.A, self.cfg).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y, self.cfg["pos_weight_cap"]), device=self.device))
        rng, bs = np.random.default_rng(self.seed), int(self.cfg["batch_size"])
        self.net.train()
        for _ in range(int(self.cfg["epochs"])):
            order, tot = rng.permutation(len(pos)), 0.0
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                x, pr, own = self._batch(pos[b], use_avail=True)
                opt.zero_grad()
                loss = lossf(self.net(x, pr, own), torch.from_numpy(y[b]).to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg["grad_clip"])
                opt.step(); tot += float(loss.detach()) * len(b)
            self.loss_history_.append(tot / len(pos))
        self.net.eval()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        torch = _torch()
        if self.net is None:
            raise RuntimeError("Gọi fit() trước")
        if list(X.columns) != self.columns:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        pos = X.index.to_numpy(dtype=np.int64)
        out = np.empty(len(pos), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(pos), 2048):
                x, pr, own = self._batch(pos[s:s + 2048], use_avail=False)
                out[s:s + 2048] = torch.sigmoid(self.net(x, pr, own)).cpu().numpy()
        return out


class GraphSAGEModel(_GraphBase):
    name = "M5a_graphsage"
    kind = "sage"


class GATModel(_GraphBase):
    name = "M5b_gat"
    kind = "gat"

    def mean_attention(self, X: pd.DataFrame) -> pd.DataFrame:
        """Trọng số chú ý TRUNG BÌNH (tầng cuối, các head) giữa các coin trên các hàng X: bảng (dst, src, alpha). Chẩn đoán, không phải nhân quả."""
        torch = _torch()
        pos = X.index.to_numpy(dtype=np.int64)
        acc, cnt = None, None
        with torch.no_grad():
            for s in range(0, len(pos), 2048):
                x, pr, own = self._batch(pos[s:s + 2048], use_avail=False)
                self.net(x, pr, own)
                a = self.net.layers[-1].last_alpha.mean(-1)                      # (B,dst,src)
                both = pr[:, :, None] * pr[:, None, :]
                acc = (a * both).sum(0) if acc is None else acc + (a * both).sum(0)
                cnt = both.sum(0) if cnt is None else cnt + both.sum(0)
        m = (acc / cnt.clamp(min=1)).cpu().numpy()
        coins = self.ctx.coins
        return pd.DataFrame([dict(dst=coins[i], src=coins[j], alpha=float(m[i, j])) for i in range(len(coins)) for j in range(len(coins))
                             if cnt[i, j] > 0])
