# -*- coding: utf-8 -*-
r"""
rgcn_models.py — R-GCN 2 tầng trên đồ thị run1 (3 họ cạnh TÁCH RIÊNG), ngoài train_v2/, không sửa mã run1.

Đồ thị, đặc trưng, fold, tiền xử lý, huấn luyện (8 epoch, hidden 32, dropout 0,2, AdamW lr 1e-3, pos_weight như M3, seed) = M5a của run1.
Chỉ khác tầng truyền thông điệp: thay "tự thân + trung bình láng giềng (ma trận kề NHỊ PHÂN gộp 3 họ)" của GraphSAGE bằng
    h'_i = ReLU( W_self h_i + Σ_r  W_r · mean_{j ∈ N_r(i), hiện diện} h_j ),   r ∈ {shared_pool, collateral_exposure, lending_link}
với mỗi họ cạnh một ma trận trọng số W_r riêng (Schlichtkrull và cs., R-GCN, không dùng basis decomposition vì chỉ 3 quan hệ).
Cạnh `collateral_exposure` có hướng USDC→DAI; hai họ còn lại vô hướng; cạnh gián tiếp (LUSD/FRAX qua 3CRV) giữ như run1 (include_indirect=True).

Hai chế độ (cfg["rgcn_mode"]):
  * "single": MỘT quan hệ = ma trận kề gộp của run1. Khi đó mô hình PHẢI tái lập đúng M5a của run1 (cổng G1): cùng thứ tự tạo tham số, cùng dòng RNG.
  * "three" (mặc định): ba quan hệ tách riêng. Hợp của ba ma trận phải bằng ma trận kề gộp của run1 (cổng G4: cùng topology, chỉ tách loại cạnh).
Lưu ý khi đọc: DAI–USDC xuất hiện ở cả `shared_pool` và `lending_link`, nên ở chế độ "three" cặp này nhận thông điệp qua hai quan hệ (hai ma trận W_r);
`collateral_exposure` chỉ có MỘT cạnh (USDC→DAI) nên W_collateral chỉ nhận gradient từ hàng của DAI. UST không có cạnh nào (nút cô lập) ở mọi chế độ.
"""
from __future__ import annotations

import numpy as np

from train_v2.graph import edges as E
from train_v2.graph import gnn_models as GM
from train_v2.seq.sequence_models import _torch

REL_KINDS = ("shared_pool", "collateral_exposure", "lending_link")


def make_net_rgcn(c_in: int, rel_adj: list, p: dict):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    adjs = [torch.tensor(a) for a in rel_adj]                 # mỗi a: [dst, src]

    class RGCNLayer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.w_self = nn.Linear(d, d)                      # cùng thứ tự tạo tham số với SAGELayer (w_self, rồi W quan hệ)
            self.w_rel = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in adjs])

        def forward(self, h, present):
            out = self.w_self(h)
            for adj, W in zip(adjs, self.w_rel):
                m = adj.to(h.device)[None] * present[:, None, :]            # chỉ láng giềng đang hiện diện
                deg = m.sum(-1, keepdim=True).clamp(min=1.0)
                out = out + W(torch.bmm(m, h) / deg)
            return F.relu(out)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            d = p["hidden"]
            self.inp, self.drop = nn.Linear(c_in, d), nn.Dropout(p["dropout"])
            self.layers = nn.ModuleList([RGCNLayer(d) for _ in range(p["layers"])])
            self.head = nn.Linear(d, 1)

        def forward(self, x, present, own):
            h = self.drop(F.relu(self.inp(x))) * present[..., None]
            for L in self.layers:
                h = self.drop(L(h, present)) * present[..., None]
            logit = self.head(h).squeeze(-1)
            return logit.gather(1, own[:, None]).squeeze(1)

    return Net()


def relation_matrices(coins, include_indirect: bool = True) -> list:
    return [E.adjacency(coins, (k,), include_indirect) for k in REL_KINDS]


class _RGCNMixin:
    """Ghi đè fit của _GraphBase: giữ nguyên huấn luyện, chỉ thay make_net (cùng cách R5 đã làm)."""
    name = "M5r_rgcn"
    kind = "sage"            # không dùng; giữ để _GraphBase hợp lệ

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        cfg = dict(cfg or {})
        mode = cfg.get("rgcn_mode", "three")
        if mode not in ("single", "three"):
            raise ValueError(f"rgcn_mode không hợp lệ: {mode}")
        self.rgcn_mode_ = mode
        orig = GM.make_net

        def mk(kind, c_in, A, p):
            coins = self.ctx.coins
            if mode == "single":
                rel = [A]                                          # A = ma trận kề gộp của run1 (E.adjacency(coins, kinds, include_indirect))
            else:
                rel = relation_matrices(coins, p["include_indirect"])
                union = (np.sum(rel, axis=0) > 0)
                if not (union == (A > 0)).all():                   # G4 ngay trong mô hình: cùng topology với run1
                    raise RuntimeError("Hợp ba họ cạnh khác ma trận kề gộp của run1")
            self.relation_edges_ = {("union" if mode == "single" else k): int((a > 0).sum()) for a, k in zip(rel, ("union",) if mode == "single" else REL_KINDS)}
            return make_net_rgcn(c_in, rel, p)

        GM.make_net = mk
        try:
            return super().fit(X_train, y_train, X_val, y_val, cfg)
        finally:
            GM.make_net = orig


class RGCN3Model(_RGCNMixin, GM._GraphBase):
    """M5r: R-GCN, 3 quan hệ tách riêng."""


class RGCN1Model(_RGCNMixin, GM._GraphBase):
    """Chỉ để kiểm cổng G1: 1 quan hệ gộp == GraphSAGE M5a của run1."""
    name = "M5r_single"

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        cfg = dict(cfg or {}); cfg["rgcn_mode"] = "single"
        return super().fit(X_train, y_train, X_val, y_val, cfg)
