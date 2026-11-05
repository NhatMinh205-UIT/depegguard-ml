# -*- coding: utf-8 -*-
"""
edges.py — danh sách cạnh đồ thị lây lan (SPEC §12.1), MỖI CẠNH GHI NGUỒN. Cạnh không có nguồn dữ liệu thì KHÔNG đưa vào đồ thị
(chỉ ghi ở EXCLUDED kèm lý do). Không dùng tương quan cuốn chiếu làm cạnh.

Nguồn: kiểm kê dữ liệu trong Project (`claude/onchain_inventory_report_2026-10-15.md`, `claude/data_inventory_final_2026-10-24.md`,
`claude/feature_source_review_2026-10-24.md`) và cột trong allowlist FINAL. Chưa đối chiếu với XY thật (chưa có GOLD) => mọi cạnh có
`verified=False`; quyết định D14 chờ Minh xác nhận bảng này trước khi chạy dữ liệu thật.
Hướng: cạnh `directed=True` chỉ truyền thông điệp src -> dst; còn lại hai chiều.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

KINDS = ("shared_pool", "collateral_exposure", "lending_link")


@dataclass(frozen=True)
class Edge:
    kind: str
    src: str
    dst: str
    directed: bool
    source: str          # file/bảng/cột dữ liệu làm bằng chứng
    note: str = ""
    verified: bool = False
    indirect: bool = False   # True = qua trung gian (metapool-3CRV), không cùng pool trực tiếp

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind phải thuộc {KINDS}")
        if not self.source.strip():
            raise ValueError("Cạnh không có nguồn thì không được đưa vào")
        if self.src == self.dst:
            raise ValueError("Không cho cạnh tự vòng")


_P3 = "raw/msca_dn/Curve/curve_3pool_hourly (bal/w/TVL DAI-USDC-USDT; cột allowlist B_curve_*_3pool, B3_curve_*)"
_UNI = "Uniswap v3 DAI/USDC (fee 100, 500) và USDC/USDT 0x3416 (silver uniswap_pair_hourly; cột A_cexdex_dex_*)"
_AAVE = "raw/aave hourly (Aave v2/v3: DAI, USDC, USDT; USDe chỉ v3 từ 2024-06-06; cột allowlist C_aave_*)"
_META = "raw/B_onchain_dex/curve_prices/ethereum/{coin}/{{tvl,snapshots,volume}} — metapool {pool} ghép với 3CRV (LP của 3pool DAI/USDC/USDT)"

EDGES: tuple[Edge, ...] = (
    # shared_pool — 3pool và Uniswap (đủ dữ liệu từ 2020-09 / 2022-01)
    Edge("shared_pool", "DAI", "USDC", False, _P3 + "; " + _UNI),
    Edge("shared_pool", "DAI", "USDT", False, _P3),
    Edge("shared_pool", "USDC", "USDT", False, _P3 + "; " + _UNI),
    # shared_pool gián tiếp qua metapool 3CRV của LUSD và FRAX (dữ liệu raw có, mức độ ghép vào XY cần Minh xác nhận)
    *[Edge("shared_pool", c, k, False, _META.format(coin=c, pool={"LUSD": "LUSD3CRV-f", "FRAX": "FRAX3CRV-f"}[c]),
           note="qua 3CRV, không phải cùng pool trực tiếp", indirect=True) for c in ("LUSD", "FRAX") for k in ("DAI", "USDC", "USDT")],
    # collateral_exposure — USDC làm tài sản bảo chứng của DAI (Maker/PSM)
    Edge("collateral_exposure", "USDC", "DAI", True, "raw/maker collateral (USDC trong 40 token); cột allowlist C_maker_usdc_share, C_maker_total_collateral_usd",
         note="thông điệp đi từ USDC sang DAI"),
    # lending_link — cùng thị trường Aave
    Edge("lending_link", "DAI", "USDC", False, _AAVE), Edge("lending_link", "DAI", "USDT", False, _AAVE),
    Edge("lending_link", "USDC", "USDT", False, _AAVE),
    *[Edge("lending_link", "USDe", k, False, _AAVE, note="chỉ từ 2024-06-06") for k in ("DAI", "USDC", "USDT")],
)

# Quan hệ kinh tế có thật nhưng KHÔNG có dữ liệu trong bộ hiện tại => không vào đồ thị.
EXCLUDED: tuple[dict, ...] = (
    dict(src="UST", dst="DAI/USDC/USDT", kind="shared_pool", reason="pool UST-3CRV: raw/curve_ust trống, chưa thu (onchain_missing_sources)"),
    dict(src="FRAX", dst="USDC", kind="collateral_exposure", reason="FRAXBP / FRAX-USDC và collateral USDC của FRAX: không có dữ liệu pool"),
    dict(src="LUSD/FRAX/UST", dst="*", kind="lending_link", reason="không xuất hiện ở Aave/Uniswap/Maker trong bộ dữ liệu"),
    dict(src="USDe", dst="*", kind="shared_pool", reason="không có pool Curve/Uniswap của USDe trong bộ dữ liệu"),
)


def edge_table(coins: Sequence[str] | None = None) -> list[dict]:
    keep = None if coins is None else set(coins)
    return [asdict(e) for e in EDGES if keep is None or (e.src in keep and e.dst in keep)]


def adjacency(coins: Sequence[str], kinds: Sequence[str] = KINDS, include_indirect: bool = True) -> np.ndarray:
    """A[dst, src] = 1 nếu thông điệp đi src -> dst (đối xứng cho cạnh không hướng). Chỉ cạnh có CẢ HAI coin trong `coins`."""
    idx = {c: i for i, c in enumerate(coins)}
    A = np.zeros((len(coins), len(coins)), dtype=np.float32)
    for e in EDGES:
        if e.kind in kinds and e.src in idx and e.dst in idx and (include_indirect or not e.indirect):
            A[idx[e.dst], idx[e.src]] = 1.0
            if not e.directed:
                A[idx[e.src], idx[e.dst]] = 1.0
    return A


def isolated_coins(coins: Sequence[str], kinds: Sequence[str] = KINDS, include_indirect: bool = True) -> list[str]:
    A = adjacency(coins, kinds, include_indirect)
    return [c for i, c in enumerate(coins) if A[i].sum() == 0 and A[:, i].sum() == 0]
