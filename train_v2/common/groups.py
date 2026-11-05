# -*- coding: utf-8 -*-
"""
groups.py — nhóm nguồn (SPEC §5A) và các tập cột cho thí nghiệm RQ1: đơn nguồn S1…S6/S_FULL, bỏ-một-nhóm (LOGO), bậc cộng dồn L1…L6.

Chỉ thao tác trên TÊN cột (từ allowlist FINAL hoặc bản đồ nhóm dữ liệu giả); không đọc dữ liệu thật.

Quy ước nhóm (bám SPEC §5A và §19.1): A = giá (price, imb, cexdex); B = on-chain (supply/onchain, curve, flow);
C = DeFi (aave, maker, liquity, frax); D = reserve + oracle; E_macro = macro + FRED; E_news = tin.
Cờ `<feature>_missing` đi cùng nhóm của feature (cùng tiền tố, nên cùng subgroup).

Đơn vị "cohort" (SPEC §19.1 đánh dấu ✗ khi nguồn có đúng 0% ở một coin): một coin bị LOẠI khỏi lần chạy đơn nguồn của nhóm X
nếu mọi hàng của coin đó đều NaN ở MỌI cột của X. Loại bằng cách thu hẹp chỉ số của fold (giữ nguyên thiết kế fold), không chia lại fold.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .folds import MIN_POS, row_clusters
from .interfaces import Fold
from .runner import META_COLS

GROUPS = ("A", "B", "C", "D", "E_macro", "E_news")
SUBGROUP_TO_GROUP = {
    "A:price": "A", "A:imb": "A", "A:cexdex": "A",
    "B:onchain": "B", "B:flow": "B", "B:curve3": "B",
    "C:aave": "C", "C:maker": "C", "C:liquity": "C", "C:frax": "C",
    "D:reserve": "D", "D:oracle": "D",
    "E:macro": "E_macro", "E:fred": "E_macro", "E:news": "E_news",
}
SINGLE_SOURCE = {"S1": ("A",), "S2": ("B",), "S3": ("C",), "S4": ("D",), "S5": ("E_macro",), "S6": ("E_news",)}


def group_map_from_allowlist(allowlist: Mapping) -> dict[str, str]:
    """Cột (feature + cờ thiếu) -> nhóm SPEC. Lỗi nếu có cột không thuộc nhóm nào (không đoán)."""
    gof = allowlist["group_of"]
    cols = list(allowlist["features"]) + list(allowlist["missing_flags"])
    out, bad = {}, []
    for c in cols:
        sub = gof.get(c)
        if sub not in SUBGROUP_TO_GROUP:
            bad.append((c, sub))
        else:
            out[c] = SUBGROUP_TO_GROUP[sub]
    if bad:
        raise ValueError(f"Cột không thuộc nhóm SPEC nào: {bad[:5]}{' …' if len(bad) > 5 else ''}")
    return out


def columns_by_group(group_map: Mapping[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c, g in group_map.items():
        out.setdefault(g, []).append(c)
    return {g: sorted(v) for g, v in out.items()}


def _cols(group_map, groups: Iterable[str]) -> list[str]:
    by = columns_by_group(group_map)
    missing = [g for g in groups if g not in by]
    if missing:
        raise KeyError(f"Nhóm không có cột nào: {missing}")
    return sorted(c for g in groups for c in by[g])


def single_source_sets(group_map: Mapping[str, str]) -> dict[str, list[str]]:
    """S1…S6 (từng nhóm riêng) + S_FULL (mọi cột trong bản đồ)."""
    by = columns_by_group(group_map)
    out = {k: _cols(group_map, g) for k, g in SINGLE_SOURCE.items() if all(x in by for x in g)}
    out["S_FULL"] = sorted(group_map)
    return out


def logo_sets(group_map: Mapping[str, str]) -> dict[str, list[str]]:
    """RQ1-E2: FULL và FULL_MINUS_<nhóm> (bỏ đúng một nhóm SPEC khỏi toàn bộ cột)."""
    by = columns_by_group(group_map)
    full = sorted(group_map)
    out = {"FULL": full}
    for g in GROUPS:
        if g in by:
            out[f"FULL_MINUS_{g}"] = sorted(set(full) - set(by[g]))
    return out


def ladder_sets(group_map: Mapping[str, str]) -> dict[str, list[str]]:
    """SPEC §5E: L1=A, L2=A+B, L3=A+B+C, L4=+D, L5=+E_macro, L6=+E_news (L0 là luật M0, không phải tập cột)."""
    order = [("L1", ["A"]), ("L2", ["A", "B"]), ("L3", ["A", "B", "C"]), ("L4", ["A", "B", "C", "D"]),
             ("L5", ["A", "B", "C", "D", "E_macro"]), ("L6", ["A", "B", "C", "D", "E_macro", "E_news"])]
    by = columns_by_group(group_map)
    return {k: _cols(group_map, g) for k, g in order if all(x in by for x in g)}


# ------------------------------------------------------------------ chọn cột / cohort
def select_columns(cell: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Giữ cột meta + `cols`, GIỮ NGUYÊN thứ tự hàng (chỉ số vị trí của fold vẫn đúng) và attrs."""
    miss = [c for c in cols if c not in cell.columns]
    if miss:
        raise KeyError(f"Cell thiếu cột: {miss[:5]}")
    if set(cols) & set(META_COLS):
        raise ValueError("`cols` không được chứa cột meta (coin, event_ts, y, onset_ts)")
    keep = [c for c in cell.columns if c in META_COLS or c in set(cols)]
    out = cell[keep]
    out.attrs = dict(cell.attrs)
    return out


def coin_coverage(cell: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Mỗi coin: số hàng, tỷ lệ hàng có ít nhất một cột không-NaN trong `cols`."""
    has = cell[list(cols)].notna().any(axis=1)
    g = pd.DataFrame({"coin": cell["coin"].to_numpy(), "has": has.to_numpy()}).groupby("coin")["has"]
    return pd.DataFrame({"n_rows": g.size(), "coverage": g.mean()}).reset_index()


def eligible_coins(cell: pd.DataFrame, cols: Sequence[str]) -> list[str]:
    """Coin có ít nhất một giá trị không-NaN trong nhóm (SPEC §19.1: ✗ = đúng 0% thì loại)."""
    cv = coin_coverage(cell, cols)
    return sorted(cv.loc[cv["coverage"] > 0, "coin"])


def rows_with_column_not_na(cell: pd.DataFrame, column: str) -> np.ndarray:
    """SPEC §4 + D8: cohort có nghĩa khi so với M0 cần `A_dev_signed` không NaN.
    Trả về mặt nạ boolean theo hàng của `cell` (True = giữ). Dùng với `restrict_folds`."""
    if column not in cell.columns:
        raise KeyError(f"Cell không có cột {column!r}")
    return cell[column].notna().to_numpy()


def common_coins(cell: pd.DataFrame, group_map: Mapping[str, str], groups: Sequence[str] = GROUPS) -> list[str]:
    """Giao các coin đủ điều kiện của mọi nhóm (cohort chung để so sánh nguồn trên cùng tập coin)."""
    by = columns_by_group(group_map)
    sets = [set(eligible_coins(cell, by[g])) for g in groups if g in by]
    return sorted(set.intersection(*sets)) if sets else []


def restrict_folds(cell: pd.DataFrame, folds: list[Fold], keep_row: np.ndarray, *, min_test_rows: int = 1) -> list[Fold]:
    """Thu hẹp mọi fold về các hàng có keep_row=True; giữ nguyên thiết kế fold (cụm, purge, embargo, val).
    Đếm lại n_pos_*/n_ev_*/val_has_pos/status trong meta trên các hàng còn lại (validate_folds kiểm lại các số này).
    Fold còn 0 hàng train hoặc < min_test_rows hàng test bị bỏ."""
    keep_row = np.asarray(keep_row, dtype=bool)
    if len(keep_row) != len(cell):
        raise ValueError("keep_row phải có độ dài bằng số hàng của cell")
    y = cell["y"].to_numpy()
    rid, _ = row_clusters(cell)
    npos = lambda ix: int((y[ix] == 1).sum())
    nev = lambda ix: len(set(rid[ix].tolist()) - {-1})
    out = []
    for f in folds:
        tr, va, te = (a[keep_row[a]] for a in (f.train_idx, f.val_idx, f.test_idx))
        if len(tr) == 0 or len(te) < min_test_rows:
            continue
        meta = {**f.meta, "restricted": True, "n_test_before": int(len(f.test_idx)),
                "n_pos_train": npos(tr), "n_pos_val": npos(va), "n_pos_test": npos(te),
                "n_ev_train": nev(tr), "n_ev_val": nev(va), "n_ev_test": nev(te), "val_has_pos": bool(npos(va) > 0)}
        out.append(replace(f, train_idx=tr, val_idx=va, test_idx=te, meta=meta,
                           status="INSUFFICIENT_POS" if npos(te) < MIN_POS else "OK"))
    return out
