# -*- coding: utf-8 -*-
"""
folds.py — chia dữ liệu theo SPEC §13: LOEO (chính), LOSO, walk-forward.

Đầu vào `cell` (xem interfaces.load_cell): cột `coin`, `event_ts`, `y`, `onset_ts`; attrs["horizon_h"];
tùy chọn attrs["events"] (toàn bộ onset). Đầu ra: list[Fold] với chỉ số VỊ TRÍ (iloc) của `cell`.

Quy tắc áp dụng (tất cả đều có test, và `validate_folds` kiểm lại độc lập):
  1. Hàng cùng cụm sự kiện nằm trọn một phía. "Cụm" = cụm HỆ THỐNG xuyên coin (eval_scoring.systemic_clusters,
     khoảng cách onset > 72h). Hàng dương thuộc cụm của onset mà nó dự báo. Ưu tiên giữ: test > val > train.
  2. Purge 24h + embargo 24h quanh test (và quanh val) bằng eval_scoring.purge_embargo_mask.
  3. LOEO: test = [onset đầu cụm − 7 ngày, onset cuối cụm + 7 ngày], mọi coin; train loại cùng khoảng đó.
  4. LOSO: test = mọi hàng của một coin; train = 6 coin còn lại (dương cùng cụm với sự kiện test bị loại khỏi train).
  5. Walk-forward: cửa sổ mở rộng, test 90 ngày liên tiếp; train chỉ gồm thời gian trước test.
  6. Test có dưới 10 hàng dương => status "INSUFFICIENT_POS" (vẫn trả về fold, không bỏ im lặng; bước tổng hợp
     quyết định bỏ khỏi aggregate theo SPEC §13).

CÁC ĐIỂM SPEC r2 CHƯA NÓI đã được chốt ở docs/SPEC_DECISIONS_2026-11-04.md (D1-D5): đơn vị LOEO, nơi lấy
validation (khối 30 ngày, phân tầng để có ít nhất một cụm dương), fold ít dương, walk-forward, LOSO.
Đổi tham số thì đổi trong addendum trước, không đổi ngầm ở đây.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from . import paths
from .interfaces import Fold, Scheme

PURGE_H = 24
EMBARGO_H = 24
LOEO_DAYS = 7
MIN_POS = 10
WF_TEST_DAYS = 90
WF_MIN_TRAIN_DAYS = 365
WF_VAL_DAYS = 90
VAL_FRAC = 0.20
VAL_BLOCK_DAYS = 30
MIN_CLUSTERS_FOR_VAL_POS = 4  # dưới mức này (ít cụm dương trong train) không ép validation có hàng dương

_H = np.timedelta64(1, "h")
_D = np.timedelta64(1, "D")


# ---------------------------------------------------------------- tiện ích
def _ns(x) -> np.ndarray:
    """Chuỗi thời gian -> datetime64[ns] (UTC, bỏ tz). Tránh phụ thuộc đơn vị ns/µs của pandas."""
    s = pd.to_datetime(pd.Series(x).reset_index(drop=True), utc=True)
    return s.dt.tz_localize(None).to_numpy().astype("datetime64[ns]")


def _ts(v) -> pd.Timestamp:
    return pd.Timestamp(v).tz_localize("UTC") if pd.Timestamp(v).tzinfo is None else pd.Timestamp(v)


def _keep_mask(t: np.ndarray, lo: np.datetime64, hi: np.datetime64) -> np.ndarray:
    """True = giữ hàng train. Dùng đúng eval_scoring.purge_embargo_mask (vùng loại = [lo-48h, hi+24h])."""
    ES = paths.load_eval_scoring()
    return np.asarray(ES.purge_embargo_mask(t, _ts(lo), _ts(hi), horizon_h=PURGE_H, embargo_h=EMBARGO_H))


def _require(cell: pd.DataFrame) -> int:
    for c in ("coin", "event_ts", "y", "onset_ts"):
        if c not in cell.columns:
            raise KeyError(f"cell thiếu cột bắt buộc: {c}")
    h = cell.attrs.get("horizon_h")
    if not h:
        raise KeyError('cell.attrs["horizon_h"] chưa đặt')
    return int(h)


# ---------------------------------------------------------------- cụm sự kiện
def row_clusters(cell: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Trả về (cluster_id theo hàng, bảng sự kiện có cluster_id). Hàng không dương => -1.

    Cụm hệ thống tính trên attrs["events"] nếu có (đủ sự kiện), nếu không thì trên onset_ts của hàng dương.
    """
    _require(cell)
    ES = paths.load_eval_scoring()
    ev = cell.attrs.get("events")
    if ev is None:
        ev = cell.loc[cell["y"] == 1, ["coin", "onset_ts"]]
    ev = ev[["coin", "onset_ts"]].drop_duplicates().reset_index(drop=True).copy()
    ev["onset_ts"] = pd.to_datetime(ev["onset_ts"], utc=True)
    ev = ES.systemic_clusters(ev)  # sắp theo onset, thêm cluster_id
    ev["_on"] = _ns(ev["onset_ts"]).astype("int64")

    rid = np.full(len(cell), -1, dtype=np.int64)
    pos = np.flatnonzero((cell["y"] == 1).to_numpy())
    if len(pos):
        keys = pd.DataFrame(
            {"coin": cell["coin"].to_numpy()[pos], "_on": _ns(cell["onset_ts"])[pos].astype("int64")}
        )
        m = keys.merge(ev[["coin", "_on", "cluster_id"]].drop_duplicates(["coin", "_on"]), on=["coin", "_on"], how="left")
        if m["cluster_id"].isna().any():
            raise ValueError("Có hàng y=1 mà onset_ts không nằm trong bảng sự kiện (events).")
        rid[pos] = m["cluster_id"].to_numpy().astype(np.int64)
    return rid, ev


def _enforce_cluster_sides(rid, train, val, test):
    """Cụm có hàng dương ở phía ưu tiên cao hơn thì xóa hàng dương cùng cụm ở phía thấp hơn."""
    tc = np.unique(rid[test]); tc = tc[tc >= 0]
    val = val[~np.isin(rid[val], tc)] if len(tc) else val
    vc = np.unique(rid[val]); vc = vc[vc >= 0]
    drop = np.union1d(tc, vc)
    train = train[~np.isin(rid[train], drop)] if len(drop) else train
    return train, val


def _val_blocks(pool: np.ndarray, t: np.ndarray, frac: float, rng, rid: Optional[np.ndarray] = None) -> tuple[np.ndarray, list]:
    """Chọn khối 30 ngày ngẫu nhiên làm validation. Trả về (chỉ số val, [(min_t, max_t) từng khối]).

    Phân tầng: nếu train còn >= MIN_CLUSTERS_FOR_VAL_POS cụm dương mà khối ngẫu nhiên không trúng cụm nào, thêm
    các khối chứa hàng dương của MỘT cụm (chọn ngẫu nhiên theo seed). Lý do: dữ liệu chỉ có ~8 cụm hệ thống từ
    2021, nếu để may rủi thì ~1/5 fold có validation không có hàng dương (không calibration/chọn θ_rule được).
    """
    if len(pool) == 0:
        return pool, []
    t0 = t[pool].min()
    bid = ((t[pool] - t0) // (VAL_BLOCK_DAYS * _D)).astype(np.int64)
    ub = np.unique(bid)
    rng.shuffle(ub)
    target, cnt, chosen = frac * len(pool), 0, []
    for b in ub:
        if cnt >= target:
            break
        chosen.append(b)
        cnt += int((bid == b).sum())
    if rid is not None:
        pr = rid[pool]
        clusters = np.unique(pr[pr >= 0])
        in_val = np.isin(bid, chosen)
        if len(clusters) >= MIN_CLUSTERS_FOR_VAL_POS and not (pr[in_val] >= 0).any():
            pick = rng.choice(np.sort(clusters))
            chosen = list(chosen) + [b for b in np.unique(bid[pr == pick]) if b not in chosen]
    sel = np.isin(bid, chosen)
    blocks = [(t[pool][bid == b].min(), t[pool][bid == b].max()) for b in sorted(set(int(c) for c in chosen))]
    return pool[sel], blocks


def _finish(cell_y, rid, scheme, fold_id, train, val, test, extra) -> Fold:
    train, val = _enforce_cluster_sides(rid, np.asarray(train), np.asarray(val), np.asarray(test))
    npos = lambda ix: int((cell_y[ix] == 1).sum())  # noqa: E731
    n_te = npos(test)
    nev = lambda ix: int(len(set(rid[ix].tolist()) - {-1}))  # noqa: E731  số CỤM sự kiện có hàng dương
    meta = dict(extra, scheme=scheme, n_pos_train=npos(train), n_pos_val=npos(val), n_pos_test=n_te,
                n_ev_train=nev(train), n_ev_val=nev(val), n_ev_test=nev(test), val_has_pos=bool(npos(val) > 0))
    return Fold(
        fold_id=fold_id,
        train_idx=np.sort(train).astype(np.int64),
        val_idx=np.sort(val).astype(np.int64),
        test_idx=np.sort(np.asarray(test)).astype(np.int64),
        status="OK" if n_te >= MIN_POS else "INSUFFICIENT_POS",
        meta=meta,
    )


# ---------------------------------------------------------------- các scheme
def make_folds(
    cell: pd.DataFrame,
    scheme: Scheme,
    *,
    scope_start: Optional[str] = None,
    val_frac: float = VAL_FRAC,
    seed: int = paths.SEED,
) -> list[Fold]:
    """scope_start: ví dụ "2021-01-01" cho phạm vi (b) của SPEC §14; hàng trước mốc này bị bỏ khỏi mọi phía."""
    _require(cell)
    t = _ns(cell["event_ts"])
    y = cell["y"].to_numpy()
    coin = cell["coin"].to_numpy()
    rid, ev = row_clusters(cell)
    inscope = np.ones(len(cell), bool) if scope_start is None else t >= np.datetime64(pd.Timestamp(scope_start).tz_localize(None), "ns")

    folds: list[Fold] = []
    if scheme == "loeo":
        ev_s = ev[ev["onset_ts"] >= _ts(scope_start)] if scope_start else ev
        spans = ev_s.groupby("cluster_id")["onset_ts"].agg(["min", "max"])
        for k, (cid, r) in enumerate(spans.iterrows()):
            ws = np.datetime64(r["min"].tz_convert("UTC").tz_localize(None), "ns") - LOEO_DAYS * _D
            we = np.datetime64(r["max"].tz_convert("UTC").tz_localize(None), "ns") + LOEO_DAYS * _D
            test = np.flatnonzero(inscope & (t >= ws) & (t <= we))
            pool = np.flatnonzero(inscope & _keep_mask(t, ws, we))
            pool = pool[~np.isin(pool, test)]
            rng = np.random.default_rng(seed + k)
            val, blocks = _val_blocks(pool, t, val_frac, rng, rid)
            train = pool[~np.isin(pool, val)]
            for lo, hi in blocks:  # purge + embargo quanh từng khối validation
                train = train[_keep_mask(t[train], lo, hi)]
            folds.append(_finish(y, rid, "loeo", f"loeo_c{int(cid)}", train, val, test,
                                 dict(cluster_id=int(cid), test_window=(_ts(ws), _ts(we)),
                                      val_blocks=[(_ts(a), _ts(b)) for a, b in blocks])))
    elif scheme == "loso":
        for k, c in enumerate(sorted(pd.unique(coin))):
            test = np.flatnonzero(inscope & (coin == c))
            pool = np.flatnonzero(inscope & (coin != c))
            rng = np.random.default_rng(seed + k)
            val, blocks = _val_blocks(pool, t, val_frac, rng, rid)
            train = pool[~np.isin(pool, val)]
            for lo, hi in blocks:
                train = train[_keep_mask(t[train], lo, hi)]
            folds.append(_finish(y, rid, "loso", f"loso_{c}", train, val, test,
                                 dict(test_coin=str(c), test_window=None,
                                      val_blocks=[(_ts(a), _ts(b)) for a, b in blocks])))
    elif scheme == "walkforward":
        tt = t[inscope]
        t_min, t_max = tt.min(), tt.max()
        start = t_min + WF_MIN_TRAIN_DAYS * _D
        k = 0
        while start <= t_max:
            end = start + WF_TEST_DAYS * _D - _H  # cửa sổ [start, start+90d)
            test = np.flatnonzero(inscope & (t >= start) & (t <= end))
            if len(test):
                pool = np.flatnonzero(inscope & (t < start) & _keep_mask(t, start, end))
                if len(pool):
                    vs = t[pool].max() - WF_VAL_DAYS * _D
                    val = pool[t[pool] > vs]
                    train = pool[t[pool] <= vs]
                    if len(val):
                        train = train[_keep_mask(t[train], t[val].min(), t[val].max())]
                    folds.append(_finish(y, rid, "walkforward", f"wf_{k}", train, val, test,
                                         dict(test_window=(_ts(start), _ts(end)),
                                              val_blocks=[(_ts(t[val].min()), _ts(t[val].max()))] if len(val) else [])))
                    k += 1
            start = start + WF_TEST_DAYS * _D
    else:
        raise ValueError(f"scheme không hợp lệ: {scheme}")
    return folds


# ---------------------------------------------------------------- kiểm độc lập
def validate_folds(cell: pd.DataFrame, folds: list[Fold]) -> list[str]:
    """Kiểm lại các ràng buộc SPEC §13 trên danh sách fold. Trả về danh sách vi phạm (rỗng = sạch).
    Viết độc lập với make_folds để bắt lỗi của chính make_folds (và dùng cho ca tiêm lỗi trong test)."""
    errs: list[str] = []
    t = _ns(cell["event_ts"]); y = cell["y"].to_numpy(); coin = cell["coin"].to_numpy()
    rid, _ = row_clusters(cell)
    n = len(cell)
    for f in folds:
        tag = f.fold_id
        tr, va, te = f.train_idx, f.val_idx, f.test_idx
        for nm, ix in (("train", tr), ("val", va), ("test", te)):
            if len(ix) and (ix.min() < 0 or ix.max() >= n):
                errs.append(f"{tag}: chỉ số {nm} ngoài phạm vi")
        if any(len(ix) and (ix.min() < 0 or ix.max() >= n) for ix in (tr, va, te)):
            continue  # chỉ số hỏng: các kiểm tra dưới đây không còn nghĩa
        for a, b, nm in ((tr, va, "train∩val"), (tr, te, "train∩test"), (va, te, "val∩test")):
            if len(np.intersect1d(a, b)):
                errs.append(f"{tag}: {nm} giao nhau")
        # cụm dương không nằm ở hai phía
        sides = {"train": set(rid[tr]) - {-1}, "val": set(rid[va]) - {-1}, "test": set(rid[te]) - {-1}}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            both = sides[a] & sides[b]
            if both:
                errs.append(f"{tag}: cụm {sorted(both)[:3]} có hàng dương ở cả {a} và {b}")
        # purge/embargo quanh test và val
        win = f.meta.get("test_window")
        if win is not None and len(tr):
            lo = np.datetime64(win[0].tz_localize(None), "ns") - (PURGE_H + EMBARGO_H) * _H
            hi = np.datetime64(win[1].tz_localize(None), "ns") + EMBARGO_H * _H
            if ((t[tr] >= lo) & (t[tr] <= hi)).any():
                errs.append(f"{tag}: train nằm trong vùng purge/embargo quanh test")
        for a, b in f.meta.get("val_blocks", []):
            lo = np.datetime64(a.tz_localize(None), "ns") - (PURGE_H + EMBARGO_H) * _H
            hi = np.datetime64(b.tz_localize(None), "ns") + EMBARGO_H * _H
            if len(tr) and ((t[tr] >= lo) & (t[tr] <= hi)).any():
                errs.append(f"{tag}: train nằm trong vùng purge/embargo quanh val")
        sch = f.meta.get("scheme")
        if sch == "loso":
            c = f.meta["test_coin"]
            if len(te) and not (coin[te] == c).all():
                errs.append(f"{tag}: test chứa coin khác {c}")
            if len(tr) and (coin[tr] == c).any():
                errs.append(f"{tag}: train chứa coin test {c}")
            if len(va) and (coin[va] == c).any():
                errs.append(f"{tag}: val chứa coin test {c}")
        if sch == "walkforward" and len(tr) and len(te) and t[tr].max() >= t[te].min():
            errs.append(f"{tag}: train không nằm hoàn toàn trước test")
        if f.meta.get("n_ev_test") is not None and f.meta["n_ev_test"] != len(set(rid[te].tolist()) - {-1}):
            errs.append(f"{tag}: n_ev_test trong meta không khớp")
        npos = int((y[te] == 1).sum())
        if npos != f.meta.get("n_pos_test", npos):
            errs.append(f"{tag}: n_pos_test trong meta không khớp")
        if (npos < MIN_POS) != (f.status == "INSUFFICIENT_POS"):
            errs.append(f"{tag}: status không khớp số dương test ({npos})")
    return errs


def summarize_folds(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame(
        [dict(fold_id=f.fold_id, status=f.status, n_train=len(f.train_idx), n_val=len(f.val_idx),
              n_test=len(f.test_idx), n_pos_train=f.meta["n_pos_train"], n_pos_val=f.meta["n_pos_val"],
              n_pos_test=f.meta["n_pos_test"], n_ev_test=f.meta["n_ev_test"],
              n_ev_val=f.meta["n_ev_val"], val_has_pos=f.meta["val_has_pos"]) for f in folds]
    )
