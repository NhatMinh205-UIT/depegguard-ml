# -*- coding: utf-8 -*-
"""
aggregate.py — gộp dự đoán out-of-fold (OOF) và chấm điểm theo SPEC TRAIN_V2 r2 §7–§9 và
docs/SPEC_DECISIONS_2026-11-04.md (D3, D6).

Đầu vào là `oof` do `common.runner.run_folds` sinh ra (một hàng cho mỗi hàng test của mỗi fold):
    fold_id, row, coin, event_ts, y, onset_ts, score, theta (FPR≤1%), theta5 (FPR≤5%), calibrated, val_has_pos
và `events` = DataFrame(coin, onset_ts) của MỌI onset (cell.attrs["events"]).

Nguyên tắc (đã đăng ký trước, không đổi sau khi thấy kết quả):
  * θ của mỗi fold được fit trên VALIDATION của fold đó rồi đóng băng (runner). Ở đây không fit gì cả.
  * Fold bị đánh dấu INSUFFICIENT_POS (< 10 hàng dương ở test) VẪN nằm trong OOF gộp; chỉ gắn cờ (D3).
  * Quy tắc cảnh báo: `score >= θ` (khớp eval_scoring.lead_time_hours). Hàng không có θ (validation không có hàng âm)
    không được tính vào chỉ số điểm vận hành và được đếm riêng, không điền giá trị.
  * Đơn vị bootstrap = CỤM hệ thống xuyên coin (72h, eval_scoring.systemic_clusters), không phải hàng (SPEC §7.7).
    Hàng âm trong ±7 ngày của một cụm thuộc cụm đó; hàng âm còn lại chia thành khối nền 30 ngày.
  * PR-AUC gộp kèm cảnh báo "điểm số giữa các fold chưa chắc cùng thang" (D3-3).
  * D3-5: ít hàng dương / ít cụm dương => `INSUFFICIENT_POWER` (vẫn trả ước lượng và khoảng tin cậy).
  * D6: `exclude_lusd_only_clusters=True` bỏ các cụm chỉ-LUSD (phân tích độ nhạy, không phải cơ sở chọn mô hình).
  * Mọi hàm chấm điểm nền (PR-AUC, lead time, cụm) lấy từ `eval_scoring` đã đóng băng.

Định nghĩa chỉ số:
  event_recall_fpr{1,5}   = tỷ lệ sự kiện có ≥ 1 cảnh báo trên một hàng dương của nó (tức trong cửa sổ nhãn (t, t+h]).
  recall_rows_fpr{1,5}    = tỷ lệ hàng dương bị cảnh báo; precision_fpr{1,5} = TP/(TP+FP) trên mọi hàng có θ.
  lead_time_*             = eval_scoring.lead_time_hours, nhìn lại tối đa `lookback_h` (mặc định 24h) trước onset; chỉ tính
                            sự kiện có cảnh báo TRƯỚC onset; cảnh báo sau onset không tạo lead (không âm).
  fa_*_per_month_coin     = cảnh báo giả / (giờ-coin / 730.5), chỉ trên hàng âm NGOÀI vùng sự kiện (±7 ngày quanh cụm).
                            Với LOEO phần này rỗng (test chỉ gồm vùng sự kiện) => NaN; có nghĩa với walk-forward.
  fa_per_event_fpr{1,5}   = số cảnh báo giả (hàng âm) trong 7 ngày trước onset, trung bình trên sự kiện.
  brier, ece (10 bin), reliability: chỉ khi `probabilistic=True` (M0 là luật, không phải xác suất).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from train_v2.common import paths

N_BOOT = 1000
HOURS_PER_MONTH = 730.5
EVENT_REGION_DAYS = 7
BACKGROUND_BLOCK_DAYS = 30
LOOKBACK_H = 24
ECE_BINS = 10
MIN_POS_ROWS = 30          # dưới mức này: INSUFFICIENT_POWER (ô 1h ở phạm vi từ 2021 chỉ có 14 hàng dương)
MIN_POS_CLUSTERS = 5       # SPEC §8: bảng MDE bắt đầu từ 5 cụm
MIN_POS_ROWS_PER_FOLD = 10  # SPEC §13 / D3-1
SD_DELTA = 0.143           # SPEC §8, từ C3b-1
SCALE_NOTE = "PR-AUC gộp: điểm số giữa các fold chưa chắc cùng thang (hiệu chỉnh theo từng fold)."

_NS_H = 3_600_000_000_000
_NS_D = 24 * _NS_H
_BG = 1_000_000  # id đơn vị >= _BG là khối nền


def mde(n_clusters: int) -> float:
    """Mức khác biệt nhỏ nhất phát hiện được (95%, power 80%), SPEC §8: 2.8·SD/√n (n=8 → 0.142)."""
    return float(2.8 * SD_DELTA / math.sqrt(n_clusters)) if n_clusters > 0 else float("nan")


def _ns(x) -> np.ndarray:
    s = pd.to_datetime(pd.Series(x).reset_index(drop=True), utc=True)
    return s.dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype("int64")


def _roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)  # trung bình hạng cho điểm trùng
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _ece_brier(y, s, bins=ECE_BINS):
    b = np.minimum((np.clip(s, 0, 1) * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins).astype(float)
    sp = np.bincount(b, weights=s, minlength=bins)
    yp = np.bincount(b, weights=y.astype(float), minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        conf, acc = sp / n, yp / n
    ece = float(np.nansum(n * np.abs(conf - acc)) / n.sum()) if n.sum() else float("nan")
    return float(np.mean((s - y) ** 2)), ece, pd.DataFrame({"bin": range(bins), "n": n.astype(int), "mean_pred": conf, "frac_pos": acc})


def _pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if len(a) else float("nan")


def _div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


REQUIRED = ("fold_id", "row", "coin", "event_ts", "y", "onset_ts", "score", "theta")


class _Prep:
    """Chuẩn bị một lần: gán đơn vị (cụm / khối nền), sổ sự kiện, tổng theo đơn vị để bootstrap nhanh."""

    def __init__(self, oof: pd.DataFrame, events: pd.DataFrame, *, horizon_h: int, probabilistic: bool,
                 exclude_lusd_only_clusters: bool, lookback_h: int, event_region_days: int):
        miss = [c for c in REQUIRED if c not in oof.columns]
        if miss:
            raise KeyError(f"oof thiếu cột: {miss}")
        if oof.duplicated(["fold_id", "row"]).any():
            raise ValueError("oof có (fold_id, row) trùng")
        if not np.isfinite(oof["score"].to_numpy(float)).all():
            raise ValueError("oof có score NaN/inf: mô hình phải trả điểm hữu hạn")
        if not oof["y"].isin([0, 1]).all():
            raise ValueError("y phải thuộc {0,1}")
        self.ES = paths.load_eval_scoring()
        self.horizon_h, self.lookback_h, self.probabilistic = int(horizon_h), int(lookback_h), probabilistic
        o = oof.sort_values(["fold_id", "row"], kind="stable").reset_index(drop=True)
        if probabilistic and (o["score"].min() < 0 or o["score"].max() > 1):
            raise ValueError("probabilistic=True nhưng score ngoài [0,1]")
        t = _ns(o["event_ts"])
        y = o["y"].to_numpy().astype(np.int8)
        coin = o["coin"].astype(str).to_numpy()
        on_row = _ns(o["onset_ts"])
        n = len(o)

        # ---- cụm hệ thống từ MỌI onset
        ev = events[["coin", "onset_ts"]].drop_duplicates().copy()
        ev["coin"] = ev["coin"].astype(str)
        ev["onset_ts"] = pd.to_datetime(ev["onset_ts"], utc=True)
        ev = self.ES.systemic_clusters(ev)
        ev["on"] = _ns(ev["onset_ts"])
        g = ev.groupby("cluster_id")
        cl = pd.DataFrame({"first": g["on"].min(), "last": g["on"].max(), "n_events": g.size(),
                           "coins": g["coin"].agg(lambda s: tuple(sorted(set(s))))})
        cl["lusd_only"] = cl["coins"].map(lambda c: c == ("LUSD",))
        self.clusters_all = cl

        # ---- hàng dương -> cụm theo (coin, onset); hàng âm -> cụm gần nhất trong ±event_region_days
        cid = np.full(n, -1, dtype=np.int64)
        pos = np.flatnonzero(y == 1)
        if len(pos):
            k = pd.DataFrame({"coin": coin[pos], "on": on_row[pos]})
            m = k.merge(ev[["coin", "on", "cluster_id"]].drop_duplicates(["coin", "on"]), on=["coin", "on"], how="left")
            if m["cluster_id"].isna().any():
                raise ValueError("Có hàng y=1 mà (coin, onset_ts) không nằm trong `events`")
            cid[pos] = m["cluster_id"].to_numpy().astype(np.int64)
        reg = event_region_days * _NS_D
        best = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        neg = y == 0
        for c, r in cl.iterrows():
            inwin = neg & (t >= r["first"] - reg) & (t <= r["last"] + reg)
            if not inwin.any():
                continue
            d = np.maximum(np.maximum(r["first"] - t, t - r["last"]), 0)
            better = inwin & (d < best)
            cid[better] = c
            best[better] = d[better]

        self.lusd_only_ids = [int(c) for c in cl.index[cl["lusd_only"]]]
        keep = np.ones(n, bool)
        if exclude_lusd_only_clusters and self.lusd_only_ids:
            keep = ~np.isin(cid, self.lusd_only_ids)
        self.n_rows_dropped_lusd = int((~keep).sum())
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            raise ValueError("Không còn hàng nào sau khi lọc")
        o = o.iloc[idx].reset_index(drop=True)
        t, y, coin, on_row, cid = t[idx], y[idx], coin[idx], on_row[idx], cid[idx]
        score = o["score"].to_numpy(float)
        theta = o["theta"].to_numpy(float)
        theta5 = o["theta5"].to_numpy(float) if "theta5" in o.columns else np.full(len(o), np.nan)

        unit_raw = cid.copy()
        bgm = unit_raw < 0
        if bgm.any():
            unit_raw[bgm] = _BG + ((t[bgm] - t.min()) // (BACKGROUND_BLOCK_DAYS * _NS_D)).astype(np.int64)
        uniq, unit = np.unique(unit_raw, return_inverse=True)
        self.U = len(uniq)
        self.unit_id = uniq  # < _BG: id cụm; >= _BG: khối nền
        self.o, self.t, self.y, self.coin, self.on_row = o, t, y, coin, on_row
        self.score, self.theta, self.theta5, self.unit = score, theta, theta5, unit
        order = np.argsort(unit, kind="stable")
        cuts = np.searchsorted(unit[order], np.arange(self.U + 1))
        self.unit_rows = [order[cuts[u]:cuts[u + 1]] for u in range(self.U)]

        # ---- cờ cảnh báo (θ NaN => không cảnh báo và bị loại khỏi chỉ số điểm vận hành)
        self.has1, self.has5 = np.isfinite(theta), np.isfinite(theta5)
        self.a1 = self.has1 & (score >= theta)
        self.a5 = self.has5 & (score >= theta5)
        self.n_no_theta = int((~self.has1).sum())

        # ---- sổ sự kiện chấm được: (coin, onset) có ≥ 1 hàng dương
        evl = []
        by_coin = {}
        for c in np.unique(coin):
            k = np.flatnonzero(coin == c)
            by_coin[c] = k[np.argsort(t[k], kind="stable")]
        P = pd.DataFrame({"coin": coin[y == 1], "on": on_row[y == 1], "row": np.flatnonzero(y == 1)})
        for (c, on), gg in P.groupby(["coin", "on"]):
            rows = gg["row"].to_numpy()
            k = by_coin[c]; tk = t[k]
            i0, i1 = np.searchsorted(tk, on - self.lookback_h * _NS_H, "left"), np.searchsorted(tk, on, "left")
            win = k[i0:i1]
            ts = pd.DatetimeIndex(pd.to_datetime(t[win], unit="ns", utc=True))
            onset_ts = pd.Timestamp(int(on), unit="ns", tz="UTC")
            if len(win):
                lead1 = self.ES.lead_time_hours(ts, score[win] - theta[win], onset_ts, 0.0, self.lookback_h)
                lead5 = self.ES.lead_time_hours(ts, score[win] - theta5[win], onset_ts, 0.0, self.lookback_h)
            else:
                lead1 = lead5 = np.nan
            wk = k[np.searchsorted(tk, on - event_region_days * _NS_D, "left"):i1]
            negk = y[wk] == 0
            evl.append(dict(
                coin=c, on=int(on), cluster=int(cid[rows[0]]), unit=int(unit[rows[0]]), n_pos_rows=len(rows),
                ok1=bool(self.has1[rows].any()), ok5=bool(self.has5[rows].any()),
                det1=bool(self.a1[rows].any()), det5=bool(self.a5[rows].any()), lead1=lead1, lead5=lead5,
                fp1=int((self.a1[wk] & negk).sum()), fp5=int((self.a5[wk] & negk).sum()),
            ))
        self.ev = pd.DataFrame(evl, columns=["coin", "on", "cluster", "unit", "n_pos_rows", "ok1", "ok5", "det1", "det5",
                                             "lead1", "lead5", "fp1", "fp5"])
        self.ev["onset_ts"] = pd.to_datetime(self.ev["on"], unit="ns", utc=True)

        # ---- tổng theo đơn vị
        U = self.U
        bc = lambda w: np.bincount(unit, weights=w.astype(float), minlength=U)
        p, q = (y == 1), (y == 0)
        self.u_pos_t, self.u_tp1 = bc(p & self.has1), bc(p & self.a1)
        self.u_pos_t5, self.u_tp5 = bc(p & self.has5), bc(p & self.a5)
        self.u_neg_t, self.u_fp1 = bc(q & self.has1), bc(q & self.a1)
        self.u_neg_t5, self.u_fp5 = bc(q & self.has5), bc(q & self.a5)
        isbg = unit_raw >= _BG
        self.u_fa_h, self.u_fa1 = bc(isbg & q & self.has1), bc(isbg & q & self.a1)
        self.u_fa_h5, self.u_fa5 = bc(isbg & q & self.has5), bc(isbg & q & self.a5)
        self.u_ep1 = self._episodes(isbg & q, self.a1)
        self.u_ep5 = self._episodes(isbg & q, self.a5)

    def _episodes(self, mask, alert):
        """Số đợt cảnh báo giả mỗi đơn vị: chuỗi giờ liên tiếp (cách đúng 1h) của một coin tính là MỘT đợt."""
        idx = np.flatnonzero(mask & alert)
        out = np.zeros(self.U)
        if len(idx) == 0:
            return out
        code = pd.factorize(self.coin[idx])[0]
        o = np.lexsort((self.t[idx], code))
        i = idx[o]; c = code[o]; tt = self.t[i]
        start = np.ones(len(i), bool)
        start[1:] = ~((c[1:] == c[:-1]) & (tt[1:] - tt[:-1] == _NS_H))
        np.add.at(out, self.unit[i[start]], 1.0)
        return out

    # ------------------------------------------------------------ chỉ số trên một mẫu đơn vị (có lặp)
    def stats(self, samp: np.ndarray) -> dict[str, float]:
        cnt = np.bincount(samp, minlength=self.U).astype(float)
        rows = np.concatenate([self.unit_rows[u] for u in samp]) if len(samp) else np.array([], dtype=int)
        y, s = self.y[rows], self.score[rows]
        sm = lambda a: float((cnt * a).sum())
        d: dict[str, float] = {
            "prevalence": float(y.mean()) if len(y) else float("nan"),
            "pr_auc": float(self.ES.pr_auc(y, s)) if len(y) else float("nan"),
            "roc_auc": _roc_auc(y, s),
        }
        for k, (tp, fp, pt, nt) in {"1": (self.u_tp1, self.u_fp1, self.u_pos_t, self.u_neg_t),
                                    "5": (self.u_tp5, self.u_fp5, self.u_pos_t5, self.u_neg_t5)}.items():
            d[f"recall_rows_fpr{k}"] = _div(sm(tp), sm(pt))
            d[f"precision_fpr{k}"] = _div(sm(tp), sm(tp) + sm(fp))
            d[f"fpr_realized_fpr{k}"] = _div(sm(fp), sm(nt))
        for k, (hrs, fa, ep) in {"1": (self.u_fa_h, self.u_fa1, self.u_ep1), "5": (self.u_fa_h5, self.u_fa5, self.u_ep5)}.items():
            months = sm(hrs) / HOURS_PER_MONTH
            d[f"fa_rows_per_month_coin_fpr{k}"] = _div(sm(fa), months)
            d[f"fa_episodes_per_month_coin_fpr{k}"] = _div(sm(ep), months)
        e = self.ev
        if len(e):
            w = cnt[e["unit"].to_numpy()]
            for k in ("1", "5"):
                ok = e[f"ok{k}"].to_numpy(bool)
                den = float((w * ok).sum())
                d[f"event_recall_fpr{k}"] = _div(float((w * ok * e[f"det{k}"].to_numpy(bool)).sum()), den)
                d[f"fa_per_event_fpr{k}"] = _div(float((w * ok * e[f"fp{k}"].to_numpy(float)).sum()), den)
                lv = np.repeat(e[f"lead{k}"].to_numpy(float), w.astype(int))
                d[f"lead_time_median_fpr{k}"] = _pct(lv, 50)
                d[f"lead_time_p25_fpr{k}"] = _pct(lv, 25)
                d[f"lead_time_p75_fpr{k}"] = _pct(lv, 75)
        if self.probabilistic and len(y):
            d["brier"], d["ece"], _ = _ece_brier(y, s)
        return d

    def reliability(self) -> pd.DataFrame:
        return _ece_brier(self.y, self.score)[2]


def _bootstrap(preps: list, n_boot: int, seed: int) -> list[list[dict]]:
    """Cùng một dãy mẫu đơn vị cho mọi prep (ghép cặp khi so sánh). Trả về [boot][prep] -> dict."""
    rng = np.random.default_rng(seed)
    U = preps[0].U
    out = []
    for _ in range(n_boot):
        samp = rng.integers(0, U, size=U)
        out.append([p.stats(samp) for p in preps])
    return out


def _ci(point: dict, boots: list[dict]) -> dict[str, dict[str, float]]:
    res = {}
    for k, v in point.items():
        arr = np.array([b.get(k, np.nan) for b in boots], float)
        res[k] = dict(point=float(v), lo=_pct(arr, 2.5), hi=_pct(arr, 97.5), n_valid_boot=int(np.isfinite(arr).sum()))
    return res


def _per_fold(P: _Prep) -> pd.DataFrame:
    rows = []
    fid = P.o["fold_id"].to_numpy()
    for f in pd.unique(fid):
        m = np.flatnonzero(fid == f)
        y, s = P.y[m], P.score[m]
        npos = int((y == 1).sum())
        okp = P.has1[m][y == 1]
        rows.append(dict(
            fold_id=f, n_rows=len(m), n_pos_rows=npos,
            n_events=len({(c, o_) for c, o_ in zip(P.coin[m][y == 1], P.on_row[m][y == 1])}),
            pr_auc=float(P.ES.pr_auc(y, s)) if npos else float("nan"),
            recall_rows_fpr1=float((P.a1[m] & (y == 1)).sum() / npos) if npos and okp.any() else float("nan"),
            theta=float(P.theta[m][0]),
            calibrated=bool(P.o["calibrated"].iloc[m[0]]) if "calibrated" in P.o.columns else None,
            val_has_pos=bool(P.o["val_has_pos"].iloc[m[0]]) if "val_has_pos" in P.o.columns else None,
            INSUFFICIENT_POS=npos < MIN_POS_ROWS_PER_FOLD,
        ))
    return pd.DataFrame(rows)


def aggregate_oof(
    oof: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizon_h: int,
    n_boot: int = N_BOOT,
    seed: Optional[int] = None,
    probabilistic: bool = True,
    exclude_lusd_only_clusters: bool = False,
    lookback_h: int = LOOKBACK_H,
    event_region_days: int = EVENT_REGION_DAYS,
) -> dict[str, Any]:
    """Gộp OOF và chấm điểm. Trả về dict: meta, metrics{tên: {point, lo, hi, n_valid_boot}}, reliability, per_fold,
    clusters, events, flags."""
    seed = paths.SEED if seed is None else int(seed)
    P = _Prep(oof, events, horizon_h=horizon_h, probabilistic=probabilistic,
              exclude_lusd_only_clusters=exclude_lusd_only_clusters, lookback_h=lookback_h, event_region_days=event_region_days)
    point = P.stats(np.arange(P.U))
    boots = [b[0] for b in _bootstrap([P], n_boot, seed)]
    metrics = _ci(point, boots)

    pos_clusters = sorted({int(c) for c in P.ev["cluster"]})
    n_pos_rows = int((P.y == 1).sum())
    pf = _per_fold(P)
    reasons = []
    if n_pos_rows < MIN_POS_ROWS:
        reasons.append(f"{n_pos_rows} hàng dương < {MIN_POS_ROWS}")
    if len(pos_clusters) < MIN_POS_CLUSTERS:
        reasons.append(f"{len(pos_clusters)} cụm dương < {MIN_POS_CLUSTERS}")
    cl = P.clusters_all.copy()
    cl["has_eval_events"] = cl.index.isin(pos_clusters)
    cl["first"] = pd.to_datetime(cl["first"], unit="ns", utc=True)
    cl["last"] = pd.to_datetime(cl["last"], unit="ns", utc=True)
    flags = dict(
        INSUFFICIENT_POS_FOLDS=[f for f, b in zip(pf["fold_id"], pf["INSUFFICIENT_POS"]) if b],
        power_status="INSUFFICIENT_POWER" if reasons else "OK",
        power_reasons=reasons,
        mde_at_n_clusters_pos=mde(len(pos_clusters)),
        scale_note=SCALE_NOTE,
        n_rows_without_theta=P.n_no_theta,
        frac_rows_calibrated=float(np.mean(oof["calibrated"])) if "calibrated" in oof.columns else None,
        lusd_only_clusters=P.lusd_only_ids,
        excluded_lusd_only=bool(exclude_lusd_only_clusters),
        n_rows_dropped_lusd=P.n_rows_dropped_lusd,
        fa_outside_event_region_note=("rỗng: test chỉ gồm vùng sự kiện (LOEO); dùng walk-forward cho gánh nặng cảnh báo"
                                      if P.u_fa_h.sum() == 0 else None),
    )
    return dict(
        meta=dict(horizon_h=int(horizon_h), n_rows=int(len(P.y)), n_pos_rows=n_pos_rows, n_events_evaluable=int(len(P.ev)),
                  n_events_total=int(len(events[["coin", "onset_ts"]].drop_duplicates())),
                  n_clusters_total=int(len(P.clusters_all)), n_clusters_pos=len(pos_clusters), n_units=P.U,
                  n_boot=int(n_boot), seed=seed, lookback_h=int(lookback_h), probabilistic=probabilistic),
        metrics=metrics,
        reliability=P.reliability() if probabilistic else None,
        per_fold=pf, clusters=cl, events=P.ev.drop(columns=["on"]), flags=flags,
    )


def _per_cluster_delta(A: _Prep, B: _Prep) -> list[float]:
    out = []
    for u in range(A.U):
        r = A.unit_rows[u]
        if len(r) == 0 or A.unit_id[u] >= _BG or (A.y[r] == 1).sum() == 0:
            continue
        a, b = A.ES.pr_auc(A.y[r], A.score[r]), B.ES.pr_auc(B.y[r], B.score[r])
        if np.isfinite(a) and np.isfinite(b):
            out.append(float(a - b))
    return out


def compare_oof(
    oof_a: pd.DataFrame,
    oof_b: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizon_h: int,
    n_boot: int = N_BOOT,
    seed: Optional[int] = None,
    probabilistic_a: bool = True,
    probabilistic_b: bool = True,
    reference_is_rule: bool = False,
    exclude_lusd_only_clusters: bool = False,
    lookback_h: int = LOOKBACK_H,
) -> dict[str, Any]:
    """So A (ứng viên) với B (tham chiếu) trên CÙNG hàng OOF, bootstrap ghép cặp theo cụm; tam giác bằng chứng SPEC §9.

    (a) ΔPR-AUC trung vị theo cụm > 0;  (b) CI 95% của ΔPR-AUC gộp không chứa 0;
    (c) lead time tăng ≥ 1h HOẶC ΔPR-AUC ≥ 0.02 HOẶC ECE giảm ≥ 0.02.
    ≥ 2 điều kiện: CONTRIBUTES; 1: WEAK_EVIDENCE; 0: NO_EVIDENCE; ngược hướng có ý nghĩa: NEGATIVE.
    SPEC §8: nếu |ΔPR-AUC| < MDE(số cụm dương) thì kết luận là INSUFFICIENT_POWER (không được nói "A tốt hơn B").
    `reference_is_rule=True`: cờ NO_LIFT_OVER_RULE khi A không hơn M0 ở PR-AUC VÀ không hơn ở lead time (SPEC §4).
    """
    seed = paths.SEED if seed is None else int(seed)
    key = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)
    ka, kb = key(oof_a), key(oof_b)
    if len(ka) != len(kb) or set(ka) != set(kb):
        raise ValueError("Hai OOF không cùng tập hàng (fold_id,row): chỉ so sánh trên cùng hàng/cùng fold")
    ja = oof_a.assign(_k=ka.to_numpy()).set_index("_k")
    jb = oof_b.assign(_k=kb.to_numpy()).set_index("_k").loc[ja.index]
    if not (ja["y"].to_numpy() == jb["y"].to_numpy()).all() or not (ja["coin"].to_numpy() == jb["coin"].to_numpy()).all():
        raise ValueError("Hai OOF khác nhau ở y/coin trên cùng (fold_id,row)")
    kw = dict(horizon_h=horizon_h, exclude_lusd_only_clusters=exclude_lusd_only_clusters, lookback_h=lookback_h,
              event_region_days=EVENT_REGION_DAYS)
    A = _Prep(ja.reset_index(drop=True), events, probabilistic=probabilistic_a, **kw)
    B = _Prep(jb.reset_index(drop=True), events, probabilistic=probabilistic_b, **kw)
    if A.U != B.U or not (A.unit == B.unit).all():
        raise RuntimeError("Hai bản chuẩn bị không cùng cấu trúc đơn vị")
    pa_, pb_ = A.stats(np.arange(A.U)), B.stats(np.arange(B.U))
    boots = _bootstrap([A, B], n_boot, seed)

    keys = ["pr_auc", "roc_auc", "event_recall_fpr1", "lead_time_median_fpr1", "recall_rows_fpr1", "brier", "ece"]
    dif = lambda a, b, k: a.get(k, np.nan) - b.get(k, np.nan)
    point = {f"d_{k}": dif(pa_, pb_, k) for k in keys}
    deltas = _ci(point, [{f"d_{k}": dif(a, b, k) for k in keys} for a, b in boots])
    pcd = _per_cluster_delta(A, B)
    med = float(np.median(pcd)) if pcd else float("nan")
    d_pr, ci_pr = point["d_pr_auc"], deltas["d_pr_auc"]
    d_lead, d_ece = point["d_lead_time_median_fpr1"], point["d_ece"]
    cond_a = bool(np.isfinite(med) and med > 0)
    cond_b = bool(np.isfinite(ci_pr["lo"]) and (ci_pr["lo"] > 0 or ci_pr["hi"] < 0))
    cond_c = bool((np.isfinite(d_lead) and d_lead >= 1.0) or (np.isfinite(d_pr) and d_pr >= 0.02)
                  or (np.isfinite(d_ece) and d_ece <= -0.02))
    n_cond = int(cond_a) + int(cond_b) + int(cond_c)
    n_cl = len({int(c) for c in A.ev["cluster"]})
    m = mde(n_cl)
    if np.isfinite(ci_pr["hi"]) and ci_pr["hi"] < 0 and np.isfinite(d_pr) and d_pr < 0:
        verdict = "NEGATIVE"
    elif n_cond >= 2:
        verdict = "CONTRIBUTES"
    elif n_cond == 1:
        verdict = "WEAK_EVIDENCE"
    else:
        verdict = "NO_EVIDENCE"
    underpowered = bool(np.isfinite(m) and np.isfinite(d_pr) and abs(d_pr) < m)
    out = dict(
        deltas=deltas, per_cluster_delta_pr_auc=pcd, median_per_cluster_delta=med,
        triangle=dict(a_effect=cond_a, b_uncertainty=cond_b, c_practical=cond_c, n_conditions=n_cond),
        verdict="INSUFFICIENT_POWER" if underpowered and verdict in ("CONTRIBUTES", "WEAK_EVIDENCE", "NEGATIVE") else verdict,
        verdict_before_power=verdict, mde=m, n_clusters_pos=n_cl, underpowered=underpowered,
        a=dict(point=pa_), b=dict(point=pb_), n_boot=int(n_boot), seed=seed,
    )
    if reference_is_rule:
        no_pr = not (np.isfinite(d_pr) and d_pr > 0)
        no_lead = not (np.isfinite(d_lead) and d_lead > 0)
        out["NO_LIFT_OVER_RULE"] = bool(no_pr and no_lead)
    return out
