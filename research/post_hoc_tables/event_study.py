# -*- coding: utf-8 -*-
"""event_study.py — PHÂN TÍCH POST-HOC: 3 sự kiện Terra (UST), SVB (USDC), USDe-Binance.

Dùng OOF đã lưu của run1 (S1_baselines và S0_rule) cho 2 ô chính: down 24h và down 6h.
Không train lại. Không chỉnh gì. Chỉ đọc OOF, tìm fold chứa onset, báo cáo lead time và cảnh báo giả.

CHỈ SỐ:
- lead_time_first_h: thời gian từ cảnh báo ĐẦU TIÊN (score >= θ) đến onset. Chỉ tính cảnh báo TRƯỚC onset, trong 24h.
- n_warnings_pre: số hàng có cảnh báo trong 24h trước onset.
- n_pos_detected: số hàng dương (trong cửa sổ nhãn) có cảnh báo.
- n_pos_total: số hàng dương của sự kiện.
- fa_7d_pre: số cảnh báo giả (hàng y=0) trong 7 ngày trước onset, chỉ trên coin bị depeg.
- fa_7d_other_coins: số cảnh báo giả trên các coin KHÁC trong cùng cửa sổ 7 ngày (ảo giác hệ thống).

Dùng θ (FPR 1%) và θ5 (FPR 5%). Không điền θ NaN.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
OUT = REPO / "research" / "post_hoc_tables" / "out"

EVENTS = [
    ("Terra_UST",  "UST",  "2022-05-09 14:00:00+00:00"),
    ("SVB_USDC",   "USDC", "2023-03-11 01:00:00+00:00"),
    ("USDe_Binance","USDe","2025-10-10 21:00:00+00:00"),
]
CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6)]
MODELS = {"M2": "S1_baselines", "M0_dir": "S0_rule"}  # giá trị là stage; M0_dir file name tùy
H = np.timedelta64(1, "h")
D = np.timedelta64(1, "D")


def read_oof(stage: str, cell: str, mname: str) -> pd.DataFrame:
    if mname == "M0_dir":
        f = RUN1 / stage / cell / "oof" / "M0_dir_down.parquet"
    else:
        f = RUN1 / stage / cell / "oof" / f"{mname}.parquet"
    o = pd.read_parquet(f)
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True)
    o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    return o


def _summary(o: pd.DataFrame, coin: str, onset: pd.Timestamp, theta_col: str) -> dict:
    """OOF đã lọc về MỘT fold chứa sự kiện. Tính lead/FA cho một mức θ (theta hoặc theta5)."""
    th = o[theta_col].to_numpy(float)
    ok = np.isfinite(th)
    score = o["score"].to_numpy(float)
    alert = ok & (score >= np.where(ok, th, np.inf))
    t = o["event_ts"]
    coinv = o["coin"].to_numpy()
    yv = o["y"].to_numpy()

    one_h = pd.Timedelta(hours=1); one_d = pd.Timedelta(days=1)
    win24_coin = ((coinv == coin) & (t >= onset - 24 * one_h) & (t < onset)).to_numpy()
    w_alert = alert & win24_coin
    lead_first = np.nan
    if w_alert.any():
        first_t = t[w_alert].min()
        lead_first = float((onset - first_t) / one_h)

    pos_rows = (yv == 1) & (coinv == coin) & (o["onset_ts"].to_numpy() == onset.to_datetime64())
    # onset.to_datetime64() không có; thay bằng so sánh Series
    pos_rows = ((o["y"] == 1) & (o["coin"] == coin) & (o["onset_ts"] == onset)).to_numpy()
    n_pos_total = int(pos_rows.sum())
    n_pos_detected = int((pos_rows & alert).sum())

    win7_coin = ((coinv == coin) & (yv == 0) & (t >= onset - 7 * one_d) & (t < onset)).to_numpy()
    fa_7d_coin = int((alert & win7_coin).sum())
    win7_other = ((coinv != coin) & (yv == 0) & (t >= onset - 7 * one_d) & (t < onset)).to_numpy()
    fa_7d_other = int((alert & win7_other).sum())
    n_neg_coin_7d = int(win7_coin.sum())
    n_neg_other_7d = int(win7_other.sum())

    return dict(
        lead_time_first_h=lead_first,
        n_warnings_24h_pre=int(w_alert.sum()),
        n_pos_total=n_pos_total,
        n_pos_detected=n_pos_detected,
        n_fa_7d_coin=fa_7d_coin,
        n_neg_7d_coin=n_neg_coin_7d,
        n_fa_7d_other_coins=fa_7d_other,
        n_neg_7d_other=n_neg_other_7d,
        fa_rate_7d_coin=(fa_7d_coin / n_neg_coin_7d) if n_neg_coin_7d else np.nan,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ev_name, coin, onset_str in EVENTS:
        onset = pd.Timestamp(onset_str)
        for base, h in CELLS:
            cell = f"{base}_{h}h"
            for mname, stage in MODELS.items():
                o = read_oof(stage, cell, mname)
                # fold chứa onset
                # fold chứa sự kiện: fold có hàng dương với (coin, onset_ts == onset)
                in_fold = o[(o["coin"] == coin) & (o["y"] == 1) & (o["onset_ts"] == onset)]
                if in_fold.empty:
                    # sự kiện không nằm trong OOF test của bất kỳ fold nào (trường hợp khó xảy ra)
                    rows.append(dict(event=ev_name, coin=coin, onset=str(onset), horizon_h=h, model=mname,
                                     fold_id=None, note="không có hàng ứng với onset trong OOF"))
                    continue
                fid = in_fold["fold_id"].iloc[0]
                of = o[o["fold_id"] == fid].reset_index(drop=True)
                for tag, col in (("fpr1", "theta"), ("fpr5", "theta5")):
                    s = _summary(of, coin, onset, col)
                    rows.append(dict(event=ev_name, coin=coin, onset=str(onset), horizon_h=h, model=mname,
                                     fold_id=fid, fpr_level=tag, **s))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "event_study.csv", index=False)
    return df


if __name__ == "__main__":
    df = main()
    import pandas as pd; pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(df.to_string(index=False))
