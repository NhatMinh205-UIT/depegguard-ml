# -*- coding: utf-8 -*-
"""contagion_secondary.py — PHÂN TÍCH POST-HOC (mô tả): coin thứ cấp trong 2 sự kiện.

  Terra : UST (nút chính) vs USDT (thứ cấp), fold loeo_c24
  SVB   : USDC (nút chính) vs DAI  (thứ cấp), fold loeo_c26

Đọc OOF đã lưu của run1 (S0 M0_dir, S1 M2, S6 M5a), 2 ô down 24h và down 6h (nhãn 1%).
KHÔNG train lại, KHÔNG sửa event_study.py hay train_v2/. Dùng lại hàm _summary của event_study.py.
Onset của từng coin lấy từ chính OOF (hàng y=1), không đặt tay.
Đây là bảng MÔ TẢ: không chứng minh quan hệ nhân quả/lan truyền. M5a: UST bị cô lập trong đồ thị.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import event_study as ES  # noqa: E402

PAIRS = [  # (sự kiện, fold, coin chính, coin thứ cấp)
    ("Terra", "loeo_c24", "UST", "USDT"),
    ("SVB", "loeo_c26", "USDC", "DAI"),
]
CELL = "R_n1_1pct_down"
HORIZONS = (24, 6)
SRC = {"M0_dir": ("S0_rule", "M0_dir_down"), "M2": ("S1_baselines", "M2"), "M5a": ("S6_graph", "M5a")}


def read(stage, fname, cell):
    o = pd.read_parquet(ES.RUN1 / stage / cell / "oof" / f"{fname}.parquet")
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True)
    o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    return o


def main():
    rows = []
    for ev, fold, primary, secondary in PAIRS:
        for h in HORIZONS:
            cell = f"{CELL}_{h}h"
            for model, (stage, fname) in SRC.items():
                o = read(stage, fname, cell)
                of = o[o["fold_id"] == fold].reset_index(drop=True)
                for role, coin in (("chinh", primary), ("thu_cap", secondary)):
                    pos = of[(of["coin"] == coin) & (of["y"] == 1)]
                    onsets = sorted(pos["onset_ts"].unique())
                    if not onsets:
                        rows.append(dict(event=ev, role=role, coin=coin, horizon_h=h, model=model, fold_id=fold,
                                         note="khong co hang duong"))
                        continue
                    for onset in onsets:
                        for tag, col in (("fpr1", "theta"), ("fpr5", "theta5")):
                            s = ES._summary(of, coin, pd.Timestamp(onset), col)
                            rows.append(dict(event=ev, role=role, coin=coin, onset=str(onset), horizon_h=h,
                                             model=model, fold_id=fold, fpr_level=tag, **s))
    df = pd.DataFrame(rows)
    # độ trễ onset giữa coin thứ cấp và coin chính (giờ), mô tả thuần
    ons = df.dropna(subset=["onset"]).drop_duplicates(["event", "coin"])[["event", "role", "coin", "onset"]]
    lag = []
    for ev, _, p, s in PAIRS:
        a = ons[(ons.event == ev) & (ons.coin == p)]["onset"]
        b = ons[(ons.event == ev) & (ons.coin == s)]["onset"]
        if len(a) and len(b):
            lag.append(dict(event=ev, primary=p, secondary=s,
                            onset_primary=a.iloc[0], onset_secondary=b.iloc[0],
                            lag_h=(pd.Timestamp(b.iloc[0]) - pd.Timestamp(a.iloc[0])) / pd.Timedelta(hours=1)))
    out = HERE / "out"; out.mkdir(exist_ok=True)
    df.to_csv(out / "contagion_secondary.csv", index=False)
    pd.DataFrame(lag).to_csv(out / "contagion_onset_lag.csv", index=False)
    return df, pd.DataFrame(lag)


if __name__ == "__main__":
    df, lag = main()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(lag.to_string(index=False)); print()
    cols = ["event", "coin", "role", "horizon_h", "model", "fpr_level", "lead_time_first_h", "n_pos_detected",
            "n_pos_total", "n_fa_7d_coin", "n_neg_7d_coin", "fa_rate_7d_coin", "n_fa_7d_other_coins", "n_neg_7d_other"]
    print(df[[c for c in cols if c in df.columns]].round(3).to_string(index=False))
