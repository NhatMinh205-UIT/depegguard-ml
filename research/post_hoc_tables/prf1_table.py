# -*- coding: utf-8 -*-
"""prf1_table.py — bảng phụ lục P/R/F1 ở FPR 1% và 5% cho 6 ô.

Dùng OOF đã lưu của run1 (S1_baselines cho M0/M1/M2/M2p, S0_rule cho M0_dir). Không train lại. Không chỉnh.
Cột: base, horizon, model, coin_scope, fpr_level, n_rows, n_pos, prevalence, TP, FP, FN, precision, recall, F1, lift.
lift = precision / prevalence (giữ nguyên bản chất là "trên tỷ lệ dương tự nhiên bao nhiêu lần", như ở báo cáo S8).

Phạm vi coin: "all" (7 coin) và "5coin" (bỏ LUSD, FRAX). Lưu ý: scope "all" bị artifact thành phần LUSD/FRAX; nên scope CHÍNH cho so sánh là "5coin".
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
OUT = REPO / "research" / "post_hoc_tables" / "out"

BASES = ["R_n1_1pct_down", "R_n1_1pct_up"]
HORIZONS = [1, 6, 24]
MODELS_S1 = ["M0", "M1", "M2", "M2p"]
EXCL_5COIN = ("LUSD", "FRAX")


def read_oof(stage: str, cell: str, mname: str) -> pd.DataFrame | None:
    if mname == "M0_dir":
        direction = "down" if cell.startswith("R_n1_1pct_down") else "up"
        f = RUN1 / stage / cell / "oof" / f"M0_dir_{direction}.parquet"
    else:
        f = RUN1 / stage / cell / "oof" / f"{mname}.parquet"
    if not f.is_file():
        return None
    return pd.read_parquet(f)


def score(oof: pd.DataFrame, coin_scope: str) -> list[dict]:
    if coin_scope == "5coin":
        oof = oof[~oof["coin"].isin(EXCL_5COIN)]
    out = []
    for tag, col in (("fpr1", "theta"), ("fpr5", "theta5")):
        th = oof[col].to_numpy(float)
        ok = np.isfinite(th)
        y = oof["y"].to_numpy().astype(bool)
        s = oof["score"].to_numpy(float)
        pred = ok & (s >= np.where(ok, th, np.inf))
        n_rows = int(len(oof))
        n_pos = int(y.sum())
        prev = n_pos / n_rows if n_rows else np.nan
        tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
        fn = int((~pred & y & ok).sum())
        P = tp / (tp + fp) if (tp + fp) else np.nan
        R = tp / (tp + fn) if (tp + fn) else np.nan
        F = 2 * P * R / (P + R) if np.isfinite(P) and np.isfinite(R) and (P + R) > 0 else np.nan
        lift = (P / prev) if (np.isfinite(P) and prev) else np.nan
        realized_fpr = fp / int((~y).sum()) if int((~y).sum()) else np.nan
        out.append(dict(coin_scope=coin_scope, fpr_level=tag, n_rows=n_rows, n_pos=n_pos, prevalence=prev,
                        TP=tp, FP=fp, FN=fn, precision=P, recall=R, F1=F, lift=lift,
                        realized_FPR=realized_fpr))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for base in BASES:
        direction = "down" if base.endswith("_down") else "up"
        for h in HORIZONS:
            cell = f"{base}_{h}h"
            # M0_dir (SPEC D7, baseline phụ) — S0_rule
            oo = read_oof("S0_rule", cell, "M0_dir")
            if oo is not None:
                for cs in ("all", "5coin"):
                    for r in score(oo, cs):
                        rows.append(dict(base=base, horizon=h, model=f"M0_dir_{direction}", **r))
            for m in MODELS_S1:
                oo = read_oof("S1_baselines", cell, m)
                if oo is None:
                    continue
                for cs in ("all", "5coin"):
                    for r in score(oo, cs):
                        rows.append(dict(base=base, horizon=h, model=m, **r))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prf1_table.csv", index=False)
    return df


if __name__ == "__main__":
    df = main()
    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
    # In mẫu ô chính down 24h
    d = df[(df.base=="R_n1_1pct_down")&(df.horizon==24)]
    print(d.round(3).to_string(index=False))
    print(); print("số dòng tổng:", len(df))
