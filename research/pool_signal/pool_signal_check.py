# -*- coding: utf-8 -*-
r"""pool_signal_check.py — kiểm tín hiệu pool UST-3CRV (pool B) tại Terra. Quy tắc: PLAN_POOL_SIGNAL.md (viết trước khi chạy).
Chỉ đọc OOF run1 và CSV pool; không huấn luyện; không sửa train_v2/.
Chạy:  python research\pool_signal\pool_signal_check.py --pool-csv "E:\DepegGuard_PC_v1_2\data_v2\data\raw\C_defi_lending\curve_pools_v1\UST_3CRV_B\curve_pool_hourly.csv"
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
ONSET = pd.Timestamp("2022-05-09 14:00:00+00:00")
FOLD, COIN = "loeo_c24", "UST"
HOUR = pd.Timedelta(hours=1)
RULES = {"P995": ("p0_usd_proxy", "<", 0.995), "P990": ("p0_usd_proxy", "<", 0.99), "S60": ("share0", ">", 0.60), "S70": ("share0", ">", 0.70)}


def rule_alert(df: pd.DataFrame, rule: str) -> pd.Series:
    col, op, thr = RULES[rule]
    return (df[col] < thr) if op == "<" else (df[col] > thr)


def episodes(t: pd.Series, a: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Chuỗi giờ cảnh báo liên tục (t tăng đúng 1 giờ). Trả về (bắt đầu, kết thúc) từng đợt."""
    out, start, prev = [], None, None
    for ti, ai in zip(t, a):
        if ai and start is not None and prev is not None and ti - prev == HOUR:
            prev = ti
            continue
        if start is not None:
            out.append((start, prev))
            start = None
        if ai:
            start, prev = ti, ti
        else:
            prev = ti
    if start is not None:
        out.append((start, prev))
    return out


def lead_episode(t: pd.Series, a: pd.Series) -> float:
    """onset trừ giờ bắt đầu chuỗi cảnh báo liên tục chứa giờ onset-1h; nan nếu không có cảnh báo tại onset-1h."""
    for s, e in episodes(t, a):
        if s <= ONSET - HOUR <= e:
            return float((ONSET - s) / HOUR)
    return float("nan")


def metrics(t: pd.Series, a: pd.Series, y: pd.Series) -> dict:
    a = a.astype(bool)
    pos, neg = (y == 1), (y == 0)
    return dict(n_pos_total=int(pos.sum()), n_pos_detected=int((a & pos).sum()), lead_episode_h=lead_episode(t, a),
                fa_hours=int((a & neg).sum()), n_neg=int(neg.sum()))


def read_oof(stage: str, name: str, cell: str) -> pd.DataFrame:
    o = pd.read_parquet(RUN1 / stage / cell / "oof" / f"{name}.parquet")
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True)
    o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    u = o[(o.fold_id == FOLD) & (o.coin == COIN)].sort_values("event_ts").reset_index(drop=True)
    assert len(u) > 0, "không có hàng UST"
    return u


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-csv", required=True)
    ap.add_argument("--out", default=str(REPO / "research" / "pool_signal" / "out"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(a.pool_csv)
    pool["t"] = pd.to_datetime(pool["prediction_time_utc"], utc=True)
    pool = pool.sort_values("t").reset_index(drop=True)
    rows = []
    for h in (24, 6):
        cell = f"R_n1_1pct_down_{h}h"
        ref = read_oof("S1_baselines", "M2", cell)
        base = ref[["event_ts", "y", "onset_ts"]].copy()
        base["y"] = ((ref["y"] == 1) & (ref["onset_ts"] == ONSET)).astype(int)
        m = base.merge(pool[["t", "p0_usd_proxy", "share0"]], left_on="event_ts", right_on="t", how="left")
        assert m["p0_usd_proxy"].notna().all(), "thiếu giờ pool cho hàng OOF"
        # mô hình
        for model, (stage, name) in {"M0_dir": ("S0_rule", "M0_dir_down"), "M2": ("S1_baselines", "M2")}.items():
            u = read_oof(stage, name, cell)
            assert (u["event_ts"].to_numpy() == base["event_ts"].to_numpy()).all()
            for tag, col in (("fpr1", "theta"), ("fpr5", "theta5")):
                th = u[col].to_numpy(float)
                alert = pd.Series(np.isfinite(th) & (u["score"].to_numpy(float) >= np.where(np.isfinite(th), th, np.inf)))
                rows.append(dict(horizon_h=h, source="model", name=f"{model}_{tag}", **metrics(u["event_ts"], alert, base["y"])))
        # luật pool
        for r in RULES:
            al = rule_alert(m, r)
            met = metrics(m["event_ts"], al, m["y"])
            full = pool[pool["t"] < ONSET + 24 * HOUR]
            rows.append(dict(horizon_h=h, source="pool", name=r, **met,
                             lead_episode_full_h=lead_episode(full["t"], rule_alert(full, r))))
    res = pd.DataFrame(rows)
    # bối cảnh giai đoạn yên (chỉ luật pool)
    calm = pool[(pool["t"] >= "2021-12-01") & (pool["t"] < "2022-05-07")]
    ctx = []
    for r in RULES:
        al = rule_alert(calm, r)
        eps = episodes(calm["t"], al)
        ctx.append(dict(rule=r, calm_hours=int(len(calm)), alert_hours=int(al.sum()), n_episodes=len(eps),
                        longest_episode_h=int(max([(e - s) / HOUR + 1 for s, e in eps], default=0)),
                        first_episode=str(eps[0][0]) if eps else "", last_episode_end=str(eps[-1][1]) if eps else ""))
    ctx = pd.DataFrame(ctx)
    res.to_csv(out / "pool_signal_results.csv", index=False)
    ctx.to_csv(out / "pool_signal_calm_context.csv", index=False)

    # quyết định theo PLAN §5 (ô down 24h, FPR 1%)
    r24 = res[res.horizon_h == 24].set_index("name")
    best_model_lead = np.nanmax([r24.loc["M0_dir_fpr1", "lead_episode_h"], r24.loc["M2_fpr1", "lead_episode_h"]]) if not np.isnan(
        [r24.loc["M0_dir_fpr1", "lead_episode_h"], r24.loc["M2_fpr1", "lead_episode_h"]]).all() else np.nan
    fa_ref = r24.loc["M0_dir_fpr1", "fa_hours"]
    dec = []
    for r in RULES:
        L, F = r24.loc[r, "lead_episode_h"], r24.loc[r, "fa_hours"]
        c1 = (not np.isnan(L)) and (np.isnan(best_model_lead) or L >= best_model_lead + 6)
        c2 = F <= fa_ref
        dec.append(dict(rule=r, lead_h=L, lead_ref_best_model_h=best_model_lead, cond_i=bool(c1), fa_hours=int(F), fa_ref_M0_dir_fpr1=int(fa_ref), cond_ii=bool(c2)))
    dec = pd.DataFrame(dec)
    dec.to_csv(out / "pool_signal_decision.csv", index=False)
    both = dec[(dec.cond_i) & (dec.cond_ii)]
    one = dec[(dec.cond_i) ^ (dec.cond_ii)]
    verdict = "GO" if len(both) else ("HỖN HỢP" if len(one) else "KHÔNG_GO")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("== Kết quả (onset", ONSET, ") =="); print(res.round(2).to_string(index=False))
    print("\n== Bối cảnh giai đoạn yên 2021-12-01..2022-05-06 =="); print(ctx.to_string(index=False))
    print("\n== Quyết định theo PLAN §5 (down 24h, FPR1) =="); print(dec.to_string(index=False))
    print("\nVERDICT:", verdict, "| luật thỏa cả hai:", list(both.rule))
    (out / "VERDICT.txt").write_text(f"{verdict}\nluật thỏa cả hai: {list(both.rule)}\nluật thỏa một: {list(one.rule)}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
