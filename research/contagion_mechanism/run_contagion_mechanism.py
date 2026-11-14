# -*- coding: utf-8 -*-
"""run_contagion_mechanism.py — P4, post-hoc MÔ TẢ, không train. Quy tắc: PLAN_CONTAGION_MECHANISM.md (viết trước khi chạy)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from train_v2.graph import edges as E  # noqa: E402

XY = ROOT / "data" / "xy_1h_candidate_v4_10_news_v1_2.parquet"
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
START = pd.Timestamp("2021-01-01", tz="UTC")
SEED, NSIM, W_H, MIN_SHIFT = 20261111, 2000, 72, 168
LABELS = [f"{t}_{d}" for t in ("1pct", "0.5pct") for d in ("down", "up")]
EVENTS = [("SVB", "USDC", pd.Timestamp("2023-03-11 01:00", tz="UTC")),
          ("Terra", "UST", pd.Timestamp("2022-05-09 14:00", tz="UTC"))]
COLS_C = ["B_curve_imbal_3pool", "B_flow_imb_6h", "B_flow_imb_24h"]
COINS_C = ["DAI", "USDC", "USDT"]

use = (["coin", "event_ts", "C_maker_usdc_share"] + COLS_C + [f"ev_onset_R_n1_{l}" for l in LABELS])
df = pd.read_parquet(XY, columns=use)
df = df[df.event_ts >= START].sort_values(["coin", "event_ts"]).reset_index(drop=True)
edge_pairs = {frozenset((e.src, e.dst)) for e in E.EDGES}
SCOPE = sys.argv[1] if len(sys.argv) > 1 else "all7"   # all7 = PLAN gốc; 5coin = bổ sung sau khi thấy LUSD/FRAX chi phối (ghi rõ trong báo cáo)
coins = sorted(df.coin.unique())
if SCOPE == "5coin": coins = [c for c in coins if c not in ("LUSD", "FRAX")]
SUF = "" if SCOPE == "all7" else "_" + SCOPE
print("coins", coins, "edge pairs", sorted(tuple(sorted(p)) for p in edge_pairs))

# ---------------- (a) co-onset ----------------
rng = np.random.default_rng(SEED)
rows_a, cases = [], []
T = {c: df.loc[df.coin == c, "event_ts"].reset_index(drop=True) for c in coins}
Hr = lambda s: ((s - START) / pd.Timedelta(hours=1)).to_numpy()
for lab in LABELS:
    col = f"ev_onset_R_n1_{lab}"
    idx = {c: np.flatnonzero(df.loc[df.coin == c, col].to_numpy()) for c in coins}
    th = {c: Hr(T[c]) for c in coins}
    on = {c: th[c][idx[c]] for c in coins}
    def pair_count(i, j, onj):
        ti = on[i]
        if len(ti) == 0 or len(onj) == 0: return set(), []
        flags, out = set(), []
        for a in ti:
            m = (onj > a) & (onj <= a + W_H)
            if m.any():
                flags.add((i, j, int(a // 24))); out.append((a, onj[m].min() - a))
        return flags, out
    cls_real = {"cạnh": 0, "không_cạnh": 0}
    cls_null = {"cạnh": np.zeros(NSIM), "không_cạnh": np.zeros(NSIM)}
    n_on = {c: len(on[c]) for c in coins}
    for i in coins:
        for j in coins:
            if i == j or n_on[i] == 0 or n_on[j] == 0: continue
            cl = "cạnh" if frozenset((i, j)) in edge_pairs else "không_cạnh"
            fl, out = pair_count(i, j, on[j])
            cls_real[cl] += len(fl)
            for a, lag in out:
                cases.append(dict(label=lab, src=i, dst=j, cls=cl, onset_i=str(START + pd.Timedelta(hours=float(a))), lag_h=float(lag)))
            nj = len(th[j])
            for s in range(NSIM):
                k = int(rng.integers(MIN_SHIFT, nj - MIN_SHIFT))
                onj = th[j][(idx[j] + k) % nj]
                onj = np.sort(onj)
                cls_null[cl][s] += len(pair_count(i, j, onj)[0])
    for cl in cls_real:
        nul = cls_null[cl]
        rows_a.append(dict(label=lab, cls=cl, real=cls_real[cl], null_mean=nul.mean(), null_p95=np.percentile(nul, 95),
                           frac_null_ge_real=float((nul >= cls_real[cl]).mean()), n_onsets=sum(n_on.values())))
A = pd.DataFrame(rows_a); A.to_csv(OUT / f"a_co_onset{SUF}.csv", index=False)
pd.DataFrame(cases).to_csv(OUT / f"a_co_onset_cases{SUF}.csv", index=False)
print("\n(a)"); print(A.round(3).to_string(index=False))
print(pd.DataFrame(cases).to_string(index=False))

if SCOPE != "all7": sys.exit(0)
# ---------------- (b) C_maker_usdc_share quanh SVB ----------------
dai = df[df.coin == "DAI"].set_index("event_ts")["C_maker_usdc_share"]
t0 = EVENTS[0][2]
win = dai[(dai.index >= t0 - pd.Timedelta(days=14)) & (dai.index <= t0 + pd.Timedelta(days=3))]
chg = win[win.diff().fillna(1) != 0]
chg.to_frame("C_maker_usdc_share").to_csv(OUT / "b_maker_usdc_share_changes.csv")
nn = dai.dropna()
rows_b = []
for h in (-72, -24, -1, 0, 24):
    v = dai.asof(t0 + pd.Timedelta(hours=h))
    rows_b.append(dict(offset_h=h, value=v, pct_rank_all_DAI_hours=float((nn <= v).mean()) if pd.notna(v) else np.nan))
B = pd.DataFrame(rows_b); B.to_csv(OUT / "b_maker_usdc_share_levels.csv", index=False)
print("\n(b) n_nonnull DAI", len(nn), "n_distinct", nn.nunique()); print(B.round(4).to_string(index=False))
print("changes in window:", len(chg)); print(chg.head(25).to_string())

# ---------------- (c) z-score kích hoạt quanh SVB và Terra ----------------
def zscore(s):
    r = s.shift(1).rolling("720h", min_periods=168)
    sd = r.std().replace(0, np.nan)
    return (s - r.mean()) / sd
all_on = sorted(set(df.loc[df[[f"ev_onset_R_n1_{l}" for l in LABELS]].any(axis=1), "event_ts"]))
all_on = pd.DatetimeIndex(all_on)
def trig_series(z):
    a = (z.abs() >= 3)
    return a & a.shift(-1, fill_value=False)   # bắt đầu của một chuỗi >=2 giờ liên tiếp
rows_c, rows_base = [], []
for coin in COINS_C:
    g = df[df.coin == coin].set_index("event_ts")
    for col in COLS_C:
        s = g[col]
        if s.notna().sum() < 1000: continue
        z = zscore(s); trig = trig_series(z)
        # nền: khối không chồng lấp, loại khối có onset (bất kỳ) trong ±7 ngày
        for blk_h, tag in ((144, "full144"), (72, "pre72")):
            idx = s.index
            starts = pd.date_range(idx.min().ceil("h"), idx.max(), freq=f"{blk_h}h")
            hit = tot = 0
            for st in starts:
                en = st + pd.Timedelta(hours=blk_h)
                if en > idx.max(): break
                lo, hi = st - pd.Timedelta(days=7), en + pd.Timedelta(days=7)
                if ((all_on >= lo) & (all_on <= hi)).any(): continue
                zz = z[(z.index >= st) & (z.index < en)]
                if zz.notna().sum() < blk_h * 0.5: continue
                tot += 1; hit += int(trig[(trig.index >= st) & (trig.index < en)].any())
            rows_base.append(dict(coin=coin, col=col, window=tag, n_blocks=tot, n_trig=hit, base_rate=hit / tot if tot else np.nan))
        for ev, prim, t_on in EVENTS:
            w = z[(z.index >= t_on - pd.Timedelta(hours=72)) & (z.index <= t_on + pd.Timedelta(hours=72))]
            tw = trig[w.index]
            first = (tw[tw].index[0] - t_on) / pd.Timedelta(hours=1) if tw.any() else np.nan
            first_pre = first if (pd.notna(first) and first <= 0) else np.nan
            pre = z[(z.index >= t_on - pd.Timedelta(hours=72)) & (z.index <= t_on)]
            rows_c.append(dict(event=ev, coin=coin, col=col, n_z=int(w.notna().sum()), first_trigger_h=first,
                               trigger_before_onset=bool(pd.notna(first_pre)), max_abs_z_pre72=float(pre.abs().max()) if pre.notna().any() else np.nan,
                               **{f"z_{h:+d}h": float(z.asof(t_on + pd.Timedelta(hours=h))) for h in (-72, -48, -24, -12, -6, -1, 0, 6)}))
C = pd.DataFrame(rows_c); Bs = pd.DataFrame(rows_base)
C.to_csv(OUT / "c_zscore_events.csv", index=False); Bs.to_csv(OUT / "c_zscore_baseline.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n(c) events"); print(C.round(2).to_string(index=False))
print("\n(c) baseline"); print(Bs.round(3).to_string(index=False))
