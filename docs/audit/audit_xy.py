# Kiểm tra chất lượng XY v4.10 — CHỈ ĐỌC, không mô hình, không ghi vào repo.
import json, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
REPO = sys.argv[1]
sys.path.insert(0, REPO)
from train_v2.common import paths
f = paths.xy_path()
pf = pq.ParquetFile(f); names = set(pf.schema_arrow.names)
al = json.load(open(f"{REPO}/configs/feature_allowlist.json", encoding="utf-8"))
feats, flags = al["features"], al["missing_flags"]
t0 = time.time()
print("== A. CẤU TRÚC")
d = pd.read_parquet(f, columns=["coin", "event_ts"])
d["event_ts"] = pd.to_datetime(d["event_ts"], utc=True)
print("hàng:", len(d), "| coin:", d["coin"].nunique(), sorted(d["coin"].unique()))
print("trùng (coin,event_ts):", int(d.duplicated(["coin", "event_ts"]).sum()))
print("không đúng đầu giờ:", int((d["event_ts"].dt.minute + d["event_ts"].dt.second != 0).sum()))
print("khoảng thời gian:", d["event_ts"].min(), "->", d["event_ts"].max())
for c, g in d.groupby("coin"):
    ts = g["event_ts"].sort_values()
    gaps = ts.diff().dropna().dt.total_seconds() / 3600
    print(f"  {c:6} n={len(g):6} {ts.iloc[0].date()}..{ts.iloc[-1].date()} khoảng trống>1h: {int((gaps>1).sum())} (lớn nhất {gaps.max() if len(gaps) else 0:.0f}h)")
coin = d["coin"].to_numpy(); ts_ns = d["event_ts"].dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
H = np.timedelta64(1, "h")

print("\n== B. NHÃN (6 ô) — tính lại y từ ev_onset độc lập")
cells = {}
for b in ("R_n1_1pct_down", "R_n1_1pct_up"):
    lab = pd.read_parquet(f, columns=[f"ev_onset_{b}", f"ev_state_{b}"] + [f"y_onset_{b}_{h}h" for h in (1, 6, 24)] + [f"elig_{b}_{h}h" for h in (1, 6, 24)])
    on = lab[f"ev_onset_{b}"].fillna(False).astype(bool).to_numpy()
    ons = {c: np.sort(ts_ns[on & (coin == c)]) for c in np.unique(coin)}
    for h in (1, 6, 24):
        y = lab[f"y_onset_{b}_{h}h"].to_numpy(); el = lab[f"elig_{b}_{h}h"].fillna(False).astype(bool).to_numpy()
        exp = np.zeros(len(d), bool)
        for c, o in ons.items():
            m = coin == c; t = ts_ns[m]
            lo = np.searchsorted(o, t, side="right"); hi = np.searchsorted(o, t + h * H, side="right")
            exp[m] = hi > lo
        ye = pd.Series(y)[el]
        bad = int(((ye.to_numpy() == 1) != exp[el]).sum())
        nbad_vals = int((~ye.isin([0, 1])).sum())
        print(f"  {b}_{h}h: elig={int(el.sum())} ({el.mean():.1%}) dương={int((ye==1).sum())} prev={ (ye==1).mean():.3%} onset={int(on.sum())} | y≠y_tính_lại: {bad} | y ngoài{{0,1}}: {nbad_vals}")
        cells[(b, h)] = (el, (y == 1))

print("\n== C. ĐẶC TRƯNG (164) và CỜ (14)")
rows = []
for i in range(0, len(feats), 30):
    cols = feats[i:i+30]
    x = pd.read_parquet(f, columns=cols)
    for c in cols:
        s = x[c].astype("float64")
        v = s.to_numpy()
        rows.append(dict(col=c, nan=float(np.isnan(v).mean()), inf=int(np.isinf(v).sum()), nun=int(s.nunique()), mx=float(np.nanmax(np.abs(np.where(np.isinf(v), np.nan, v)))) if (~np.isnan(v)).any() else np.nan))
q = pd.DataFrame(rows)
print("NaN tổng thể: trung bình", f"{q.nan.mean():.1%}", "| cột >95% NaN:", int((q.nan > .95).sum()), "| cột 100% NaN:", int((q.nan >= 1).sum()))
print("cột hằng (<=1 giá trị):", q[q.nun <= 1].col.tolist())
print("cột có inf:", q[q.inf > 0][["col", "inf"]].values.tolist())
print("cột |max|>1e12:", q[q.mx > 1e12].col.tolist())
fl = pd.read_parquet(f, columns=flags)
badf = [c for c in flags if not set(pd.unique(fl[c].dropna())) <= {0, 1, False, True}]
print("cờ có giá trị ngoài {0,1}:", badf)
mism = []
for c in flags:
    base = c[:-len("_missing")]
    if base in names:
        bv = pd.read_parquet(f, columns=[base])[base].isna().to_numpy()
        fv = fl[c].fillna(0).astype(bool).to_numpy()
        n = int((bv != fv).sum())
        if n: mism.append((c, n))
    else:
        mism.append((c, "base không có trong XY"))
print("cờ không khớp NaN của cột gốc:", mism or "không")

print("\n== D. SÀNG LỌC RÒ RỈ (AUC đơn biến cực đoan; chỉ báo cột vượt ngưỡng AUC>0.95 hoặc <0.05)")
maxdev = 0.0; flagged = []
for i in range(0, len(feats), 30):
    cols = feats[i:i+30]
    x = pd.read_parquet(f, columns=cols).astype("float32")
    for (b, h), (el, yy) in cells.items():
        yv = yy[el]; n1 = int(yv.sum()); n0 = len(yv) - n1
        if n1 < 5: continue
        for c in cols:
            s = x[c].to_numpy()[el]; ok = ~np.isnan(s)
            if ok.sum() < 200 or yv[ok].sum() < 5 or (~yv[ok]).sum() < 5: continue
            r = pd.Series(s[ok]).rank(method="average").to_numpy(); p = yv[ok]
            a = (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
            dev = abs(a - .5); maxdev = max(maxdev, dev)
            if a > .95 or a < .05: flagged.append((b, h, c, round(float(a), 3), int(p.sum())))
print("cột bị gắn cờ:", len(flagged)); [print("  ", t) for t in flagged[:20]]
print(f"độ lệch AUC lớn nhất so với 0.5 trên mọi (cột × ô) đủ mẫu: {maxdev:.3f}")

print("\n== E. E_news coverage")
if "E_news_coverage_status" in names:
    print(pd.read_parquet(f, columns=["E_news_coverage_status"])["E_news_coverage_status"].value_counts(dropna=False).to_dict())
print(f"\nxong sau {time.time()-t0:.0f}s")
