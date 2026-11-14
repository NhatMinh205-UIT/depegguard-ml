import json, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
REPO = sys.argv[1]; sys.path.insert(0, REPO)
from train_v2.common import paths
f = paths.xy_path()
print("== 1. B_curve_imbal_3pool_missing vs NaN của cột gốc")
x = pd.read_parquet(f, columns=["coin", "event_ts", "B_curve_imbal_3pool", "B_curve_imbal_3pool_missing"])
nan = x["B_curve_imbal_3pool"].isna(); fl = x["B_curve_imbal_3pool_missing"]
print("kiểu cờ:", fl.dtype, "| giá trị:", fl.value_counts(dropna=False).to_dict())
print("bảng chéo (cờ × NaN gốc):"); print(pd.crosstab(fl.fillna(-1), nan))
bad = x[(fl.fillna(0).astype(bool)) != nan]
print("mismatch theo coin:", bad["coin"].value_counts().to_dict())
print("ví dụ cột gốc khi cờ=1 mà gốc không NaN:", bad[bad["B_curve_imbal_3pool"].notna()]["B_curve_imbal_3pool"].describe()[["count","min","max"]].to_dict())
al = json.load(open(f"{REPO}/configs/feature_allowlist.json", encoding="utf-8"))
print("cột gốc nằm trong allowlist features:", "B_curve_imbal_3pool" in al["features"])
print("ghi chú allowlist liên quan:", [r for r in al.get("rules", []) if "curve" in str(r).lower() or "missing" in str(r).lower()][:3])

print("\n== 2. Cặp bị gắn cờ AUC cực đoan (đầy đủ), kèm ngữ cảnh")
cols = ["coin", "event_ts"]
cells = {}
for b in ("R_n1_1pct_down", "R_n1_1pct_up"):
    lab = pd.read_parquet(f, columns=[f"ev_onset_{b}"] + [f"y_onset_{b}_{h}h" for h in (1, 6, 24)] + [f"elig_{b}_{h}h" for h in (1, 6, 24)])
    for h in (1, 6, 24):
        cells[(b, h)] = (lab[f"elig_{b}_{h}h"].fillna(False).astype(bool).to_numpy(), (lab[f"y_onset_{b}_{h}h"] == 1).to_numpy())
base = pd.read_parquet(f, columns=cols); base["event_ts"] = pd.to_datetime(base["event_ts"], utc=True)
feats = al["features"]; out = []
for i in range(0, len(feats), 30):
    c30 = feats[i:i+30]; xx = pd.read_parquet(f, columns=c30).astype("float32")
    for (b, h), (el, yy) in cells.items():
        for c in c30:
            s = xx[c].to_numpy(); ok = el & ~np.isnan(s); p = yy[ok]
            if ok.sum() < 200 or p.sum() < 5 or (~p).sum() < 5: continue
            r = pd.Series(s[ok]).rank().to_numpy(); a = (r[p].sum() - p.sum()*(p.sum()+1)/2)/(p.sum()*(~p).sum())
            if a > .95 or a < .05:
                idx = np.flatnonzero(ok)
                pos_coins = base["coin"].to_numpy()[idx][p]; pos_ts = base["event_ts"].iloc[idx[p]]
                out.append(dict(cell=f"{b}_{h}h", col=c, auc=round(float(a),3), n_valid=int(ok.sum()), n_pos=int(p.sum()),
                                valid_coins=sorted(set(base["coin"].to_numpy()[idx])), pos_coins=sorted(set(pos_coins)),
                                pos_span=f"{pos_ts.min().date()}..{pos_ts.max().date()}", valid_span=f"{base['event_ts'].iloc[idx].min().date()}..{base['event_ts'].iloc[idx].max().date()}"))
df = pd.DataFrame(out)
non_a = df[~df.col.str.startswith("A_dev")]
print("tổng cặp:", len(df), "| trong đó A_dev_*:", int(df.col.str.startswith("A_dev").sum()), "| khác:", len(non_a))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(non_a.to_string(index=False))
