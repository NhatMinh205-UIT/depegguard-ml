# -*- coding: utf-8 -*-
r"""
score_s6_multiseed.py — CHẤM ĐIỂM R1 theo PLAN_S6_MULTISEED.md §3–§4. Không train.
Chạy: python research/s6_multiseed/score_s6_multiseed.py [--cells ...] [--n-boot 1000]
Kết quả: research/s6_multiseed/out_score/
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research" / "post_hoc_tables"))
import event_study as ES  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402

RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
NEW = HERE / "out"
OUT = HERE / "out_score"
UST_DIR = REPO / "research" / "s6_ust_edges" / "out"
SCOPES = {"all": (), "5coin": ("LUSD", "FRAX"), "4conn": ("LUSD", "FRAX", "UST")}
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5
KEY = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)  # noqa: E731
GRAPH = ("M5a", "M5b")


def lab(b, h): return f"{b}_{h}h"


def rd(p):
    o = pd.read_parquet(p)
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True)
    o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    return o


def scope_rows(o, scope):
    ex = SCOPES[scope]
    return o if not ex else o[~o["coin"].isin(ex)].reset_index(drop=True)


def align(models):
    ref = set(KEY(models["M5a@0"]))
    for k, o in list(models.items()):
        kk = KEY(o)
        if not ref <= set(kk): raise RuntimeError(f"{k}: thiếu hàng so với M5a run1")
        models[k] = o[kk.isin(ref)].sort_values(["fold_id", "row"]).reset_index(drop=True)


def load(base, h, seeds, model_names):
    c = lab(base, h); d = base.rsplit("_", 1)[1]
    m = {"M2": rd(RUN1 / "S6_graph" / c / "oof" / "M2.parquet"), "M0_dir": rd(RUN1 / "S0_rule" / c / "oof" / f"M0_dir_{d}.parquet")}
    for n in model_names:
        m[f"{n}@run1"] = rd(RUN1 / "S6_graph" / c / "oof" / f"{n}.parquet")
        for k in seeds:
            f = NEW / c / "oof" / f"{n}_seed{k}.parquet"
            if f.is_file(): m[f"{n}@{k}"] = rd(f)
    m["M5a@0"] = m.get("M5a@0", m["M5a@run1"])      # chỉ để căn hàng
    align(m)
    return m


def repro(c, models, seeds, model_names):
    rows = []
    for n in model_names:
        if f"{n}@0" in models:
            d = (models[f"{n}@0"]["score"] - models[f"{n}@run1"]["score"]).abs()
            rows.append(dict(cell=c, check=f"{n} seed+0 vs run1", max_abs_diff=float(d.max()), ok=bool(d.max() == 0)))
    for k in (1, 2):
        f = UST_DIR / c / "oof" / f"M5a_orig_seed{k}.parquet"
        if f.is_file() and f"M5a@{k}" in models:
            o = rd(f); o = o.set_index(KEY(o)); a = models[f"M5a@{k}"]; a = a.set_index(KEY(a))
            ix = a.index.intersection(o.index)
            d = (a.loc[ix, "score"] - o.loc[ix, "score"]).abs()
            rows.append(dict(cell=c, check=f"M5a seed+{k} vs s6_ust_edges M5a_orig_seed{k}", max_abs_diff=float(d.max()), ok=bool(d.max() == 0)))
    return pd.DataFrame(rows)


def pr_auc(o, events, h):
    return float(AG.aggregate_oof(o, events, horizon_h=h, n_boot=2, probabilistic=True)["metrics"]["pr_auc"]["point"])


def classify(g, R):
    """g: các hàng (mỗi seed) của một so sánh trong ô/phạm vi ĐỦ LỰC."""
    n = len(g); nc = int((g["verdict"] == "CONTRIBUTES").sum()); nn = int((g["verdict"] == "NEGATIVE").sum())
    if nc >= 5 and nc >= n - 1: return "ỔN ĐỊNH_CÓ_ÍCH"
    if nn >= 5 and nn >= n - 1: return "ỔN ĐỊNH_CÓ_HẠI"
    if nc == 0 and abs(g["d_pr_auc"].mean()) < R: return "ỔN ĐỊNH_KHÔNG_ÍCH"
    return "NHẠY_SEED"


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", default="R_n1_1pct_down_24h,R_n1_1pct_down_6h"); ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="out_score", help="thư mục kết quả (mặc định out_score; ô up dùng out_score_up để KHÔNG ghi đè kết quả ô down)")
    a = ap.parse_args(argv)
    global OUT; OUT = HERE / a.out_dir
    OUT.mkdir(exist_ok=True)
    meta = json.load(open(NEW / "META.json", encoding="utf-8")) if (NEW / "META.json").is_file() else {}
    loader = D.real_loader()
    want = a.cells.split(",")
    allp, allc, allr, allt = [], [], [], []
    for c in want:
        base, h = c.rsplit("_", 1); h = int(h[:-1])
        seeds = [k for k in range(0, 6) if (NEW / c / "oof" / f"M5a_seed{k}.parquet").is_file()]
        names = ["M5a", "M5b", "M5x"]
        if not seeds: print(f"{c}: chưa có seed nào, bỏ qua"); continue
        models = load(base, h, seeds, names)
        events = loader(base, h)[0].attrs["events"]
        r = repro(c, models, seeds, names); allr.append(r); print(r.to_string(index=False), flush=True)
        if len(r) and not r["ok"].all():
            raise SystemExit("KIỂM TÁI LẬP KHÔNG ĐẠT — dừng, không báo cáo (PLAN §4).")
        for scope in SCOPES:
            sub = {k: scope_rows(o, scope) for k, o in models.items()}
            npos = int(sub["M2"]["y"].sum())
            if npos == 0: continue
            # PR-AUC theo seed (k = 0..5; run1 = k0) cho từng mô hình
            for n in names:
                vals = {}
                for k in seeds:
                    kk = f"{n}@{k}"
                    if kk in sub: vals[k] = pr_auc(sub[kk], events, h)
                if not vals: continue
                v = np.array(list(vals.values()))
                run1 = vals.get(0, np.nan)
                allp.append(dict(cell=c, scope=scope, model=n, n_seeds=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, min=v.min(), max=v.max(),
                                 R=v.max() - v.min(), run1=run1, run1_rank_of_n=int((v > run1).sum() + 1) if np.isfinite(run1) else np.nan, n_pos_rows=npos,
                                 **{f"s{k}": x for k, x in vals.items()}))
            # so sánh ghép đôi cùng seed
            for k in seeds:
                for ca, cb in (("M5a", "M5x"), ("M5b", "M5x"), ("M5a", "M2"), ("M5b", "M2"), ("M5a", "M0_dir"), ("M5b", "M0_dir")):
                    ka = f"{ca}@{k}"; kb = f"{cb}@{k}" if cb.startswith("M5") else cb
                    if ka not in sub or kb not in sub: continue
                    base_row = dict(cell=c, scope=scope, seed_k=k, comparison=f"{ca}_vs_{cb}", n_pos_rows=npos)
                    try:
                        res = AG.compare_oof(sub[ka], sub[kb], events, horizon_h=h, n_boot=a.n_boot, probabilistic_a=True, probabilistic_b=(cb != "M0_dir"),
                                             reference_is_rule=(cb == "M0_dir"))
                    except Exception as e:  # noqa: BLE001
                        allc.append({**base_row, "error": f"{type(e).__name__}: {e}"}); continue
                    d = res["deltas"]["d_pr_auc"]
                    allc.append({**base_row, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": res["mde"], "n_clusters_pos": res["n_clusters_pos"],
                                 "powered": bool(npos >= MIN_POS_ROWS and res["n_clusters_pos"] >= MIN_POS_CLUSTERS), "verdict": res["verdict"]})
            print(f"   {c} / {scope}: xong", flush=True)
        # Terra, ô 24h: số seed mà mô hình bắt ≥1 hàng dương USDT (FPR 1%)
        if h == 24 and base.endswith("down"):
            for n in names + ["M2", "M0_dir"]:
                for k in (seeds if n.startswith("M5") else [None]):
                    o = models[f"{n}@{k}"] if k is not None else models[n]
                    of = o[o["fold_id"] == "loeo_c24"].reset_index(drop=True)
                    pos = of[(of["coin"] == "USDT") & (of["y"] == 1)]
                    for onset in sorted(pos["onset_ts"].unique()):
                        s = ES._summary(of, "USDT", pd.Timestamp(onset), "theta")
                        allt.append(dict(cell=c, model=n, seed_k=k, coin="USDT", n_pos_detected=s.get("n_pos_detected"), n_pos_total=s.get("n_pos_total"),
                                         lead_time_first_h=s.get("lead_time_first_h")))
    P = pd.DataFrame(allp); C = pd.DataFrame(allc); R = pd.concat(allr) if allr else pd.DataFrame(); T = pd.DataFrame(allt)
    P.to_csv(OUT / "prauc_by_seed.csv", index=False); C.to_csv(OUT / "compare_by_seed.csv", index=False)
    R.to_csv(OUT / "repro.csv", index=False); T.to_csv(OUT / "terra_usdt_by_seed.csv", index=False)
    cls = []
    if len(C) and "verdict" in C:
        Cv = C[C["d_pr_auc"].notna()]
        for (c, scope, cmp), g in Cv[Cv["comparison"].isin(["M5a_vs_M5x", "M5b_vs_M5x"])].groupby(["cell", "scope", "comparison"]):
            ca, cb = cmp.split("_vs_")
            Rr = float(max(P[(P.cell == c) & (P.scope == scope) & (P.model == ca)]["R"].max(), P[(P.cell == c) & (P.scope == scope) & (P.model == cb)]["R"].max()))
            powered = bool(g["powered"].all())
            cls.append(dict(cell=c, scope=scope, comparison=cmp, n_seeds=len(g), powered=powered, d_mean=g["d_pr_auc"].mean(), d_min=g["d_pr_auc"].min(), d_max=g["d_pr_auc"].max(),
                            n_contributes=int((g["verdict"] == "CONTRIBUTES").sum()), n_negative=int((g["verdict"] == "NEGATIVE").sum()), R_noise=Rr,
                            classification=(classify(g, Rr) if powered else "KHÔNG_ĐỦ_LỰC")))
    CL = pd.DataFrame(cls); CL.to_csv(OUT / "classification.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\nPR-AUC theo seed"); print(P.round(3).to_string(index=False))
    print("\nPhân loại"); print(CL.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
