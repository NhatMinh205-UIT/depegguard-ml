# -*- coding: utf-8 -*-
r"""
score_s6_dyn.py — CHẤM ĐIỂM R5 theo PLAN_DYN_GNN_R5.md §5. Không train.
Chạy: python research\s6_dyn\score_s6_dyn.py [--cells R_n1_1pct_down_24h,R_n1_1pct_down_6h] [--out-dir out_score] [--n-boot 1000]
Ô up (giai đoạn 2): --cells R_n1_1pct_up_24h,R_n1_1pct_up_6h --out-dir out_score_up   (KHÔNG ghi đè kết quả ô down)
Đối chứng static M5a/M5b/M5x: research\s6_multiseed\out (R1, cùng seed). M2, M0_dir: run1.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "research" / "post_hoc_tables"))
import event_study as ES  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.common import paths  # noqa: E402

RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
DYN = HERE / "out"
STATIC = REPO / "research" / "s6_multiseed" / "out"
OUT = HERE / "out_score"
SCOPES = {"all": (), "5coin": ("LUSD", "FRAX"), "4conn": ("LUSD", "FRAX", "UST")}
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5
KEY = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)  # noqa: E731
DYNN = ("M5a_dyn", "M5b_dyn"); STAT = {"M5a_dyn": "M5a", "M5b_dyn": "M5b"}
PRIMARY = (("M5a_dyn", "M5a"), ("M5b_dyn", "M5b"))
SECONDARY = (("M5a_dyn", "M5x"), ("M5b_dyn", "M5x"), ("M5a_dyn", "M2"), ("M5b_dyn", "M2"), ("M5a_dyn", "M0_dir"), ("M5b_dyn", "M0_dir"))
LO, HI = 0.25, 4.0
EVENTS = {"Terra": ("loeo_c24", ("USDT",), 24), "SVB": ("loeo_c26", ("USDC", "DAI"), 6)}
ONSET = {"Terra": pd.Timestamp("2022-05-09 14:00", tz="UTC"), "SVB": pd.Timestamp("2023-03-11 01:00", tz="UTC")}


def lab(b, h): return f"{b}_{h}h"


def rd(p):
    o = pd.read_parquet(p)
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True); o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    return o


def scope_rows(o, scope):
    ex = SCOPES[scope]
    return o if not ex else o[~o["coin"].isin(ex)].reset_index(drop=True)


def align(models):
    ref = set(KEY(models["M5a@run1"]))
    for k, o in list(models.items()):
        kk = KEY(o)
        if not ref <= set(kk): raise RuntimeError(f"{k}: thiếu hàng so với M5a run1")
        models[k] = o[kk.isin(ref)].sort_values(["fold_id", "row"]).reset_index(drop=True)


def load(base, h, seeds):
    c = lab(base, h); d = base.rsplit("_", 1)[1]
    m = {"M2": rd(RUN1 / "S6_graph" / c / "oof" / "M2.parquet"), "M0_dir": rd(RUN1 / "S0_rule" / c / "oof" / f"M0_dir_{d}.parquet"),
         "M5a@run1": rd(RUN1 / "S6_graph" / c / "oof" / "M5a.parquet")}
    for k in seeds:
        for n in DYNN:
            m[f"{n}@{k}"] = rd(DYN / c / "oof" / f"{n}_seed{k}.parquet")
        for n in ("M5a", "M5b", "M5x"):
            f = STATIC / c / "oof" / f"{n}_seed{k}.parquet"
            if not f.is_file(): raise RuntimeError(f"thiếu đối chứng R1: {f}")
            m[f"{n}@{k}"] = rd(f)
    align(m)
    return m


def pr_auc(o, events, h):
    return float(AG.aggregate_oof(o, events, horizon_h=h, n_boot=2, probabilistic=True)["metrics"]["pr_auc"]["point"])


def classify(g, R):
    """Quy tắc PLAN R5 §5 (dyn vs bản trọng số cố định cùng seed). g: các hàng (mỗi seed) của ô/phạm vi ĐỦ LỰC."""
    n = len(g); nc = int((g["verdict"] == "CONTRIBUTES").sum()); nn = int((g["verdict"] == "NEGATIVE").sum()); d = g["d_pr_auc"].mean()
    if nc >= 5 and abs(d) > R: return "ỔN ĐỊNH_CÓ_ÍCH"
    if nn >= 5: return "ỔN ĐỊNH_CÓ_HẠI"
    if nc == 0 and abs(d) < R: return "ỔN ĐỊNH_KHÔNG_ÍCH"
    return "NHẠY_SEED"


def describe_weights():
    """MÔ TẢ (không dùng huấn luyện): w_pool, w_col quanh onset Terra/SVB, so với nền yên. Trung vị TOÀN MẪU (khi huấn luyện là trung vị train của từng fold)."""
    d = pd.read_parquet(paths.xy_path(), columns=["coin", "event_ts", "B_curve_imbal_3pool", "C_maker_usdc_share"])
    d["event_ts"] = pd.to_datetime(d["event_ts"], utc=True)
    x = d[d["coin"] == "DAI"].set_index("event_ts").sort_index()
    mp, mc = float(x["B_curve_imbal_3pool"].median()), float(x["C_maker_usdc_share"].median())
    w = pd.DataFrame({"w_pool": (x["B_curve_imbal_3pool"] / mp).clip(LO, HI), "w_col": (x["C_maker_usdc_share"] / mc).clip(LO, HI)})
    rows = []
    quiet = w.copy()
    for t in ONSET.values():
        quiet = quiet[(quiet.index < t - pd.Timedelta(days=7)) | (quiet.index > t + pd.Timedelta(days=7))]
    for col in ("w_pool", "w_col"):
        q = quiet[col].dropna()
        rows.append(dict(event="nền yên", window="mọi giờ ngoài ±7 ngày", wvar=col, n=len(q), p05=q.quantile(.05), p50=q.quantile(.5), p95=q.quantile(.95), min=q.min(), max=q.max(), median_x=mp if col == "w_pool" else mc))
    for ev, t in ONSET.items():
        for name, lo, hi in (("−72h…−1h", -72, -1), ("0h…+72h", 0, 72)):
            s = w[(w.index >= t + pd.Timedelta(hours=lo)) & (w.index <= t + pd.Timedelta(hours=hi))]
            for col in ("w_pool", "w_col"):
                q = s[col].dropna()
                rows.append(dict(event=ev, window=name, wvar=col, n=len(q), p05=q.quantile(.05) if len(q) else np.nan, p50=q.median() if len(q) else np.nan,
                                 p95=q.quantile(.95) if len(q) else np.nan, min=q.min() if len(q) else np.nan, max=q.max() if len(q) else np.nan,
                                 median_x=mp if col == "w_pool" else mc))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--cells", default="R_n1_1pct_down_24h,R_n1_1pct_down_6h"); ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="out_score")
    a = ap.parse_args(argv)
    global OUT; OUT = HERE / a.out_dir; OUT.mkdir(exist_ok=True)
    st = DYN / "gate" / "GATE_STATUS.json"
    if not st.is_file() or not json.load(open(st, encoding="utf-8")).get("all_ok"):
        raise SystemExit("Cổng G1–G4 chưa đạt — không chấm điểm (PLAN R5 §4).")
    loader = D.real_loader()
    allp, allc, allt = [], [], []
    for c in a.cells.split(","):
        base, h = c.rsplit("_", 1); h = int(h[:-1])
        seeds = [k for k in range(6) if all((DYN / c / "oof" / f"{n}_seed{k}.parquet").is_file() for n in DYNN)]
        if not seeds: print(f"{c}: chưa có seed nào đủ cả hai mô hình, bỏ qua"); continue
        models = load(base, h, seeds)
        events = loader(base, h)[0].attrs["events"]
        for scope in SCOPES:
            sub = {k: scope_rows(o, scope) for k, o in models.items()}
            npos = int(sub["M2"]["y"].sum())
            if npos == 0: continue
            for n in (*DYNN, "M5a", "M5b", "M5x"):
                vals = {k: pr_auc(sub[f"{n}@{k}"], events, h) for k in seeds}
                v = np.array(list(vals.values()))
                allp.append(dict(cell=c, scope=scope, model=n, n_seeds=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, min=v.min(), max=v.max(),
                                 R=v.max() - v.min(), n_pos_rows=npos, **{f"s{k}": x for k, x in vals.items()}))
            for k in seeds:
                for ca, cb in (*PRIMARY, *SECONDARY):
                    ka = f"{ca}@{k}"; kb = f"{cb}@{k}" if cb.startswith("M5") else cb
                    row = dict(cell=c, scope=scope, seed_k=k, comparison=f"{ca}_vs_{cb}", primary=(ca, cb) in PRIMARY, n_pos_rows=npos)
                    try:
                        res = AG.compare_oof(sub[ka], sub[kb], events, horizon_h=h, n_boot=a.n_boot, probabilistic_a=True, probabilistic_b=(cb != "M0_dir"),
                                             reference_is_rule=(cb == "M0_dir"))
                    except Exception as e:  # noqa: BLE001
                        allc.append({**row, "error": f"{type(e).__name__}: {e}"}); continue
                    d = res["deltas"]["d_pr_auc"]
                    allc.append({**row, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": res["mde"], "n_clusters_pos": res["n_clusters_pos"],
                                 "powered": bool(npos >= MIN_POS_ROWS and res["n_clusters_pos"] >= MIN_POS_CLUSTERS), "verdict": res["verdict"]})
            print(f"   {c} / {scope}: xong", flush=True)
        if base.endswith("down"):                                    # mô tả lan truyền: Terra→USDT (24h), SVB→USDC,DAI (6h); chỉ ô tương ứng
            for ev, (fold, coins, hh) in EVENTS.items():
                if hh != h: continue
                for n in (*DYNN, "M5a", "M5b", "M5x", "M2", "M0_dir"):
                    ks = seeds if n.startswith("M5") else [None]
                    for k in ks:
                        o = models[f"{n}@{k}"] if k is not None else models[n]
                        of = o[o["fold_id"] == fold].reset_index(drop=True)
                        for coin in coins:
                            pos = of[(of["coin"] == coin) & (of["y"] == 1)]
                            for onset in sorted(pos["onset_ts"].unique()):
                                s = ES._summary(of, coin, pd.Timestamp(onset), "theta")
                                allt.append(dict(cell=c, event=ev, model=n, seed_k=k, coin=coin, n_pos_detected=s.get("n_pos_detected"),
                                                 n_pos_total=s.get("n_pos_total"), lead_time_first_h=s.get("lead_time_first_h")))
    P = pd.DataFrame(allp); C = pd.DataFrame(allc); T = pd.DataFrame(allt)
    P.to_csv(OUT / "prauc_by_seed.csv", index=False); C.to_csv(OUT / "compare_by_seed.csv", index=False); T.to_csv(OUT / "events_by_seed.csv", index=False)
    cls = []
    if len(C) and "verdict" in C:
        Cv = C[C["d_pr_auc"].notna() & C["primary"]]
        for (c, scope, cmp), g in Cv.groupby(["cell", "scope", "comparison"]):
            ca, cb = cmp.split("_vs_")
            Rr = float(max(P[(P.cell == c) & (P.scope == scope) & (P.model == ca)]["R"].max(), P[(P.cell == c) & (P.scope == scope) & (P.model == cb)]["R"].max()))
            powered = bool(g["powered"].all())
            cls.append(dict(cell=c, scope=scope, comparison=cmp, n_seeds=len(g), powered=powered, d_mean=g["d_pr_auc"].mean(), d_min=g["d_pr_auc"].min(), d_max=g["d_pr_auc"].max(),
                            n_contributes=int((g["verdict"] == "CONTRIBUTES").sum()), n_negative=int((g["verdict"] == "NEGATIVE").sum()), R_noise=Rr,
                            classification=(classify(g, Rr) if powered else "KHÔNG_ĐỦ_LỰC")))
    CL = pd.DataFrame(cls); CL.to_csv(OUT / "classification.csv", index=False)
    W = describe_weights(); W.to_csv(OUT / "weights_descriptive.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\nPR-AUC theo seed"); print(P.round(3).to_string(index=False))
    print("\nPhân loại (dyn vs static cùng seed)"); print(CL.round(3).to_string(index=False))
    print("\nTrọng số w (mô tả)"); print(W.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
