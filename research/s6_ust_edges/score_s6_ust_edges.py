# -*- coding: utf-8 -*-
r"""
score_s6_ust_edges.py — CHẤM ĐIỂM run S6 có cạnh UST theo PLAN_S6_UST_EDGES.md §4 (+ ADDENDUM). Không train.
  C1  Terra/SVB: lead time & cảnh báo cho UST/USDT/USDC/DAI (mô tả, 1 sự kiện)
  C2  compare_oof ở 3 phạm vi (all / 5coin / 4conn), 6 ô; mô hình mới VÀ mô hình cũ (S6 run1) trên cùng phạm vi
  C3  ồn huấn luyện theo seed (down 24h/6h), trôi dạt score, kiểm tái lập đối chứng
Chạy: python research/s6_ust_edges/score_s6_ust_edges.py [--cells ...] [--n-boot 1000]   (resumable theo từng ô)
Kết quả: research/s6_ust_edges/out_score/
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
import event_study as ES  # noqa: E402  (dùng lại _summary, không sửa)
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402

RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
NEW = HERE / "out"
OUT = HERE / "out_score"
CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_down", 1),
         ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6), ("R_n1_1pct_up", 1)]
SCOPES = {"all": (), "5coin": ("LUSD", "FRAX"), "4conn": ("LUSD", "FRAX", "UST")}
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5
KEY = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)  # noqa: E731
# (a, b): a là ứng viên, b là tham chiếu
PAIRS_NEW = [("M5a_ust", "M5x"), ("M5b_ust", "M5x"), ("M5a_ust", "M5a"), ("M5b_ust", "M5b"),
             ("M5a_ust", "M2"), ("M5b_ust", "M2"), ("M5a_ust", "M0_dir"), ("M5b_ust", "M0_dir")]
PAIRS_OLD = [("M5a", "M5x"), ("M5b", "M5x"), ("M5a", "M2"), ("M5b", "M2"), ("M5a", "M0_dir"), ("M5b", "M0_dir")]
TERRA = dict(event="Terra", fold="loeo_c24", primary="UST", secondary=["USDT", "USDC", "DAI"])
SVB = dict(event="SVB", fold="loeo_c26", primary="USDC", secondary=["DAI", "USDT"])


def lab(b, h): return f"{b}_{h}h"


def rd(p):
    o = pd.read_parquet(p)
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True)
    o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    return o


def load_models(base, h):
    c = lab(base, h); d = base.rsplit("_", 1)[1]
    m = {k: rd(RUN1 / "S6_graph" / c / "oof" / f"{k}.parquet") for k in ("M2", "M5x", "M5a", "M5b", "M5a_direct", "M5b_direct")}
    m["M0_dir"] = rd(RUN1 / "S0_rule" / c / "oof" / f"M0_dir_{d}.parquet")
    for f in sorted((NEW / c / "oof").glob("*.parquet")):
        m[f.stem] = rd(f)
    ref = set(KEY(m["M5a"]))
    for k, o in list(m.items()):
        kk = KEY(o)
        if not set(kk) >= ref:
            raise RuntimeError(f"{c}/{k}: thiếu hàng so với M5a run1")
        m[k] = o[kk.isin(ref)].sort_values(["fold_id", "row"]).reset_index(drop=True)
    return m


def scope_rows(o, scope):
    ex = SCOPES[scope]
    return o if not ex else o[~o["coin"].isin(ex)].reset_index(drop=True)


def classify(g):
    p = g[g["powered"] == True]  # noqa: E712
    if p.empty: return "KHÔNG_ĐỦ_LỰC"
    if (p["verdict"] == "NEGATIVE").any(): return "CÓ_HẠI"
    n = int((p["verdict"] == "CONTRIBUTES").sum())
    if n and n >= 0.5 * len(p): return "ỦNG_HỘ_NHẤT_QUÁN"
    if n: return "DẤU_HIỆU_LẺ"
    return "KHÔNG_CÓ_BẰNG_CHỨNG"


def c2_cell(base, h, models, events, n_boot):
    c = lab(base, h); rows = []
    saved = pd.read_csv(RUN1 / "S6_graph" / c / "comparisons.csv")
    for scope in SCOPES:
        sub = {k: scope_rows(o, scope) for k, o in models.items()}
        npos = int(sub["M5a"]["y"].sum())
        for a, b in PAIRS_OLD + PAIRS_NEW:
            if a not in sub or b not in sub: continue
            base_row = dict(cell=c, scope=scope, comparison=f"{a}_vs_{b}", run=("moi" if a.endswith("_ust") else "cu"), n_pos_rows=npos)
            if npos == 0:
                rows.append({**base_row, "error": "không có hàng dương"}); continue
            try:
                r = AG.compare_oof(sub[a], sub[b], events, horizon_h=h, n_boot=n_boot, probabilistic_a=True, probabilistic_b=(b != "M0_dir"),
                                   reference_is_rule=(b == "M0_dir"))
            except Exception as e:  # noqa: BLE001
                rows.append({**base_row, "error": f"{type(e).__name__}: {e}"}); continue
            d = r["deltas"]["d_pr_auc"]
            rows.append({**base_row, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": r["mde"], "n_clusters_pos": r["n_clusters_pos"],
                         "powered": bool(npos >= MIN_POS_ROWS and r["n_clusters_pos"] >= MIN_POS_CLUSTERS), "verdict": r["verdict"],
                         "median_per_cluster_delta": r.get("median_per_cluster_delta", np.nan)})
    df = pd.DataFrame(rows)
    rep = []
    if n_boot == 1000:
        for _, r in df[(df.scope == "all") & (df.run == "cu") & df["d_pr_auc"].notna()].iterrows():
            s = saved[saved["comparison"] == r["comparison"]]
            if s.empty: continue
            s = s.iloc[0]
            rep.append(dict(cell=c, comparison=r["comparison"], saved_d=float(s["d_pr_auc"]), new_d=r["d_pr_auc"], saved_verdict=s["verdict"],
                            new_verdict=r["verdict"], match=bool(abs(float(s["d_pr_auc"]) - r["d_pr_auc"]) < 1e-9 and str(s["verdict"]) == str(r["verdict"]))))
    return df, pd.DataFrame(rep)


def c1_cell(base, h, models):
    rows = []
    for ev in (TERRA, SVB):
        for mname in ["M0_dir", "M2", "M5x", "M5a", "M5a_ust", "M5b", "M5b_ust", "M5a_orig_seed1", "M5a_orig_seed2", "M5a_ust_seed1", "M5a_ust_seed2",
                      "M5a_control_origedges"]:
            if mname not in models: continue
            o = models[mname]
            of = o[o["fold_id"] == ev["fold"]].reset_index(drop=True)
            for role, coins in (("chinh", [ev["primary"]]), ("thu_cap", ev["secondary"])):
                for coin in coins:
                    pos = of[(of["coin"] == coin) & (of["y"] == 1)]
                    for onset in sorted(pos["onset_ts"].unique()):
                        for tag, col in (("fpr1", "theta"), ("fpr5", "theta5")):
                            s = ES._summary(of, coin, pd.Timestamp(onset), col)
                            rows.append(dict(cell=lab(base, h), event=ev["event"], role=role, coin=coin, onset=str(onset), model=mname, fpr_level=tag, **s))
    return pd.DataFrame(rows)


def c3_cell(base, h, models, events):
    """Ồn theo seed: PR-AUC (điểm) theo phạm vi cho các cấu hình M5a; trôi dạt score."""
    out_p, out_d = [], []
    cfgs = {"cu": ["M5a", "M5a_orig_seed1", "M5a_orig_seed2"], "moi": ["M5a_ust", "M5a_ust_seed1", "M5a_ust_seed2"]}
    have = {k: [m for m in v if m in models] for k, v in cfgs.items()}
    for cfg, names in have.items():
        for nm in names:
            for scope in SCOPES:
                o = scope_rows(models[nm], scope)
                if int(o["y"].sum()) == 0: continue
                a = AG.aggregate_oof(o, events, horizon_h=h, n_boot=2, probabilistic=True)
                out_p.append(dict(cell=lab(base, h), config=cfg, model=nm, scope=scope, pr_auc=a["metrics"]["pr_auc"]["point"],
                                  n_pos_rows=int(o["y"].sum())))
    ref = models["M5a"]; terra = TERRA["fold"]
    pairs = [("M5a_ust", "M5a"), ("M5a_orig_seed1", "M5a"), ("M5a_ust_seed1", "M5a_ust"), ("M5b_ust", "M5b")]
    for a, b in pairs:
        if a not in models or b not in models: continue
        d = (models[a]["score"] - models[b]["score"]).abs()
        f = models[a]["fold_id"].astype(str) == terra
        out_d.append(dict(cell=lab(base, h), a=a, b=b, mean_abs_diff_nonTerra=float(d[~f].mean()), max_abs_diff_nonTerra=float(d[~f].max()),
                          mean_abs_diff_Terra=float(d[f].mean()) if f.any() else np.nan,
                          mean_abs_diff_UST_rows=float(d[models[a]["coin"] == "UST"].mean())))
    if "M5a_control_origedges" in models:
        out_d.append(dict(cell=lab(base, h), a="M5a_control_origedges", b="M5a", max_abs_diff_all=float((models["M5a_control_origedges"]["score"] - models["M5a"]["score"]).abs().max())))
    return pd.DataFrame(out_p), pd.DataFrame(out_d)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--cells"); ap.add_argument("--n-boot", type=int, default=1000); a = ap.parse_args(argv)
    cells = CELLS if not a.cells else [c for c in CELLS if lab(*c) in a.cells.split(",")]
    OUT.mkdir(exist_ok=True)
    loader = D.real_loader()
    for b, h in cells:
        c = lab(b, h); tag = "" if a.n_boot == 1000 else f"_nb{a.n_boot}"
        done = OUT / f"CELL_{c}{tag}.json"
        if done.is_file():
            print(f"== {c}: đã xong, bỏ qua", flush=True); continue
        print(f"== {c}", flush=True)
        models = load_models(b, h)
        events = loader(b, h)[0].attrs["events"]
        c2, rep = c2_cell(b, h, models, events, a.n_boot)
        c1 = c1_cell(b, h, models)
        c3p, c3d = c3_cell(b, h, models, events)
        for nm, df in (("c2", c2), ("repro", rep), ("c1", c1), ("c3_seed_prauc", c3p), ("c3_drift", c3d)):
            df.to_csv(OUT / f"{nm}_{c}{tag}.csv", index=False)
        json.dump(dict(cell=c, n_boot=a.n_boot, repro_n=int(len(rep)), repro_all_match=bool(rep["match"].all()) if len(rep) else None),
                  open(done, "w", encoding="utf-8"))
        print(f"   repro: {int(rep['match'].sum()) if len(rep) else 0}/{len(rep)} khớp", flush=True)
    # tổng hợp
    tag = "" if a.n_boot == 1000 else f"_nb{a.n_boot}"
    fs = sorted(OUT.glob(f"c2_*{tag}.csv")); fs = [f for f in fs if (tag or "_nb" not in f.name)]
    if fs:
        C2 = pd.concat([pd.read_csv(f) for f in fs]); C2.to_csv(OUT / f"C2_ALL{tag}.csv", index=False)
        cls = [dict(scope=s, comparison=cmp, run=g["run"].iloc[0], n_cells=len(g), n_powered=int(g["powered"].sum()), classification=classify(g))
               for (s, cmp), g in C2[C2["d_pr_auc"].notna()].groupby(["scope", "comparison"])]
        pd.DataFrame(cls).to_csv(OUT / f"C2_CLASSIFICATION{tag}.csv", index=False)
        print(pd.DataFrame(cls).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
