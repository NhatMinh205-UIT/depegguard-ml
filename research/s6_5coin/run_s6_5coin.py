# -*- coding: utf-8 -*-
r"""
run_s6_5coin.py — chấm lại S6 (GraphSAGE/GAT vs baseline độc lập) trên phạm vi 5coin / 4conn từ OOF run1 đã lưu. KHÔNG train.
Quy tắc đặt trước: PLAN_S6_5COIN.md. Chạy: python research/s6_5coin/run_s6_5coin.py [--cells ...]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402

LABEL = "S6_5COIN — post-hoc, chấm lại OOF run1/S6_graph trên tập con hàng; không chọn lại mô hình (SPEC §15)"
CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_down", 1),
         ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6), ("R_n1_1pct_up", 1)]
SCOPES = {"all": None, "5coin": ("LUSD", "FRAX"), "4conn": ("LUSD", "FRAX", "UST")}
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5
N_BOOT = 1000
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
OUT = Path(__file__).resolve().parent / "out"
MODELS = ["M2", "M5x", "M5a", "M5b", "M5a_direct", "M5b_direct"]
PAIRS = [("M5a", "M5x"), ("M5b", "M5x"), ("M5a_direct", "M5x"), ("M5b_direct", "M5x"), ("M5a", "M5a_direct"),
         ("M5b", "M5b_direct"), ("M5a", "M2"), ("M5b", "M2"), ("M5a", "M0_dir"), ("M5b", "M0_dir")]


def label(b, h): return f"{b}_{h}h"


def read(stage, cell, name):
    o = pd.read_parquet(RUN1 / stage / cell / "oof" / f"{name}.parquet")
    return o


def scope_rows(o, scope):
    ex = SCOPES[scope]
    return o if ex is None else o[~o["coin"].isin(ex)].reset_index(drop=True)


def classify(g):
    p = g[g["powered"] == True]  # noqa: E712
    if p.empty: return "KHÔNG_ĐỦ_LỰC"
    if (p["verdict"] == "NEGATIVE").any(): return "CÓ_HẠI"
    n = int((p["verdict"] == "CONTRIBUTES").sum())
    if n and n >= 0.5 * len(p): return "ỦNG_HỘ_NHẤT_QUÁN"
    if n: return "DẤU_HIỆU_LẺ"
    return "KHÔNG_CÓ_BẰNG_CHỨNG"


def run_cell(base, h, loader, log=print):
    cell_name = label(base, h)
    direction = base.rsplit("_", 1)[1]
    events = loader(base, h)[0].attrs["events"]
    oofs = {m: read("S6_graph", cell_name, m) for m in MODELS}
    oofs["M0_dir"] = read("S0_rule", cell_name, f"M0_dir_{direction}")
    key = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)
    ref = set(key(oofs["M5a"]))
    for m, o in oofs.items():
        if set(key(o)) != ref:           # M0_dir có thể rộng hơn: chỉ giữ các hàng chung
            oofs[m] = o[key(o).isin(ref)].reset_index(drop=True)
    for m in oofs:
        oofs[m] = oofs[m].sort_values(["fold_id", "row"]).reset_index(drop=True)
    saved = pd.read_csv(RUN1 / "S6_graph" / cell_name / "comparisons.csv")
    rows, cmps = [], []
    for scope in SCOPES:
        sub = {m: scope_rows(o, scope) for m, o in oofs.items()}
        npos = int(sub["M5a"]["y"].sum())
        for a, b in PAIRS:
            base_row = dict(cell=cell_name, scope=scope, comparison=f"{a}_vs_{b}", n_rows=len(sub[a]), n_pos_rows=npos)
            if npos == 0:
                cmps.append({**base_row, "error": "không có hàng dương"}); continue
            try:
                c = AG.compare_oof(sub[a], sub[b], events, horizon_h=h, n_boot=N_BOOT, probabilistic_a=True, probabilistic_b=(b != "M0_dir"),
                                   reference_is_rule=(b == "M0_dir"))
            except Exception as e:  # noqa: BLE001
                cmps.append({**base_row, "error": f"{type(e).__name__}: {e}"}); continue
            d = c["deltas"]["d_pr_auc"]
            powered = bool(npos >= MIN_POS_ROWS and c["n_clusters_pos"] >= MIN_POS_CLUSTERS)
            cmps.append({**base_row, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": c["mde"], "n_clusters_pos": c["n_clusters_pos"],
                         "powered": powered, "verdict": c["verdict"], "verdict_before_power": c["verdict_before_power"]})
        for m in ["M0_dir"] + MODELS:
            o = sub[m]
            if int(o["y"].sum()) == 0: continue
            try:
                a = AG.aggregate_oof(o, events, horizon_h=h, n_boot=N_BOOT, probabilistic=(m != "M0_dir"))
                mm = a["metrics"]
                rows.append(dict(cell=cell_name, scope=scope, model=m, n_rows=len(o), n_pos_rows=int(o["y"].sum()), n_clusters_pos=a["meta"]["n_clusters_pos"],
                                 pr_auc=mm["pr_auc"]["point"], pr_auc_lo=mm["pr_auc"].get("lo", np.nan), pr_auc_hi=mm["pr_auc"].get("hi", np.nan)))
            except Exception as e:  # noqa: BLE001
                rows.append(dict(cell=cell_name, scope=scope, model=m, error=f"{type(e).__name__}: {e}"))
    cm = pd.DataFrame(cmps)
    # kiểm tái lập: scope all vs comparisons.csv đã lưu
    rep = []
    for _, r in cm[(cm["scope"] == "all") & cm["d_pr_auc"].notna()].iterrows():
        s = saved[saved["comparison"] == r["comparison"]]
        if s.empty: continue                                  # M0_dir pair không có trong S6 comparisons
        s = s.iloc[0]
        ok = abs(float(s["d_pr_auc"]) - r["d_pr_auc"]) < 1e-9 and str(s["verdict"]) == str(r["verdict_before_power"] if False else r["verdict"])
        rep.append(dict(cell=cell_name, comparison=r["comparison"], saved_d=float(s["d_pr_auc"]), new_d=r["d_pr_auc"], saved_verdict=s["verdict"], new_verdict=r["verdict"], match=bool(ok)))
    return pd.DataFrame(rows), cm, pd.DataFrame(rep)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--cells"); a = ap.parse_args(argv)
    cells = CELLS if not a.cells else [c for c in CELLS if label(*c) in a.cells.split(",")]
    OUT.mkdir(exist_ok=True)
    loader = D.real_loader()
    R, C, P = [], [], []
    for b, h in cells:
        print(f"== {label(b, h)}", flush=True)
        r, c, p = run_cell(b, h, loader)
        R.append(r); C.append(c); P.append(p)
        pd.concat(R).to_csv(OUT / "models_by_scope.csv", index=False)
        pd.concat(C).to_csv(OUT / "comparisons_by_scope.csv", index=False)
        pd.concat(P).to_csv(OUT / "repro_check.csv", index=False)
        print(f"   repro {int(p['match'].sum())}/{len(p)} khớp", flush=True)
    C = pd.concat(C); P = pd.concat(P)
    cls = []
    for (scope, comp), g in C[C["d_pr_auc"].notna()].groupby(["scope", "comparison"]):
        cls.append(dict(scope=scope, comparison=comp, n_cells=len(g), n_powered=int(g["powered"].sum()), classification=classify(g)))
    pd.DataFrame(cls).to_csv(OUT / "classification.csv", index=False)
    all_ok = bool(P["match"].all()) if len(P) else False
    json.dump(dict(label=LABEL, repro_all_match=all_ok, n_repro=int(len(P))), open(OUT / "META.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TÁI LẬP:", "TẤT CẢ KHỚP" if all_ok else "CÓ CẶP KHÔNG KHỚP — KHÔNG TIN SỐ 5coin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
