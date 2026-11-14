# -*- coding: utf-8 -*-
r"""
score_rgcn_check.py — CHẤM ĐIỂM hậu kiểm R-GCN theo docs/PLAN_POST_FREEZE_2026-11-14.md §3. KHÔNG train.
Chạy: python research\post_freeze\rgcn_check\score_rgcn_check.py [--cells R_n1_1pct_down_24h,R_n1_1pct_down_6h] [--out-dir out_score] [--n-boot 1000]
Đối chứng: M5a/M5b/M5x cùng seed lấy từ R1 (research\s6_multiseed\out); M2, M0_dir từ run1. Cổng G1–G4 phải ĐẠT.
Chính: M5r vs M5a cùng seed (ghép đôi, bootstrap theo cụm). Phụ: vs M5b, M5x, M2, M0_dir (tham khảo).
Phân loại (cùng quy tắc R5): ỔN ĐỊNH_CÓ_ÍCH / ỔN ĐỊNH_KHÔNG_ÍCH / ỔN ĐỊNH_CÓ_HẠI / NHẠY_SEED; ô không đủ lực => KHÔNG_ĐỦ_LỰC (chỉ báo số).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as C  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402

RUN1 = C.RUN1
NEW = HERE / "out"
STATIC = C.REPO / "research" / "s6_multiseed" / "out"
KEY = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)  # noqa: E731
PRIMARY = (("M5r", "M5a"),)
SECONDARY = (("M5r", "M5b"), ("M5r", "M5x"), ("M5r", "M2"), ("M5r", "M0_dir"))


def rd(p) -> pd.DataFrame:
    o = pd.read_parquet(p)
    o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True); o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
    return o


def scope_rows(o: pd.DataFrame, scope: str) -> pd.DataFrame:
    ex = C.SCOPES[scope]
    return o if not ex else o[~o["coin"].isin(ex)].reset_index(drop=True)


def align(models: dict) -> None:
    ref = set(KEY(models["M5a@run1"]))
    for k, o in list(models.items()):
        kk = KEY(o)
        if not ref <= set(kk):
            raise RuntimeError(f"{k}: thiếu hàng so với M5a run1")
        models[k] = o[kk.isin(ref)].sort_values(["fold_id", "row"]).reset_index(drop=True)


def load(base: str, h: int, seeds: list) -> dict:
    c = C.lab(base, h); d = base.rsplit("_", 1)[1]
    m = {"M2": rd(RUN1 / "S6_graph" / c / "oof" / "M2.parquet"), "M0_dir": rd(RUN1 / "S0_rule" / c / "oof" / f"M0_dir_{d}.parquet"),
         "M5a@run1": rd(RUN1 / "S6_graph" / c / "oof" / "M5a.parquet")}
    for k in seeds:
        m[f"M5r@{k}"] = rd(NEW / c / "oof" / f"M5r_seed{k}.parquet")
        for n in ("M5a", "M5b", "M5x"):
            f = STATIC / c / "oof" / f"{n}_seed{k}.parquet"
            if not f.is_file():
                raise RuntimeError(f"thiếu đối chứng R1: {f}")
            m[f"{n}@{k}"] = rd(f)
    align(m)
    return m


def pr_auc(o: pd.DataFrame, events, h: int) -> float:
    return float(AG.aggregate_oof(o, events, horizon_h=h, n_boot=2, probabilistic=True)["metrics"]["pr_auc"]["point"])


def classify(g: pd.DataFrame, R: float) -> str:
    nc = int((g["verdict"] == "CONTRIBUTES").sum()); nn = int((g["verdict"] == "NEGATIVE").sum()); d = g["d_pr_auc"].mean()
    if nc >= 5 and abs(d) > R: return "ỔN ĐỊNH_CÓ_ÍCH"
    if nn >= 5: return "ỔN ĐỊNH_CÓ_HẠI"
    if nc == 0 and abs(d) < R: return "ỔN ĐỊNH_KHÔNG_ÍCH"
    return "NHẠY_SEED"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="R_n1_1pct_down_24h,R_n1_1pct_down_6h")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="out_score")
    a = ap.parse_args(argv)
    C.assert_frozen()
    out = HERE / a.out_dir; out.mkdir(exist_ok=True)
    st = NEW / "gate" / "GATE_STATUS.json"
    if not st.is_file() or not json.loads(st.read_text(encoding="utf-8")).get("all_ok"):
        raise SystemExit("Cổng G1–G4 chưa đạt — không chấm điểm.")
    loader = D.real_loader()
    allp, allc = [], []
    for c in a.cells.split(","):
        base, h = c.rsplit("_", 1); h = int(h[:-1])
        seeds = [k for k in range(6) if (NEW / c / "oof" / f"M5r_seed{k}.parquet").is_file()]
        if not seeds:
            print(f"{c}: chưa có seed nào, bỏ qua"); continue
        models = load(base, h, seeds)
        events = loader(base, h)[0].attrs["events"]
        for scope in C.SCOPES:
            sub = {k: scope_rows(o, scope) for k, o in models.items()}
            npos = int(sub["M2"]["y"].sum())
            if npos == 0:
                continue
            for n in ("M5r", "M5a", "M5b", "M5x"):
                vals = {k: pr_auc(sub[f"{n}@{k}"], events, h) for k in seeds}
                v = np.array(list(vals.values()))
                allp.append(dict(cell=c, scope=scope, model=n, n_seeds=len(v), mean=v.mean(), sd=(v.std(ddof=1) if len(v) > 1 else np.nan), min=v.min(), max=v.max(),
                                 R=v.max() - v.min(), n_pos_rows=npos, **{f"s{k}": x for k, x in vals.items()}))
            for k in seeds:
                for ca, cb in (*PRIMARY, *SECONDARY):
                    ka = f"{ca}@{k}"; kb = f"{cb}@{k}" if cb.startswith("M5") else cb
                    row = dict(cell=c, scope=scope, seed_k=k, comparison=f"{ca}_vs_{cb}", primary=(ca, cb) in PRIMARY, n_pos_rows=npos)
                    try:
                        res = AG.compare_oof(sub[ka], sub[kb], events, horizon_h=h, n_boot=a.n_boot, probabilistic_a=True,
                                             probabilistic_b=(cb != "M0_dir"), reference_is_rule=(cb == "M0_dir"))
                    except Exception as e:  # noqa: BLE001
                        allc.append({**row, "error": f"{type(e).__name__}: {e}"}); continue
                    d = res["deltas"]["d_pr_auc"]
                    allc.append({**row, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": res["mde"], "n_clusters_pos": res["n_clusters_pos"],
                                 "powered": bool(npos >= C.MIN_POS_ROWS and res["n_clusters_pos"] >= C.MIN_POS_CLUSTERS), "verdict": res["verdict"]})
            print(f"   {c} / {scope}: xong", flush=True)
    P, CC = pd.DataFrame(allp), pd.DataFrame(allc)
    P.to_csv(out / "prauc_by_seed.csv", index=False); CC.to_csv(out / "compare_by_seed.csv", index=False)
    cls = []
    if len(CC) and "verdict" in CC:
        Cv = CC[CC["d_pr_auc"].notna() & CC["primary"]]
        for (c, scope, cmp), g in Cv.groupby(["cell", "scope", "comparison"]):
            ca, cb = cmp.split("_vs_")
            Rr = float(max(P[(P.cell == c) & (P.scope == scope) & (P.model == ca)]["R"].max(), P[(P.cell == c) & (P.scope == scope) & (P.model == cb)]["R"].max()))
            powered = bool(g["powered"].all())
            cls.append(dict(cell=c, scope=scope, comparison=cmp, n_seeds=len(g), powered=powered, d_mean=g["d_pr_auc"].mean(), d_min=g["d_pr_auc"].min(),
                            d_max=g["d_pr_auc"].max(), n_pos_delta=int((g["d_pr_auc"] > 0).sum()), n_contributes=int((g["verdict"] == "CONTRIBUTES").sum()),
                            n_negative=int((g["verdict"] == "NEGATIVE").sum()), R_noise=Rr, classification=(classify(g, Rr) if powered else "KHÔNG_ĐỦ_LỰC")))
    CL = pd.DataFrame(cls); CL.to_csv(out / "classification.csv", index=False)
    C.write_meta(out, "score_rgcn_check", cells=a.cells.split(","), n_boot=a.n_boot)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\nPR-AUC theo seed"); print(P.round(3).to_string(index=False))
    print("\nPhân loại (M5r vs M5a cùng seed)"); print(CL.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
