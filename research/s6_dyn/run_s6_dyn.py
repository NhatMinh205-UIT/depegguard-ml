# -*- coding: utf-8 -*-
r"""
run_s6_dyn.py — R5 (PLAN_DYN_GNN_R5.md): M5a_dyn / M5b_dyn. Ngoài train_v2/, không đụng run1.
Chạy trên PC của run1 (RTX 5050). KHÔNG chạy song song với script khác.

Thứ tự bắt buộc:
  1) python research\s6_dyn\run_s6_dyn.py --gate          # G1 (w≡1 tái lập run1), G2 (chạy hai lần giống hệt), G3 (hash). Vài phút.
  2) python research\s6_dyn\run_s6_dyn.py                 # giai đoạn 1: down 24h, down 6h × 2 mô hình × 6 seed (≈ 1 giờ)
  3) python research\s6_dyn\run_s6_dyn.py --cells R_n1_1pct_up_24h,R_n1_1pct_up_6h   # giai đoạn 2 (tùy chọn)
Không qua cổng thì lệnh 2/3 từ chối chạy. Resumable: mỗi (ô, mô hình, seed) lưu OOF; chạy lại sẽ bỏ qua cái đã xong.
Seed thật = 20261103 + k, k = 0…5.
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from train_v2.common import paths  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402
from dyn_models import DynGraphSAGE, DynGAT  # noqa: E402

LABEL = "S6_DYN — post-hoc, THĂM DÒ; run1 giữ nguyên là kết quả chính"
RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
OUT = HERE / "out"
GATE_DIR = OUT / "gate"
ALL_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6)]
FACT = {"M5a_dyn": DynGraphSAGE, "M5b_dyn": DynGAT}
STATIC_OF = {"M5a_dyn": "M5a", "M5b_dyn": "M5b"}
KEY = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)  # noqa: E731


def lab(b, h): return f"{b}_{h}h"


def train(ctx, name, k, *, unit: bool):
    cfg = dict(S.model_registry(ctx)[STATIC_OF[name]][1])      # đúng cfg của M5a/M5b run1
    if unit:
        cfg["dyn_unit"] = True
    res = EX.run_feature_set(ctx.cell, ctx.folds(), FACT[name], S.full_cols(ctx), events=ctx.events, horizon_h=ctx.horizon, n_boot=20,
                             cfg=(cfg or None), seed=paths.SEED + k)
    if res["status"] != "OK":
        raise RuntimeError(f"{name} seed+{k} không chạy được: {res.get('reason', res['status'])}")
    return res["oof"]


def diff(a, b):
    m = a.merge(b, on=["fold_id", "row"], how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    only = int((m["_merge"] != "both").sum())
    d = float((both["score_a"] - both["score_b"]).abs().max()) if len(both) else float("nan")
    return len(both), only, d


def gate(loader):
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    ident = D.run_identity()
    rows.append(dict(gate="G3 hash train_v2", cell="-", model="-", detail=ident["code_tree_sha256"], max_abs_diff=0.0,
                     ok=bool(ident["code_tree_sha256"] == RUN1_CODE_HASH)))
    for b, h in ALL_CELLS[:2]:                               # G1 ở hai ô down (ô up quá đắt cho một cổng)
        c = lab(b, h); cell, gm = loader(b, h)
        ctx = S.Ctx(base=b, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
        for name in FACT:
            t0 = time.time()
            o = train(ctx, name, 0, unit=True)
            run1 = pd.read_parquet(RUN1 / "S6_graph" / c / "oof" / f"{STATIC_OF[name]}.parquet")
            n, only, d = diff(o, run1)
            ok = bool(only == 0 and n == len(run1) and d == 0.0)
            rows.append(dict(gate="G1 w≡1 == run1", cell=c, model=name, detail=f"{n} hàng, {only} lệch khóa, {time.time() - t0:.0f}s", max_abs_diff=d, ok=ok))
            print(rows[-1], flush=True)
    c = lab(*ALL_CELLS[1]); cell, gm = loader(*ALL_CELLS[1])
    ctx = S.Ctx(base=ALL_CELLS[1][0], horizon=ALL_CELLS[1][1], cell=cell, group_map=gm, profile=S.Profile())
    for name in FACT:                                        # G2: hai lần chạy thật (w động) cùng seed phải giống hệt
        a, b2 = train(ctx, name, 0, unit=False), train(ctx, name, 0, unit=False)
        n, only, d = diff(a, b2)
        rows.append(dict(gate="G2 tất định (w động, 2 lần)", cell=c, model=name, detail=f"{n} hàng", max_abs_diff=d, ok=bool(only == 0 and d == 0.0)))
        print(rows[-1], flush=True)
        a.to_parquet(GATE_DIR / f"{name}_dyn_seed0_{c}_check.parquet", index=False)
    rows.append(dict(gate="G4 nhân quả", cell="-", model="-", detail="kiểm trong _batch: mọi hàng dùng cho w đúng giờ t (RuntimeError nếu vi phạm); XY as-of theo G-gates của dữ liệu",
                     max_abs_diff=0.0, ok=True))
    G = pd.DataFrame(rows); G.to_csv(GATE_DIR / "gate_report.csv", index=False)
    allok = bool(G["ok"].all())
    json.dump(dict(label=LABEL, utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), all_ok=allok, code_hash=ident["code_tree_sha256"]),
              open(GATE_DIR / "GATE_STATUS.json", "w", encoding="utf-8"), indent=1)
    print(G.to_string(index=False))
    print("CỔNG:", "ĐẠT" if allok else "KHÔNG ĐẠT — dừng, không chạy huấn luyện chính. Gửi nguyên log cho Claude.")
    return 0 if allok else 2


def fit_cell(ctx, name, cdir, k):
    f = cdir / "oof" / f"{name}_seed{k}.parquet"
    if f.is_file():
        print(f"   {name} seed+{k}: đã có, bỏ qua", flush=True); return
    t0 = time.time()
    o = train(ctx, name, k, unit=False)
    (cdir / "oof").mkdir(parents=True, exist_ok=True)
    o.to_parquet(f, index=False)
    print(f"   {name} seed+{k}: xong {time.time() - t0:.0f}s, {len(o)} hàng OOF", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--cells", default="R_n1_1pct_down_24h,R_n1_1pct_down_6h")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--models", default="M5a_dyn,M5b_dyn")
    a = ap.parse_args(argv)
    ident = D.run_identity()
    if ident["code_tree_sha256"] != RUN1_CODE_HASH:
        raise SystemExit(f"Mã train_v2 đã đổi so với run1 ({ident['code_tree_sha256']}) — dừng.")
    OUT.mkdir(parents=True, exist_ok=True)
    loader = D.real_loader()
    if a.gate:
        return gate(loader)
    st = GATE_DIR / "GATE_STATUS.json"
    if not st.is_file() or not json.load(open(st, encoding="utf-8")).get("all_ok"):
        raise SystemExit("Chưa qua cổng G1–G4. Chạy: python research\\s6_dyn\\run_s6_dyn.py --gate")
    want = a.cells.split(","); cells = [c for c in ALL_CELLS if lab(*c) in want]
    if not cells: raise SystemExit(f"không có ô hợp lệ trong {want}")
    seeds = [int(x) for x in a.seeds.split(",")]; models = a.models.split(",")
    for b, h in cells:
        c = lab(b, h); cdir = OUT / c; print(f"== {c}", flush=True)
        cell, gm = loader(b, h)
        ctx = S.Ctx(base=b, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
        for k in seeds:
            for m in models:
                fit_cell(ctx, m, cdir, k)
    json.dump(dict(label=LABEL, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), base_seed=paths.SEED,
                   code_hash=ident["code_tree_sha256"], hash_unchanged=True, cells=[lab(*c) for c in cells], seeds=seeds, models=models),
              open(OUT / f"META_{'_'.join(lab(*c) for c in cells)}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("XONG. Chạy tiếp score_s6_dyn.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
