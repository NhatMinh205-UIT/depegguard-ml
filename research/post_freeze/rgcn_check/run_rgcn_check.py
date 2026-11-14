# -*- coding: utf-8 -*-
r"""
run_rgcn_check.py — HẬU KIỂM 3: R-GCN tách 3 họ cạnh (shared_pool, collateral_exposure, lending_link) so với GraphSAGE gộp cạnh của run1.
Ngoài train_v2/, không đụng run1. Mẫu theo R5 (research/s6_dyn). Kế hoạch và quy tắc phân loại đặt TRƯỚC: docs/PLAN_POST_FREEZE_2026-11-14.md §3.

Chạy trên PC của run1 (RTX 5050). KHÔNG chạy song song với script khác.
Thứ tự bắt buộc:
  1) python research\post_freeze\rgcn_check\run_rgcn_check.py --gate     # G1, G2, G3, G4. Vài phút.
  2) python research\post_freeze\rgcn_check\run_rgcn_check.py            # giai đoạn 1: down 24h, down 6h × 6 seed (≈ 30 phút, CHƯA đo)
  3) python research\post_freeze\rgcn_check\run_rgcn_check.py --cells R_n1_1pct_up_24h,R_n1_1pct_up_6h   # giai đoạn 2 (tùy chọn)
Không qua cổng thì lệnh 2/3 từ chối chạy. Resumable theo (ô, seed). Seed thật = 20261103 + k, k = 0…5 (cùng seed với R1 để ghép cặp).
Sau đó: python research\post_freeze\rgcn_check\score_rgcn_check.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import _common as C  # noqa: E402
from rgcn_models import RGCN1Model, RGCN3Model, relation_matrices  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.graph import edges as E  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402
from train_v2.seq.windows import CellContext  # noqa: E402

OUT = HERE / "out"
GATE_DIR = OUT / "gate"
PRIMARY_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6)]
ALL_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6)]


def train(ctx, factory, k: int, *, extra: dict | None = None) -> pd.DataFrame:
    cfg = dict(S.model_registry(ctx)["M5a"][1])                # đúng cfg của M5a run1 (rỗng ở chế độ thật)
    cfg.update(extra or {})
    res = EX.run_feature_set(ctx.cell, ctx.folds(), factory, S.full_cols(ctx), events=ctx.events, horizon_h=ctx.horizon, n_boot=20,
                             cfg=(cfg or None), seed=paths.SEED + k)
    if res["status"] != "OK":
        raise RuntimeError(f"seed+{k} không chạy được: {res.get('reason', res['status'])}")
    return res["oof"]


def diff(a: pd.DataFrame, b: pd.DataFrame):
    m = a.merge(b, on=["fold_id", "row"], how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    only = int((m["_merge"] != "both").sum())
    d = float((both["score_a"] - both["score_b"]).abs().max()) if len(both) else float("nan")
    return len(both), only, d


def gate(loader) -> None:
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    ident = C.assert_frozen()
    rows.append(dict(gate="G3 hash train_v2 + config", cell="-", detail=ident["code_tree_sha256"], max_abs_diff=0.0, ok=True))
    # G4: topology — hợp ba họ cạnh == ma trận kề gộp của run1, ở MỌI ô chính
    topo = {}
    for b, h in ALL_CELLS:
        cell, _ = loader(b, h)
        coins = CellContext(cell["coin"].to_numpy(), cell["event_ts"]).coins
        A = E.adjacency(coins, E.KINDS, True)
        rel = relation_matrices(coins, True)
        ok = bool(((np.sum(rel, axis=0) > 0) == (A > 0)).all())
        topo[C.lab(b, h)] = dict(coins=coins, message_edges_union=int((A > 0).sum()),
                                 per_relation={k: int((r > 0).sum()) for k, r in zip(("shared_pool", "collateral_exposure", "lending_link"), rel)},
                                 isolated=E.isolated_coins(coins))
        rows.append(dict(gate="G4 topology == run1", cell=C.lab(b, h), detail=json.dumps(topo[C.lab(b, h)]["per_relation"]), max_abs_diff=0.0, ok=ok))
        print(rows[-1], flush=True)
    (GATE_DIR / "topology.json").write_text(json.dumps(topo, ensure_ascii=False, indent=1), encoding="utf-8")
    # G1: một quan hệ == M5a run1 (từng hàng), ô down 6h
    b, h = PRIMARY_CELLS[1]
    cell, gm = loader(b, h)
    ctx = S.Ctx(base=b, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
    t0 = time.time()
    o1 = train(ctx, RGCN1Model, 0)
    run1 = pd.read_parquet(C.RUN1 / "S6_graph" / C.lab(b, h) / "oof" / "M5a.parquet")
    n, only, d = diff(o1, run1)
    rows.append(dict(gate="G1 R-GCN 1 quan hệ == M5a run1", cell=C.lab(b, h), detail=f"{n} hàng, {only} lệch khóa, {time.time() - t0:.0f}s", max_abs_diff=d,
                     ok=bool(only == 0 and n == len(run1) and d == 0.0)))
    print(rows[-1], flush=True)
    # G2: ba quan hệ, cùng seed chạy hai lần giống hệt
    t0 = time.time()
    a1, a2 = train(ctx, RGCN3Model, 0), train(ctx, RGCN3Model, 0)
    n, only, d = diff(a1, a2)
    rows.append(dict(gate="G2 R-GCN 3 quan hệ tất định", cell=C.lab(b, h), detail=f"{n} hàng, {only} lệch khóa, {time.time() - t0:.0f}s", max_abs_diff=d,
                     ok=bool(only == 0 and d == 0.0)))
    print(rows[-1], flush=True)
    ok_all = all(r["ok"] for r in rows)
    pd.DataFrame(rows).to_csv(GATE_DIR / "gates.csv", index=False)
    (GATE_DIR / "GATE_STATUS.json").write_text(json.dumps(dict(label=C.LABEL, all_ok=ok_all, gates=rows), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("CỔNG:", "ĐẠT — được chạy bước 2" if ok_all else "KHÔNG ĐẠT — dừng, không chạy bước 2 và không báo số")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--cells")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--out-dir")
    a = ap.parse_args(argv)
    global OUT, GATE_DIR
    if a.out_dir:
        OUT = Path(a.out_dir); GATE_DIR = OUT / "gate"
    C.assert_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    loader = D.real_loader()
    if a.gate:
        gate(loader); return 0
    st = GATE_DIR / "GATE_STATUS.json"
    if not st.is_file() or not json.loads(st.read_text(encoding="utf-8")).get("all_ok"):
        raise SystemExit("Cổng G1–G4 chưa đạt (hoặc chưa chạy --gate) — không chạy huấn luyện chính.")
    seeds = [int(x) for x in a.seeds.split(",")]
    for b, h in C.parse_cells(a.cells, PRIMARY_CELLS if not a.cells else ALL_CELLS):
        c = C.lab(b, h); cdir = OUT / c; (cdir / "oof").mkdir(parents=True, exist_ok=True)
        cell, gm = loader(b, h)
        ctx = S.Ctx(base=b, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
        print(f"== {c}", flush=True)
        for k in seeds:
            f = cdir / "oof" / f"M5r_seed{k}.parquet"
            if f.is_file():
                print(f"   M5r seed+{k}: đã có, bỏ qua"); continue
            t0 = time.time()
            o = train(ctx, RGCN3Model, k)
            o.to_parquet(f, index=False)
            print(f"   M5r seed+{k}: xong {time.time() - t0:.0f}s, {len(o)} hàng OOF", flush=True)
    C.write_meta(OUT, "rgcn_check", seeds=seeds, cells=[C.lab(*x) for x in C.parse_cells(a.cells, PRIMARY_CELLS if not a.cells else ALL_CELLS)])
    print("XONG. Chạy tiếp score_rgcn_check.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
