# -*- coding: utf-8 -*-
r"""
run_s6_multiseed.py — R1: train lại M5a/M5b/M5x với nhiều seed (PLAN_S6_MULTISEED.md). Ngoài train_v2/, không đụng run1.
Chạy: python research/s6_multiseed/run_s6_multiseed.py [--cells R_n1_1pct_down_24h,R_n1_1pct_down_6h] [--seeds 0,1,2,3,4,5] [--models M5a,M5b,M5x]
Seed thật = 20261103 + k (k=0 là đối chứng tái lập run1). Resumable: mỗi (ô, mô hình, k) lưu OOF; chạy lại sẽ bỏ qua cái đã xong.
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from train_v2.common import paths  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

LABEL = "S6_MULTISEED — post-hoc; run1 giữ nguyên là kết quả chính"
RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
OUT = Path(__file__).resolve().parent / "out"
ALL_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6)]


def lab(b, h): return f"{b}_{h}h"


def fit(ctx, name, cdir, k, log):
    f = cdir / "oof" / f"{name}_seed{k}.parquet"
    if f.is_file():
        log(f"   {name} seed+{k}: đã có, bỏ qua"); return
    fac, cfg = S.model_registry(ctx)[name]
    t0 = time.time()
    res = EX.run_feature_set(ctx.cell, ctx.folds(), fac, S.full_cols(ctx), events=ctx.events, horizon_h=ctx.horizon, n_boot=20,
                             cfg=(dict(cfg) if cfg else None), seed=paths.SEED + k)
    if res["status"] != "OK":
        raise RuntimeError(f"{name} seed+{k} không chạy được: {res.get('reason', res['status'])}")
    (cdir / "oof").mkdir(parents=True, exist_ok=True)
    res["oof"].to_parquet(f, index=False)
    log(f"   {name} seed+{k}: xong {time.time() - t0:.0f}s, {len(res['oof'])} hàng OOF")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="R_n1_1pct_down_24h,R_n1_1pct_down_6h")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--models", default="M5x,M5a,M5b")
    a = ap.parse_args(argv)
    want = a.cells.split(","); cells = [c for c in ALL_CELLS if lab(*c) in want]
    if not cells: raise SystemExit(f"không có ô hợp lệ trong {want}")
    seeds = [int(x) for x in a.seeds.split(",")]; models = a.models.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    ident = D.run_identity()
    if ident["code_tree_sha256"] != RUN1_CODE_HASH:
        raise SystemExit(f"Mã train_v2 đã đổi so với run1 ({ident['code_tree_sha256']}) — dừng.")
    loader = D.real_loader()
    for b, h in cells:
        c = lab(b, h); cdir = OUT / c; print(f"== {c}", flush=True)
        cell, gm = loader(b, h)
        ctx = S.Ctx(base=b, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
        for k in seeds:           # k ngoài, mô hình trong: sau mỗi seed đã có đủ 3 mô hình
            for m in models:
                fit(ctx, m, cdir, k, print)
    json.dump(dict(label=LABEL, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), base_seed=paths.SEED,
                   code_hash=ident["code_tree_sha256"], hash_unchanged=True, cells=[lab(*c) for c in cells], seeds=seeds, models=models),
              open(OUT / "META.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("XONG. Chạy tiếp score_s6_multiseed.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
