# -*- coding: utf-8 -*-
r"""
run_s6_ust_edges.py — train lại CHỈ M5a/M5b với cạnh UST (PLAN_S6_UST_EDGES.md). Ngoài train_v2/, không đụng run1.
Chạy: python research/s6_ust_edges/run_s6_ust_edges.py [--cells R_n1_1pct_down_24h,...] [--control]
  --control : thêm M5a với cạnh CŨ ở ô down_24h (đo mức ồn nền; PLAN §3b)
Resumable: mỗi (ô, mô hình) lưu OOF parquet; chạy lại cùng lệnh sẽ bỏ qua cái đã xong.
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from train_v2.common import paths  # noqa: E402
from train_v2.graph import edges as E  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

LABEL = "S6_UST_EDGES — post-hoc THĂM DÒ; run1 giữ nguyên là kết quả chính"
RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
OUT = Path(__file__).resolve().parent / "out"
CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_down", 1),
         ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6), ("R_n1_1pct_up", 1)]
_POOLB = "raw/C_defi_lending/curve_pools_v1/UST_3CRV_B (pool 0xCEAF…B269, hourly state; QA: research/pool_signal, QA_REPORT.json)"
UST_EDGES = tuple(E.Edge("shared_pool", "UST", k, False, _POOLB, note="metapool UST-3CRV qua 3CRV (S6_UST_EDGES, post-hoc)", indirect=True)
                  for k in ("DAI", "USDC", "USDT"))
ORIG_EDGES = tuple(E.EDGES)


def label(b, h): return f"{b}_{h}h"


def set_edges(with_ust: bool):
    E.EDGES = ORIG_EDGES + (UST_EDGES if with_ust else ())


def check_isolation():
    coins = ["DAI", "FRAX", "LUSD", "USDC", "USDT", "USDe", "UST"]
    set_edges(False); a = E.isolated_coins(coins); a_dir = E.isolated_coins(coins, include_indirect=False)
    set_edges(True); b = E.isolated_coins(coins); b_dir = E.isolated_coins(coins, include_indirect=False)
    info = dict(orig_isolated=a, orig_isolated_direct=a_dir, new_isolated=b, new_isolated_direct=b_dir)
    assert "UST" in a and "UST" not in b and "UST" in b_dir, f"kiểm tra cô lập sai: {info}"
    return info


def fit(ctx, name, cdir, tag, with_ust, log):
    f = cdir / "oof" / f"{tag}.parquet"
    if f.is_file():
        log(f"   {tag}: đã có, bỏ qua"); return
    set_edges(with_ust)
    fac, cfg = S.model_registry(ctx)[name]
    t0 = time.time()
    res = S._fs(ctx, fac, cfg, S.full_cols(ctx), ctx.folds())
    if res["status"] != "OK":
        raise RuntimeError(f"{tag} không chạy được: {res.get('reason', res['status'])}")
    (cdir / "oof").mkdir(parents=True, exist_ok=True)
    res["oof"].to_parquet(f, index=False)
    log(f"   {tag}: xong {time.time() - t0:.0f}s, {len(res['oof'])} hàng OOF")


def fit_seed(ctx, name, cdir, tag, with_ust, seed, log):
    """ADDENDUM 2026-11-11 (PLAN §3d): cùng cấu hình nhưng seed khác, đo biến thiên do huấn luyện (không phải do cạnh)."""
    from train_v2.common import experiments as EX
    f = cdir / "oof" / f"{tag}.parquet"
    if f.is_file():
        log(f"   {tag}: đã có, bỏ qua"); return
    set_edges(with_ust)
    fac, cfg = S.model_registry(ctx)[name]
    t0 = time.time()
    res = EX.run_feature_set(ctx.cell, ctx.folds(), fac, S.full_cols(ctx), events=ctx.events, horizon_h=ctx.horizon, n_boot=20,
                             cfg=(dict(cfg) if cfg else None), seed=seed)
    if res["status"] != "OK":
        raise RuntimeError(f"{tag} không chạy được: {res.get('reason', res['status'])}")
    (cdir / "oof").mkdir(parents=True, exist_ok=True)
    res["oof"].to_parquet(f, index=False)
    log(f"   {tag}: xong {time.time() - t0:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--cells"); ap.add_argument("--control", action="store_true"); ap.add_argument("--seed-variation", action="store_true"); a = ap.parse_args(argv)
    cells = CELLS if not a.cells else [c for c in CELLS if label(*c) in a.cells.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    ident = D.run_identity()
    if ident["code_tree_sha256"] != RUN1_CODE_HASH:
        raise SystemExit(f"Mã train_v2 đã đổi so với run1 ({ident['code_tree_sha256']}) — dừng.")
    iso = check_isolation(); print("Cô lập:", iso, flush=True)
    loader = D.real_loader()
    for b, h in cells:
        name = label(b, h); cdir = OUT / name; print(f"== {name}", flush=True)
        cell, gm = loader(b, h)
        ctx = S.Ctx(base=b, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
        fit(ctx, "M5a", cdir, "M5a_ust", True, print)
        fit(ctx, "M5b", cdir, "M5b_ust", True, print)
        if a.control and name == "R_n1_1pct_down_24h":
            fit(ctx, "M5a", cdir, "M5a_control_origedges", False, print)
        if a.seed_variation:
            for k in (1, 2):
                for with_ust, nm in ((False, "orig"), (True, "ust")):
                    fit_seed(ctx, "M5a", cdir, f"M5a_{nm}_seed{k}", with_ust, paths.SEED + k, print)
        set_edges(False)
    json.dump(dict(label=LABEL, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), seed=paths.SEED, code_hash=ident["code_tree_sha256"],
                   hash_unchanged=True, isolation=iso, cells=[label(*c) for c in cells], control=a.control, seed_variation=a.seed_variation), open(OUT / "META.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("XONG. Chạy tiếp script chấm điểm sau khi có đủ ô.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
