# -*- coding: utf-8 -*-
"""
run_threshold_sensitivity.py — ĐỘ NHẠY NGƯỠNG NHÃN (SPEC §2 "Ô độ nhạy ngưỡng", 12 ô).

Hoàn thành phần SPEC §2/§7A mà run1 chưa chạy: R_n1_{0.5pct,3pct}_{down,up} x horizon {1h,6h,24h}.
Đề tài yêu cầu: "Các ngưỡng này cần được kiểm tra độ nhạy". KHÔNG đổi mô hình/đặc trưng/fold/siêu tham số so với run1.

Dùng lại ĐÚNG các hàm của run1 (train_v2.pipeline.stages: model_registry, _fs, _collect, _cmp) => giao thức giống hệt S0/S1:
  M0 (|A_dev_signed|), M0_dir_{dir}, M1 (logit), M2 (LightGBM), cùng fold LOEO from2021, cùng seed, n_boot=1000, bootstrap theo cụm.
Khác run1: (i) bỏ cohort @dev, bỏ M2p, bỏ bảng theo coin/loại (tiết kiệm ~70% thời gian); (ii) thêm chấm điểm phạm vi 5coin
(bỏ LUSD, FRAX, báo cáo S8) và so sánh M2 vs M0_dir trên 5coin, vì phạm vi "all" bị artifact thành phần LUSD/FRAX.

Mã nằm ngoài train_v2/ và scripts/ => không đổi code hash của run1. Kiểm hash trước/sau.
Chế độ thật: dùng lại preflight_real() của run1 (GOLD, config, manifest).
Quy tắc diễn giải đặt trước: PLAN_THRESHOLD_SENSITIVITY.md. Kết quả nào cũng báo cáo; không chọn ô đẹp nhất.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from train_v2.common import manifest as M  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

LABEL = "THRESHOLD_SENSITIVITY — SPEC §2 ô độ nhạy ngưỡng; không dùng chọn lại mô hình/ngưỡng (SPEC §15)"
BASES = ("R_n1_0.5pct_down", "R_n1_0.5pct_up", "R_n1_3pct_down", "R_n1_3pct_up")
HORIZONS = (1, 6, 24)
RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
EXCL_5COIN = ("LUSD", "FRAX")
MODELS = ("M0", "M1", "M2")


def xy_base_name(b: str) -> str:
    """Tên nhãn trong XY: R_n1_0.5pct_down -> R_n1_0.5pct_down (giữ nguyên); chấp nhận biến thể 0_5pct nếu có."""
    return b


def stage_t1(ctx: S.Ctx) -> S.StageOut:
    reg = S.model_registry(ctx)
    facs = {k: v[0] for k, v in reg.items()}
    dirv = f"M0_dir_{ctx.direction}"
    f, cols = ctx.folds(), S.full_cols(ctx)
    out = S.StageOut()
    out.tables["folds"] = S.summarize_folds(f).assign(scheme="loeo", scope="from2021")
    res = {}
    for n in ("M0", dirv, "M1", "M2"):
        res[n] = S._fs(ctx, facs[n], reg[n][1], ["A_dev_signed"] if n in ("M0", dirv) else cols, f)
    S._collect(ctx, out, res, facs, tag=dict(cohort="all"))
    pairs = [(dirv, "M0"), ("M1", "M0"), ("M2", "M0"), ("M2", dirv), ("M2", "M1")]
    S._add_cmp(out, S._cmp(ctx, res, pairs, facs), tag=dict(cohort="all"))
    out.notes.append("T1: cùng giao thức S0/S1 của run1 (LOEO from2021, seed, n_boot), cohort 'all', không M2p/@dev. M2 vs M0_dir là so sánh chính.")
    return S._finish(out)


def stage_full(ctx: S.Ctx) -> S.StageOut:
    """Đầy đủ như run1: S0_rule + S1_baselines (M0, M1, M2, M2p; cohort all và @dev; bảng theo coin/loại) + S7_generalization.
    Chạy NGUYÊN hàm của run1; chỉ gộp đầu ra. Bảng có cột `stage`."""
    parts = {"S0_rule": S.s0_rule(ctx), "S1_baselines": S.s1_baselines(ctx), "S7_generalization": S.s7_generalization(ctx)}
    out = S.StageOut()
    names = {n for o in parts.values() for n in o.tables}
    for n in sorted(names):
        out.tables[n] = pd.concat([o.tables[n].assign(stage=st) for st, o in parts.items() if n in o.tables], ignore_index=True)
    for st in ("S0_rule", "S1_baselines"):          # S1 ghi sau => M0 lấy từ S1 (cùng kết quả với S0)
        out.oofs.update(parts[st].oofs)
    out.notes += sorted({ln for o in parts.values() for ln in o.notes})
    out.notes.append("T1-full: S0+S1+S7 của run1 chạy nguyên văn trên ô độ nhạy ngưỡng.")
    return out


def score_scope(oofs: dict, ctx: S.Ctx, scope: str) -> tuple[list[dict], list[dict]]:
    """Chấm điểm một phạm vi coin trên OOF đã lưu (cùng hàm AG như run1). scope: all | 5coin."""
    dirv = f"M0_dir_{ctx.direction}"
    sub = {k: (v if scope == "all" else v[~v["coin"].isin(EXCL_5COIN)].reset_index(drop=True)) for k, v in oofs.items()}
    rows, cmps = [], []
    for name in ("M0", dirv, "M1", "M2", "M2p"):
        if name not in sub:
            continue
        o = sub[name]
        prob = S._prob(S.model_registry(ctx)[name][0])
        if len(o) == 0 or int(o["y"].sum()) == 0:
            rows.append(dict(model=name, scope=scope, error="không có hàng dương"))
            continue
        try:
            a = AG.aggregate_oof(o, ctx.events, horizon_h=ctx.horizon, n_boot=ctx.profile.n_boot, probabilistic=prob)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(model=name, scope=scope, error=f"{type(e).__name__}: {e}"))
            continue
        m = a["metrics"]
        g = lambda k: m[k]["point"] if k in m else np.nan
        rows.append(dict(model=name, scope=scope, n_rows=int(len(o)), n_pos_rows=int(o["y"].sum()), prevalence=float(o["y"].mean()),
                         n_clusters_pos=a["meta"]["n_clusters_pos"], power_status=a["flags"]["power_status"], mde=a["flags"]["mde_at_n_clusters_pos"],
                         pr_auc=g("pr_auc"), pr_auc_lo=m["pr_auc"].get("lo", np.nan), pr_auc_hi=m["pr_auc"].get("hi", np.nan),
                         roc_auc=g("roc_auc"), recall_fpr1=g("recall_rows_fpr1"), precision_fpr1=g("precision_fpr1"),
                         event_recall_fpr1=g("event_recall_fpr1"), lead_median_h=g("lead_time_median_fpr1")))
    for a_, b_ in (("M2", dirv), ("M2", "M0"), ("M1", dirv), ("M2p", dirv), ("M2p", "M2")):
        if a_ not in sub or b_ not in sub:
            continue
        try:
            c = AG.compare_oof(sub[a_], sub[b_], ctx.events, horizon_h=ctx.horizon, n_boot=ctx.profile.n_boot,
                               probabilistic_a=True, probabilistic_b=(b_ in ("M1", "M2", "M2p")), reference_is_rule=b_ in ("M0", dirv))
            d = c["deltas"]["d_pr_auc"]
            cmps.append(dict(scope=scope, comparison=f"{a_}_vs_{b_}", d_pr_auc=d["point"], d_lo=d["lo"], d_hi=d["hi"], mde=c["mde"],
                             n_clusters_pos=c["n_clusters_pos"], verdict=c["verdict"], verdict_before_power=c["verdict_before_power"],
                             median_per_cluster_delta=c["median_per_cluster_delta"]))
        except Exception as e:  # noqa: BLE001
            cmps.append(dict(scope=scope, comparison=f"{a_}_vs_{b_}", error=f"{type(e).__name__}: {e}"))
    return rows, cmps


def run_cell(base, h, loader, out_root: Path, profile: S.Profile, mode: str, lean: bool = False, log=print) -> None:
    label = f"{base}_{h}h"
    cdir = out_root / label
    if (cdir / "CELL_DONE.json").is_file():
        log(f"[{label}] đã xong, bỏ qua")
        return
    t0 = time.time()
    cell, gm = loader(base, h)
    ctx = S.Ctx(base=base, horizon=h, cell=cell, group_map=gm, profile=profile)
    log(f"[{label}] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(cell.attrs['events'])} onset")
    out = stage_t1(ctx) if lean else stage_full(ctx)
    (cdir / "oof").mkdir(parents=True, exist_ok=True)
    for name, df in out.tables.items():
        df.to_csv(cdir / f"{name}.csv", index=False)
    for name, df in out.oofs.items():
        df.to_parquet(cdir / "oof" / f"{D.safe(name)}.parquet", index=False)
    rows, cmps = [], []
    for scope in ("all", "5coin"):
        r, c = score_scope(out.oofs, ctx, scope)
        rows += r; cmps += c
    pd.DataFrame(rows).assign(base=base, horizon=h).to_csv(cdir / "scope_scores.csv", index=False)
    pd.DataFrame(cmps).assign(base=base, horizon=h).to_csv(cdir / "scope_compare.csv", index=False)
    (cdir / "CELL_DONE.json").write_text(json.dumps(dict(label=LABEL, mode=mode, seconds=round(time.time() - t0, 1), n_rows=int(len(cell)),
                                                          n_pos=int(cell["y"].sum()), n_boot=profile.n_boot, lean=lean, finished_utc=datetime.now(timezone.utc).isoformat()),
                                                     indent=2), encoding="utf-8")
    log(f"[{label}] xong {time.time() - t0:.0f}s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("--horizons", default=",".join(map(str, HORIZONS)))
    ap.add_argument("--out", default=None)
    ap.add_argument("--days", type=int, default=240, help="chỉ dữ liệu giả")
    ap.add_argument("--lean", action="store_true", help="bản rút gọn (bỏ M2p, @dev, S7): chỉ để thử nhanh, KHÔNG phải mặc định")
    ap.add_argument("--quick", action="store_true", help="chỉ dữ liệu giả: ít cây, n_boot nhỏ")
    a = ap.parse_args(argv)

    h0 = M.code_hash(REPO)["tree_sha256"]
    if a.mode == "real":
        if a.quick:
            raise SystemExit("--quick không được dùng ở chế độ thật")
        D.preflight_real(REPO)
        if h0 != RUN1_CODE_HASH:
            raise SystemExit(f"Code hash {h0} khác run1 {RUN1_CODE_HASH}: dừng (không đổi mã giữa chừng).")
        loader, profile = D.real_loader(), S.Profile()
    else:
        loader = D.synthetic_loader(a.days)
        profile = S.Profile.quick_profile() if a.quick else S.Profile()
    out_root = Path(a.out) if a.out else REPO / "research" / "threshold_sensitivity" / ("out" if a.mode == "real" else "out_synthetic")
    out_root.mkdir(parents=True, exist_ok=True)
    bases = [b for b in a.bases.split(",") if b]
    hs = [int(x) for x in a.horizons.split(",") if x]
    for b in bases:
        for h in hs:
            run_cell(xy_base_name(b), h, loader, out_root, profile, a.mode, lean=a.lean)
    h1 = M.code_hash(REPO)["tree_sha256"]
    meta = dict(label=LABEL, mode=a.mode, code_hash_start=h0, code_hash_end=h1, run1_code_hash=RUN1_CODE_HASH, hash_unchanged=(h0 == h1),
                bases=bases, horizons=hs, lean=a.lean, n_boot=profile.n_boot, seed=paths.SEED, finished_utc=datetime.now(timezone.utc).isoformat())
    (out_root / "META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("XONG. code hash không đổi:", h0 == h1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
