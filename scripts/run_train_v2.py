# -*- coding: utf-8 -*-
"""
run_train_v2.py — chạy TRAIN_V2 theo từng giai đoạn (SPEC r2). Mặc định chạy trên dữ liệu GIẢ.

  # thử đường ống trên dữ liệu giả (nhanh):
  python scripts/run_train_v2.py --mode synthetic --stage all --quick --horizons 24 --days 500 --run-id demo
  # dữ liệu thật (chỉ sau GOLD + manifest --env), từng giai đoạn, đọc report.md rồi mới sang giai đoạn kế:
  python scripts/run_train_v2.py --mode real --stage S0_rule --run-id run1
  python scripts/run_train_v2.py --mode real --status --run-id run1

Giai đoạn: S0_rule → S1_baselines → S2_single_source → S3_logo_ladder → S4_fusion → S5_sequence → S6_graph → S7_generalization.
Kết quả: <out>/<run-id>/<giai đoạn>/ (CSV từng ô + tổng, oof/*.parquet, report.md, STAGE_DONE.json). Chế độ thật ghi vào data/evaluation/train_v2/
(bị .gitignore). Chế độ thật KHÔNG cho rút gọn (--quick/--n-boot/--days/--horizons) và từ chối nếu thiếu GOLD, config lệch code, hay manifest lệch.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from train_v2.common import paths  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--stage", help="|".join(S.STAGES) + "|all (all chỉ cho dữ liệu giả)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--status", action="store_true", help="in trạng thái các giai đoạn của run rồi thoát")
    ap.add_argument("--cells", help="tập con ô, vd R_n1_1pct_down:24,R_n1_1pct_up:24 (STAGE_DONE chỉ ghi khi đủ 6 ô)")
    ap.add_argument("--out-root", help="thư mục gốc kết quả (mặc định theo chế độ)")
    ap.add_argument("--horizons", default="24", help="chỉ dữ liệu giả")
    ap.add_argument("--days", type=int, default=700, help="chỉ dữ liệu giả")
    ap.add_argument("--quick", action="store_true", help="chỉ dữ liệu giả: ít cây/epoch/n_boot để thử nhanh")
    ap.add_argument("--n-boot", type=int, help="chỉ dữ liệu giả")
    a = ap.parse_args(argv)

    real = a.mode == "real"
    if real and (a.quick or a.n_boot is not None or a.horizons != "24" or a.days != 700):
        raise SystemExit("Chế độ thật không cho --quick/--n-boot/--days/--horizons (SPEC §15: không rút gọn/đổi sau khi thấy kết quả).")
    default_root = REPO / "data" / "evaluation" / "train_v2" if real else REPO / "outputs" / "synth_train_v2"
    run_dir = Path(a.out_root or default_root) / a.run_id
    if a.status:
        for r in D.status(run_dir):
            print(f"{r['stage']:<20} ô xong: {r['cells_done']}  {'HOÀN THÀNH' if r['complete'] else '—'}")
        return 0
    if not a.stage:
        raise SystemExit("Thiếu --stage")
    stages = list(S.STAGES) if a.stage == "all" else [a.stage]
    if a.stage == "all" and real:
        raise SystemExit("Chế độ thật: chạy từng giai đoạn một và đọc report.md giữa các giai đoạn (--stage all chỉ cho dữ liệu giả).")
    if bad := [s for s in stages if s not in S.STAGES]:
        raise SystemExit(f"Giai đoạn không hợp lệ: {bad}")

    if real:
        pre = D.preflight_real()
        loader = D.real_loader()
        horizons = list(S.HORIZONS)
        profile = S.Profile()
        extra = dict(preflight=pre)
        print("*** CHẠY DỮ LIỆU THẬT ***  preflight OK: GOLD, config, manifest")
    else:
        horizons = [int(h) for h in a.horizons.split(",")]
        profile = S.Profile.quick_profile() if a.quick else S.Profile()
        if a.n_boot is not None:
            profile = S.Profile(n_boot=a.n_boot, tree_cfg=profile.tree_cfg, nn_cfg=profile.nn_cfg, quick=profile.quick)
        loader = D.synthetic_loader(a.days)
        extra = dict(days=a.days, horizons=horizons)
        print("*** DỮ LIỆU GIẢ — KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU ***")
    all_cells = D.parse_cells(None, S.MAIN_BASES, horizons)
    cells = D.parse_cells(a.cells, S.MAIN_BASES, horizons) if a.cells else all_cells
    D.ensure_run(run_dir, a.mode, D.run_identity(), extra)
    for st in stages:
        D.require_previous(run_dir, st)
        t0 = time.time()
        res = D.run_stage(st, run_dir, cells, loader, profile, mode=a.mode, all_cells=all_cells)
        if not res["complete"]:
            return 2
        print(f"[{st}] HOÀN THÀNH trong {time.time() - t0:.0f}s → {run_dir / st / 'report.md'}")
        if real:
            print("Đọc report.md rồi mới chạy giai đoạn kế (SPEC §15).")
    return 0


def _entry() -> int:
    try:
        return main()
    except (D.RunError, PermissionError, ValueError) as e:
        print(f"\nDỪNG (không chạy): {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(_entry())
