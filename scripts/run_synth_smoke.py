# -*- coding: utf-8 -*-
"""
run_synth_smoke.py — chạy THẬT toàn bộ đường ống (load -> folds -> LightGBM -> hiệu chỉnh -> θ -> OOF) trên dữ liệu GIẢ.

    python scripts/run_synth_smoke.py                 # horizon 24h, LOEO
    python scripts/run_synth_smoke.py --horizon 6 --scheme walkforward

Mục đích: chứng minh code chạy được và có kiểm chứng tự thân (tín hiệu thật -> PR-AUC >> tỷ lệ dương; nhãn xáo trộn -> tụt
về ngẫu nhiên). KHÔNG đọc XY thật, không phải kết quả nghiên cứu.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.common.folds import make_folds, summarize_folds, validate_folds  # noqa: E402
from train_v2.common.make_synth_xy import make_synth_cell  # noqa: E402
from train_v2.common.runner import run_folds, summarize_oof  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=24, choices=[1, 6, 24])
    ap.add_argument("--scheme", default="loeo", choices=["loeo", "loso", "walkforward"])
    ap.add_argument("--days", type=int, default=1100)
    a = ap.parse_args()

    cell = make_synth_cell(n_days=a.days, horizon_h=a.horizon)
    print(f"[dữ liệu GIẢ] {len(cell):,} hàng, {int(cell['y'].sum())} hàng dương, {len(cell.attrs['events'])} sự kiện, horizon {a.horizon}h")
    folds = make_folds(cell, a.scheme)
    errs = validate_folds(cell, folds)
    print(f"[folds] {a.scheme}: {len(folds)} fold, validate_folds -> {'OK' if not errs else errs[:3]}")
    if errs:
        return 1

    t0 = time.time()
    oof = run_folds(cell, folds, LGBMModel)
    r = summarize_oof(oof)
    print(f"\n[LightGBM, tín hiệu thật]  ({time.time()-t0:.1f}s)")
    for k, v in r.items():
        print(f"  {k:26s} {v if not isinstance(v, float) else round(v, 4)}")

    oof0 = run_folds(cell, folds, LGBMModel, permute_train_labels=True)
    r0 = summarize_oof(oof0)
    print(f"\n[đối chứng: xáo trộn nhãn train]  PR-AUC/tỷ lệ dương = {r0['pr_auc_over_prevalence']:.2f}  (kỳ vọng ~1)")
    ok = r["pr_auc_over_prevalence"] > 3 * r0["pr_auc_over_prevalence"]
    print("\nKIỂM TỰ THÂN:", "PASS (tín hiệu thật >> nhãn xáo trộn)" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
