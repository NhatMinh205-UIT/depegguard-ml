# -*- coding: utf-8 -*-
"""
run_synth_single_source.py — RQ1-E1 (SPEC §5A): chạy từng nguồn riêng S1…S6 và S_FULL trên dữ liệu GIẢ, theo hai cohort.

    python scripts/run_synth_single_source.py                          # M2, 24h, cohort own + common
    python scripts/run_synth_single_source.py --models M1,M2,M2p --horizons 6,24 --n-boot 100

cohort "own":    mỗi nguồn chạy trên các coin có dữ liệu của nguồn đó (SPEC §19.1: S3 không chạy cho UST, S4 chỉ USDC/USDT).
cohort "common": mọi nguồn chạy trên giao các coin đủ điều kiện => so sánh nguồn trên cùng tập coin.
Cùng fold, cùng seed, cùng mô hình cho mọi nguồn. Ghi outputs/synth_single_source/. KHÔNG đọc XY thật, KHÔNG phải kết quả nghiên cứu.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.classic.logit_model import LogisticModel  # noqa: E402
from train_v2.classic.xgb_model import XGBModel  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.common import groups as G  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.folds import make_folds, validate_folds  # noqa: E402
from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402

FACTORIES = {"M1": LogisticModel, "M2": LGBMModel, "M2p": XGBModel}
BANNER = "DỮ LIỆU GIẢ — KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU"


def _md(t: pd.DataFrame) -> str:
    cols = ["set", "status", "coins", "n_pos_rows", "n_clusters_pos", "prevalence", "pr_auc", "pr_auc_lo", "pr_auc_hi",
            "recall_fpr1", "recall_fpr5", "event_detection_fpr1", "lead_median_h", "power_status"]
    cols = [c for c in cols if c in t.columns]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)
    rows = []
    for _, r in t.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("—" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n" + "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="M2")
    ap.add_argument("--horizons", default="24")
    ap.add_argument("--cohort", default="both", choices=["own", "common", "both"])
    ap.add_argument("--days", type=int, default=900)
    ap.add_argument("--n-boot", type=int, default=AG.N_BOOT)
    ap.add_argument("--out", default=str(REPO / "outputs" / "synth_single_source"))
    a = ap.parse_args(argv)
    models = [m.strip() for m in a.models.split(",")]
    horizons = [int(h) for h in a.horizons.split(",")]
    if bad := [m for m in models if m not in FACTORIES] + [h for h in horizons if h not in (1, 6, 24)]:
        raise SystemExit(f"Giá trị không hợp lệ: {bad}")
    cohorts = ["own", "common"] if a.cohort == "both" else [a.cohort]
    gm_spec = {c: g for c, g in SYNTH_GROUP_MAP.items() if g != "N"}   # nhóm SPEC (nhiễu "N" chỉ để test, không vào S1…S6/FULL ở đây)
    sets = G.single_source_sets(gm_spec)
    print(f"*** {BANNER} ***")
    t0 = time.time()
    all_rows, md = [], [f"# Đơn nguồn S1…S6 / S_FULL — {BANNER}", "", f"models={models}, horizons={horizons}, n_boot={a.n_boot}, seed={paths.SEED}", ""]
    for h in horizons:
        cell = make_synth_cell(n_days=a.days, horizon_h=h)
        folds = make_folds(cell, "loeo")
        errs = validate_folds(cell, folds)
        if errs:
            print("validate_folds lỗi:", errs[:3]); return 1
        events = cell.attrs["events"]
        common = G.common_coins(cell, gm_spec)
        print(f"[{h}h] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(folds)} fold; cohort chung = {common}")
        for mname in models:
            for ch in cohorts:
                res = {}
                for sname, cols in sets.items():
                    coins = G.eligible_coins(cell, cols) if ch == "own" else common
                    if ch == "own" and sname == "S_FULL":
                        coins = sorted(cell["coin"].unique())
                    res[sname] = EX.run_feature_set(cell, folds, FACTORIES[mname], cols, events=events, horizon_h=h,
                                                    n_boot=a.n_boot, coins=coins)
                t = EX.results_table(res).assign(model=mname, horizon=h, cohort=ch)
                all_rows.append(t)
                md += [f"## {mname} · {h}h · cohort {ch}", "", _md(t), ""]
                print(f"  {mname} {ch}: " + ", ".join(f"{r['set']}={r.get('pr_auc', float('nan')):.3f}" if r["status"] == "OK" else f"{r['set']}={r['status']}"
                                                      for _, r in t.iterrows()))
    df = pd.concat(all_rows, ignore_index=True)
    ok = df[df["status"] == "OK"]
    if len(horizons) > 1:
        for (m, c), g in ok.groupby(["model", "cohort"]):
            md += [f"## Heatmap PR-AUC nguồn × horizon · {m} · {c}", "", g.pivot(index="set", columns="horizon", values="pr_auc").round(3).to_markdown(), ""]
    md += ["## Lưu ý", "", "- Nguồn thiếu ở một coin (0% hàng có dữ liệu) bị loại khỏi cohort `own` của nguồn đó; không điền 0.",
           "- Cohort `common` là giao các coin đủ điều kiện của mọi nguồn: so sánh giữa nguồn chỉ công bằng trên cohort này.",
           "- S6/L6−L5 thật còn cần lọc `E_news_coverage_status = OK` (chưa có trong loader).",
           f"- {AG.SCALE_NOTE}"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "single_source_table.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    (out / "single_source.md").write_text("\n".join(md), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(dict(synthetic=True, banner=BANNER, models=models, horizons=horizons, cohorts=cohorts,
                                                      n_boot=a.n_boot, days=a.days, seed=paths.SEED, seconds=round(time.time() - t0, 1)), indent=1), encoding="utf-8")
    print(f"\nGhi {out} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
