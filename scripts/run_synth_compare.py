# -*- coding: utf-8 -*-
"""
run_synth_compare.py — chạy M0 (luật), M1 (Logistic), M2 (LightGBM), M2′ (XGBoost) cạnh nhau trên dữ liệu GIẢ và in bảng theo SPEC §6D.

    python scripts/run_synth_compare.py                       # LOEO, 24h, bootstrap theo cụm 1000 lần
    python scripts/run_synth_compare.py --scheme walkforward  # có "cảnh báo giả/tháng"
    python scripts/run_synth_compare.py --n-boot 100 --days 700   # chạy nhanh

Ghi vào outputs/synth_compare/ (bị .gitignore): table.md, result.json, manifest.json, oof_<model>.csv.
KHÔNG đọc XY thật, KHÔNG phải kết quả nghiên cứu. Mục đích: chứng minh toàn bộ đường ống (fold -> mô hình -> θ trên validation ->
OOF -> bootstrap theo cụm -> so sánh ghép cặp -> tam giác bằng chứng) chạy trọn vẹn, để dùng nguyên cho dữ liệu thật sau khi có GOLD.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.classic.logit_model import LogisticModel  # noqa: E402
from train_v2.classic.rule_model import RuleModel, rule_factory  # noqa: E402
from train_v2.classic.xgb_model import XGBModel  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.folds import make_folds, validate_folds  # noqa: E402
from train_v2.common.make_synth_xy import make_synth_cell  # noqa: E402
from train_v2.common.runner import run_folds  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402

# D7 (duyệt 2026-11-04): M0 là baseline chính (abs); M0_dir_down là baseline phụ cho chiều down.
MODELS = [("M0", RuleModel), ("M0_dir_down", rule_factory("M0_dir_down")),
          ("M1", LogisticModel), ("M2", LGBMModel), ("M2p", XGBModel)]
BANNER = "DỮ LIỆU GIẢ — KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU"


def _f(m: dict, k: str, d: int = 3) -> str:
    if k not in m:
        return "—"
    v = m[k]
    if not np.isfinite(v["point"]):
        return "n/a"
    s = f"{v['point']:.{d}f}"
    if np.isfinite(v.get("lo", np.nan)):
        s += f" [{v['lo']:.{d}f}; {v['hi']:.{d}f}]"
    return s


def build_table(res: dict[str, dict]) -> str:
    head = ("| Model | PR-AUC [CI95 cụm] | Recall@1%FPR (hàng) | Recall@5%FPR (hàng) | Event detection @1% | Cảnh báo giả/tháng·coin @1% "
            "| Lead median (h) | p25 | p75 | Brier | ECE |\n|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for name, r in res.items():
        m = r["metrics"]
        rows.append("| " + " | ".join([
            name, _f(m, "pr_auc"), _f(m, "recall_rows_fpr1"), _f(m, "recall_rows_fpr5"), _f(m, "event_recall_fpr1"),
            _f(m, "fa_rows_per_month_coin_fpr1", 2), _f(m, "lead_time_median_fpr1", 1), _f(m, "lead_time_p25_fpr1", 1),
            _f(m, "lead_time_p75_fpr1", 1), _f(m, "brier", 4), _f(m, "ece", 4)]) + " |")
    return head + "\n" + "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=24, choices=[1, 6, 24])
    ap.add_argument("--scheme", default="loeo", choices=["loeo", "loso", "walkforward"])
    ap.add_argument("--days", type=int, default=1100)
    ap.add_argument("--n-boot", type=int, default=AG.N_BOOT)
    ap.add_argument("--out", default=str(REPO / "outputs" / "synth_compare"))
    a = ap.parse_args()

    t0 = time.time()
    cell = make_synth_cell(n_days=a.days, horizon_h=a.horizon)
    events = cell.attrs["events"]
    folds = make_folds(cell, a.scheme)
    errs = validate_folds(cell, folds)
    print(f"*** {BANNER} ***")
    print(f"[dữ liệu] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(events)} sự kiện, horizon {a.horizon}h; "
          f"[folds] {a.scheme}: {len(folds)} fold, validate_folds {'OK' if not errs else errs[:3]}")
    if errs:
        return 1

    oofs, res = {}, {}
    for name, factory in MODELS:
        t = time.time()
        oofs[name] = run_folds(cell, folds, factory)
        res[name] = AG.aggregate_oof(oofs[name], events, horizon_h=a.horizon, n_boot=a.n_boot,
                                     probabilistic=getattr(factory, "probabilistic", True))
        print(f"  {name}: OOF {len(oofs[name]):,} hàng, {time.time()-t:.1f}s")

    cmp = {}
    for cand, ref in (("M1", "M0"), ("M2", "M0"), ("M2p", "M0"), ("M2", "M1"), ("M2p", "M2"), ("M0_dir_down", "M0")):
        cmp[f"{cand}_vs_{ref}"] = AG.compare_oof(
            oofs[cand], oofs[ref], events, horizon_h=a.horizon, n_boot=a.n_boot,
            probabilistic_a=getattr(dict(MODELS)[cand], "probabilistic", True),
            probabilistic_b=getattr(dict(MODELS)[ref], "probabilistic", True), reference_is_rule=(ref == "M0"))

    table = build_table(res)
    lines = [f"# So sánh M0/M1/M2 — {BANNER}", "",
             f"scheme={a.scheme}, horizon={a.horizon}h, n_boot={a.n_boot}, seed={paths.SEED}. "
             "M0 là điểm luật (không xác suất): không có Brier/ECE; điểm giữa các fold của M1/M2 là điểm đã hiệu chỉnh theo fold.", "",
             table, "", "## So sánh ghép cặp (cùng hàng, cùng cụm bootstrap)", "",
             "| So sánh | ΔPR-AUC [CI95] | Δlead median (h) | Tam giác (a,b,c) | MDE | Kết luận | NO_LIFT_OVER_RULE |", "|---|---|---|---|---|---|---|"]
    for k, c in cmp.items():
        d = c["deltas"]
        tri = c["triangle"]
        lines.append(f"| {k} | {_f(d, 'd_pr_auc')} | {_f(d, 'd_lead_time_median_fpr1', 1)} | "
                     f"{int(tri['a_effect'])},{int(tri['b_uncertainty'])},{int(tri['c_practical'])} | {c['mde']:.3f} | "
                     f"{c['verdict']} | {c.get('NO_LIFT_OVER_RULE', '—')} |")
    fl = res["M2"]["flags"]
    lines += ["", "## Cờ trung thực", "", f"- power: {fl['power_status']} {fl['power_reasons']}",
              f"- fold INSUFFICIENT_POS: {fl['INSUFFICIENT_POS_FOLDS']}", f"- {fl['scale_note']}"]
    if a.scheme != "walkforward":
        lines.append(f"- cảnh báo giả/tháng: {fl['fa_outside_event_region_note']}")
    md = "\n".join(lines)
    print("\n" + md)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text(md, encoding="utf-8")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if hasattr(o, "to_dict") and hasattr(o, "columns"):
            return clean(o.to_dict("records"))
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o if isinstance(o, (int, str, bool, type(None))) else str(o)

    (out / "result.json").write_text(json.dumps(clean({"aggregate": {k: {x: v[x] for x in ("meta", "metrics", "per_fold", "flags")} for k, v in res.items()},
                                                       "compare": cmp}), ensure_ascii=False, indent=1), encoding="utf-8")
    import lightgbm, pandas, sklearn
    (out / "manifest.json").write_text(json.dumps(dict(
        synthetic=True, banner=BANNER, scheme=a.scheme, horizon=a.horizon, days=a.days, n_boot=a.n_boot, seed=paths.SEED,
        python=platform.python_version(), pandas=pandas.__version__, sklearn=sklearn.__version__, lightgbm=lightgbm.__version__,
        n_rows=len(cell), n_events=len(events), seconds=round(time.time() - t0, 1)), indent=1), encoding="utf-8")
    for k, o in oofs.items():
        o.to_csv(out / f"oof_{k}.csv", index=False)
    print(f"\nGhi {out} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
