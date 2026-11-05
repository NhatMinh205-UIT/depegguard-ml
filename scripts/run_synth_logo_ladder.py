# -*- coding: utf-8 -*-
"""
run_synth_logo_ladder.py — RQ1-E2 (bỏ-một-nhóm, LOGO) và RQ1-E3 (bậc cộng dồn L1…L6) trên dữ liệu GIẢ.

    python scripts/run_synth_logo_ladder.py                                  # M2, 24h, cohort all + common, LOGO + ladder
    python scripts/run_synth_logo_ladder.py --models M1,M2,M4a --horizons 6,24 --n-boot 100 --mode ladder

Cùng fold, cùng seed, cùng mô hình cho mọi tập cột. L6−L5 và FULL vs FULL_MINUS_E_news chỉ chạy trên hàng E_news_coverage_status=OK.
Ghi outputs/synth_logo_ladder/. KHÔNG đọc XY thật, KHÔNG phải kết quả nghiên cứu.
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
from train_v2.classic.rule_model import RuleModel  # noqa: E402
from train_v2.classic.xgb_model import XGBModel  # noqa: E402
from train_v2.common import ablation as AB  # noqa: E402
from train_v2.common import groups as G  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.folds import make_folds, validate_folds  # noqa: E402
from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell  # noqa: E402
from train_v2.fusion import early_fusion_factory, late_fusion_factory  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402

BANNER = "DỮ LIỆU GIẢ — KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU"


def factories(gm_spec: dict) -> dict:
    return {"M1": LogisticModel, "M2": LGBMModel, "M2p": XGBModel,
            "M4a": early_fusion_factory(gm_spec), "M4b": late_fusion_factory(gm_spec)}


def _num(v, d=3):
    return "—" if (v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))) else (f"{v:.{d}f}" if isinstance(v, (float, np.floating)) else str(v))


def _md(t: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if c in t.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(_num(r[c]) for c in cols) + " |" for _, r in t.iterrows()]
    return "\n".join(rows)


SET_COLS = ["set", "status", "coins", "n_pos_rows", "n_clusters_pos", "pr_auc", "pr_auc_lo", "pr_auc_hi", "recall_fpr1", "event_detection_fpr1", "lead_median_h", "power_status"]
CMP_COLS = ["comparison", "status", "d_pr_auc", "d_pr_lo", "d_pr_hi", "d_lead_h", "tri_a", "tri_b", "tri_c", "mde", "n_clusters_pos", "verdict", "NO_LIFT_OVER_RULE", "note"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="M2")
    ap.add_argument("--horizons", default="24")
    ap.add_argument("--mode", default="both", choices=["logo", "ladder", "both"])
    ap.add_argument("--cohort", default="both", choices=["all", "common", "both"])
    ap.add_argument("--days", type=int, default=900)
    ap.add_argument("--n-boot", type=int, default=AG.N_BOOT)
    ap.add_argument("--out", default=str(REPO / "outputs" / "synth_logo_ladder"))
    a = ap.parse_args(argv)
    gm_spec = {c: g for c, g in SYNTH_GROUP_MAP.items() if g != "N"}   # nhiễu "N" chỉ để test, không vào FULL/ladder
    F = factories(gm_spec)
    models = [m.strip() for m in a.models.split(",")]
    horizons = [int(h) for h in a.horizons.split(",")]
    if bad := [m for m in models if m not in F] + [h for h in horizons if h not in (1, 6, 24)]:
        raise SystemExit(f"Giá trị không hợp lệ: {bad}")
    cohorts = ["all", "common"] if a.cohort == "both" else [a.cohort]
    print(f"*** {BANNER} ***")
    t0 = time.time()
    md = [f"# LOGO + Ladder — {BANNER}", "", f"models={models}, horizons={horizons}, mode={a.mode}, n_boot={a.n_boot}, seed={paths.SEED}", ""]
    sets_all, cmp_all = [], []
    for h in horizons:
        cell = make_synth_cell(n_days=a.days, horizon_h=h)
        folds = make_folds(cell, "loeo")
        if errs := validate_folds(cell, folds):
            print("validate_folds lỗi:", errs[:3]); return 1
        events = cell.attrs["events"]
        common = G.common_coins(cell, gm_spec)
        ok_frac = float(AB.news_ok_mask(cell).mean())
        print(f"[{h}h] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(folds)} fold; cohort chung = {common}; hàng tin OK = {ok_frac:.1%}")
        for m in models:
            for ch in cohorts:
                coins = None if ch == "all" else common
                runs = {}
                if a.mode in ("logo", "both"):
                    runs["logo"] = AB.run_logo(cell, folds, F[m], gm_spec, events=events, horizon_h=h, n_boot=a.n_boot, coins=coins)
                if a.mode in ("ladder", "both"):
                    runs["ladder"] = AB.run_ladder(cell, folds, F[m], gm_spec, events=events, horizon_h=h, n_boot=a.n_boot, coins=coins,
                                                   rule_factory_l0=RuleModel)
                for kind, run in runs.items():
                    st, ct = AB.sets_table(run), AB.comparison_table(run["comparisons"])
                    tag = dict(model=m, horizon=h, cohort=ch, kind=kind)
                    sets_all.append(st.assign(**tag)); cmp_all.append(ct.assign(**tag))
                    md += [f"## {kind.upper()} · {m} · {h}h · cohort {ch}", "", "### Tập cột", "", _md(st, SET_COLS), "",
                           "### So sánh ghép cặp (A = nhiều nhóm hơn; ΔPR-AUC > 0 = nhóm thêm vào đóng góp)", "", _md(ct, CMP_COLS), ""]
                    print(f"  {kind} {m} {ch}: " + ", ".join(f"{r['comparison']}={r['verdict']}" if r["status"] == "OK" else f"{r['comparison']}=BLOCKED"
                                                          for _, r in ct.iterrows()))
    md += ["## Lưu ý", "",
           "- L6−L5 và FULL vs FULL_MINUS_E_news chạy trên hàng `E_news_coverage_status=OK` (tập `@OK`); `L6` trên mọi hàng chỉ để tham chiếu.",
           "- Kết luận về đóng góp chỉ rút ra từ cohort `common`; `all` để xem độ nhạy (D10).",
           "- Verdict `INSUFFICIENT_POWER`: |ΔPR-AUC| < MDE theo số cụm dương (SPEC §8) — không được nói 'A tốt hơn B'.",
           f"- {AG.SCALE_NOTE}"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pd.concat(sets_all, ignore_index=True).to_csv(out / "sets_table.csv", index=False)
    pd.concat(cmp_all, ignore_index=True).to_csv(out / "comparisons_table.csv", index=False)
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(dict(synthetic=True, banner=BANNER, models=models, horizons=horizons, mode=a.mode, cohorts=cohorts,
                                                      n_boot=a.n_boot, days=a.days, seed=paths.SEED, seconds=round(time.time() - t0, 1)), indent=1), encoding="utf-8")
    print(f"\nGhi {out} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
