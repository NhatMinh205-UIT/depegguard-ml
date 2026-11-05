# -*- coding: utf-8 -*-
"""
run_synth_nn.py — chạy M3a/M3b (chuỗi) và M5a/M5b/M5x (đồ thị) cạnh M1/M2 trên dữ liệu GIẢ qua cùng LOEO/runner.

    python scripts/run_synth_nn.py [--models M1,M2,M3a,M3b,M5x,M5a,M5b] [--days 600] [--horizon 24] [--epochs 6]

Ghi outputs/synth_nn/{summary.csv, report.md, gat_attention.csv, manifest.json}. CHỈ để kiểm đường ống: dữ liệu giả, KHÔNG phải kết quả nghiên cứu,
KHÔNG đọc XY thật. Siêu tham số mặc định (epoch chỉ rút gọn để chạy nhanh trên CPU; bản thật dùng DEFAULT_CFG đã đóng băng).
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
from sklearn.metrics import average_precision_score  # noqa: E402

from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.classic.logit_model import LogisticModel  # noqa: E402
from train_v2.common.folds import make_folds, validate_folds  # noqa: E402
from train_v2.common.make_synth_xy import make_synth_cell  # noqa: E402
from train_v2.common.runner import feature_columns, run_folds  # noqa: E402
from train_v2.graph import GATModel, GraphSAGEModel, PerCoinXGBModel  # noqa: E402
from train_v2.seq import LSTMModel, TCNModel  # noqa: E402

BANNER = "DỮ LIỆU GIẢ — KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU"
FACT = {"M1": LogisticModel, "M2": LGBMModel, "M3a": TCNModel, "M3b": LSTMModel, "M5x": PerCoinXGBModel, "M5a": GraphSAGEModel, "M5b": GATModel}
NN = {"M3a", "M3b", "M5a", "M5b"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="M1,M2,M3a,M3b,M5x,M5a,M5b")
    ap.add_argument("--days", type=int, default=600)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", default=str(REPO / "outputs" / "synth_nn"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cell = make_synth_cell(n_days=a.days, horizon_h=a.horizon)
    folds = make_folds(cell, "loeo")
    assert validate_folds(cell, folds) == []
    rows, att = [], None
    for name in a.models.split(","):
        cfg = dict(epochs=a.epochs, device="cpu", num_threads=2) if name in NN else ({"n_estimators": 100} if name == "M2" else {})
        t0 = time.time()
        oof = run_folds(cell, folds, FACT[name], cfg)
        sh = run_folds(cell, folds, FACT[name], cfg, permute_train_labels=True)
        ap_real = average_precision_score(oof["y"], oof["score"])
        ap_sh = average_precision_score(sh["y"], sh["score"])
        rows.append(dict(model=name, n_rows=len(oof), prevalence=float(oof["y"].mean()), pr_auc=ap_real, pr_auc_shuffled_labels=ap_sh,
                         lift_vs_prevalence=ap_real / float(oof["y"].mean()), seconds=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    if "M5b" in a.models.split(","):
        f = max(folds, key=lambda f: len(f.train_idx)); feats = feature_columns(cell)
        ctx = dict(X=cell[feats], coin=cell["coin"].to_numpy(), event_ts=cell["event_ts"], train_pos=np.asarray(f.train_idx))
        m = GATModel(0).fit(cell.iloc[f.train_idx][feats], cell["y"].to_numpy()[f.train_idx], None, None,
                            dict(epochs=a.epochs, device="cpu", num_threads=2, __context=ctx))
        m.mean_attention(cell.iloc[f.test_idx][feats]).to_csv(out / "gat_attention.csv", index=False)
    lines = [f"# Chạy M3/M5 trên dữ liệu giả — {BANNER}", "", f"Ô: horizon {a.horizon}h, {a.days} ngày, LOEO, epoch NN = {a.epochs} (rút gọn để chạy CPU).", "",
             "| mô hình | PR-AUC | PR-AUC nhãn xáo trộn | prevalence | lift | giây |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.model} | {r.pr_auc:.3f} | {r.pr_auc_shuffled_labels:.3f} | {r.prevalence:.4f} | {r.lift_vs_prevalence:.1f}× | {r.seconds} |" for r in summ.itertuples()]
    lines += ["", "Ý nghĩa: kiểm đường ống chạy đúng (điểm thật > prevalence, nhãn xáo trộn tụt). Không dùng để so sánh mô hình hay rút kết luận."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(dict(synthetic_only=True, banner=BANNER, args=vars(a)), indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
