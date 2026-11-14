# -*- coding: utf-8 -*-
"""
make_summary_threshold.py — gom kết quả độ nhạy ngưỡng thành SUMMARY.md + summary_table.csv, áp quy tắc diễn giải ĐẶT TRƯỚC
(PLAN_THRESHOLD_SENSITIVITY.md). Không chọn ô đẹp nhất; liệt kê đủ mọi ô, kể cả ô INSUFFICIENT_POWER.

--with-main  : tính thêm hàng của ô chính 1% (từ OOF run1) bằng CÙNG hàm chấm điểm để cạnh nhau (cần dữ liệu XY để lấy bảng sự kiện).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
THR = {"0.5pct": 0.5, "1pct": 1.0, "3pct": 3.0}
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5      # cùng ngưỡng INSUFFICIENT_POWER của pipeline


def thr_of(base: str) -> str:
    return base.split("_")[2]


def dir_of(base: str) -> str:
    return base.split("_")[-1]


def collect(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    S, C = [], []
    for d in sorted(out.glob("*/CELL_DONE.json")):
        cd = d.parent
        S.append(pd.read_csv(cd / "scope_scores.csv")); C.append(pd.read_csv(cd / "scope_compare.csv"))
    if not S:
        raise SystemExit(f"Không có ô nào xong trong {out}")
    return pd.concat(S, ignore_index=True), pd.concat(C, ignore_index=True)


def main_cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ô chính 1% từ OOF run1, chấm bằng đúng score_scope của script chạy."""
    from train_v2.pipeline import driver as D, stages as S
    sys.path.insert(0, str(HERE))
    import run_threshold_sensitivity as R
    ld, S_, C_ = D.real_loader(), [], []
    for base in ("R_n1_1pct_down", "R_n1_1pct_up"):
        dv = f"M0_dir_{dir_of(base)}"
        for h in (1, 6, 24):
            cell, gm = ld(base, h)
            ctx = S.Ctx(base=base, horizon=h, cell=cell, group_map=gm)
            lab = f"{base}_{h}h"
            oofs = {"M0": pd.read_parquet(RUN1 / "S1_baselines" / lab / "oof" / "M0.parquet"),
                    "M1": pd.read_parquet(RUN1 / "S1_baselines" / lab / "oof" / "M1.parquet"),
                    "M2": pd.read_parquet(RUN1 / "S1_baselines" / lab / "oof" / "M2.parquet"),
                    dv: pd.read_parquet(RUN1 / "S0_rule" / lab / "oof" / f"{dv}.parquet")}
            for scope in ("all", "5coin"):
                r, c = R.score_scope(oofs, ctx, scope)
                S_.append(pd.DataFrame(r).assign(base=base, horizon=h)); C_.append(pd.DataFrame(c).assign(base=base, horizon=h))
            print("main", lab, flush=True)
    return pd.concat(S_, ignore_index=True), pd.concat(C_, ignore_index=True)


def fmt(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def build(S: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (base, h, scope), g in S.groupby(["base", "horizon", "scope"]):
        dv = f"M0_dir_{dir_of(base)}"
        gi = g.set_index("model")
        if dv not in gi.index or "error" in gi.columns and isinstance(gi.loc[dv].get("error"), str):
            rows.append(dict(base=base, horizon=h, scope=scope, note="M0_dir không chấm được"))
            continue
        ref = gi.loc[dv]
        cm = C[(C.base == base) & (C.horizon == h) & (C.scope == scope) & (C.comparison == f"M2_vs_{dv}")]
        cm = cm.iloc[0] if len(cm) else None
        powered = bool(ref.get("n_pos_rows", 0) >= MIN_POS_ROWS and ref.get("n_clusters_pos", 0) >= MIN_POS_CLUSTERS)
        row = dict(threshold=thr_of(base), direction=dir_of(base), base=base, horizon=h, scope=scope,
                   n_pos_rows=ref.get("n_pos_rows"), n_clusters_pos=ref.get("n_clusters_pos"), prevalence=ref.get("prevalence"), powered=powered)
        for m, k in (("M0", "M0"), (dv, "M0_dir"), ("M1", "M1"), ("M2", "M2")):
            if m in gi.index and not isinstance(gi.loc[m].get("error"), str):
                row[f"{k}_pr_auc"] = gi.loc[m]["pr_auc"]; row[f"{k}_lo"] = gi.loc[m]["pr_auc_lo"]; row[f"{k}_hi"] = gi.loc[m]["pr_auc_hi"]
        if cm is not None and not isinstance(cm.get("error"), str):
            row.update(d_M2_vs_dir=cm["d_pr_auc"], d_lo=cm["d_lo"], d_hi=cm["d_hi"], mde=cm["mde"], verdict=cm["verdict"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["scope", "direction", "threshold", "horizon"]).reset_index(drop=True)


def classify(df5: pd.DataFrame) -> dict:
    """Quy tắc đặt trước (PLAN §4) trên phạm vi 5coin, các ô có đủ lực thống kê."""
    p = df5[df5["powered"] == True]  # noqa: E712
    v = p["verdict"].value_counts().to_dict() if len(p) else {}
    contributes = int(v.get("CONTRIBUTES", 0))
    neg = int(v.get("NEGATIVE", 0))
    n_pow = int(len(p))
    if n_pow == 0:
        status = "KHÔNG_ĐỦ_LỰC: không ô nào đủ ≥30 hàng dương và ≥5 cụm; không kết luận được độ nhạy"
    elif contributes == 0:
        status = "BỀN: ở mọi ô đủ lực, M2 không hơn luật M0_dir có ý nghĩa (kết luận chính không đổi khi dịch ngưỡng)"
    elif contributes == n_pow:
        status = "ĐỔI: ở mọi ô đủ lực M2 hơn luật — kết luận chính KHÔNG bền theo ngưỡng"
    else:
        status = f"HỖN HỢP: M2 hơn luật ở {contributes}/{n_pow} ô đủ lực — báo cáo từng ô, không tổng quát hóa"
    return dict(n_cells=int(len(df5)), n_powered=n_pow, verdict_counts=v, n_negative=neg, status=status)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--with-main", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    S, C = collect(out)
    if a.with_main:
        s2, c2 = main_cells()
        S, C = pd.concat([S, s2], ignore_index=True), pd.concat([C, c2], ignore_index=True)
    df = build(S, C)
    df.to_csv(out / "summary_table.csv", index=False)
    d5 = df[(df.scope == "5coin") & (df.threshold != "1pct")]
    cls = classify(d5)
    (out / "classification.json").write_text(json.dumps(cls, indent=2, ensure_ascii=False), encoding="utf-8")

    L = ["# Độ nhạy ngưỡng nhãn — kết quả", "",
         "Nhãn: THRESHOLD_SENSITIVITY (SPEC §2). Phạm vi CHÍNH = 5coin (bỏ LUSD, FRAX; artifact thành phần S8). Phạm vi `all` chỉ tham khảo.",
         "Mọi ô được liệt kê, không chọn ô đẹp nhất. `powered` = ≥30 hàng dương và ≥5 cụm dương; ô không đủ lực KHÔNG được diễn giải.", ""]
    for scope in ("5coin", "all"):
        L += [f"## Phạm vi {scope}", "",
              "| ngưỡng | hướng | h | hàng dương | cụm dương | tỷ lệ dương | PR-AUC M0_dir | PR-AUC M1 | PR-AUC M2 [CI95] | ΔM2−M0_dir [CI95] | MDE | đủ lực | kết luận |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in df[df.scope == scope].iterrows():
            L.append(f"| {r['threshold']} | {r['direction']} | {r['horizon']} | {fmt(r.get('n_pos_rows'),0)} | {fmt(r.get('n_clusters_pos'),0)} | {fmt(r.get('prevalence'),4)} | "
                     f"{fmt(r.get('M0_dir_pr_auc'))} | {fmt(r.get('M1_pr_auc'))} | {fmt(r.get('M2_pr_auc'))} [{fmt(r.get('M2_lo'))},{fmt(r.get('M2_hi'))}] | "
                     f"{fmt(r.get('d_M2_vs_dir'))} [{fmt(r.get('d_lo'))},{fmt(r.get('d_hi'))}] | {fmt(r.get('mde'))} | {'có' if r.get('powered') else 'KHÔNG'} | "
                     f"{r.get('verdict', '—') if r.get('powered') else 'INSUFFICIENT_POWER (không diễn giải)'} |")
        L.append("")
    L += ["## Phân loại theo quy tắc đặt trước (5coin, ô 0.5% và 3%)", "", f"- Số ô: {cls['n_cells']}; đủ lực: {cls['n_powered']}",
          f"- Đếm kết luận (ô đủ lực): {cls['verdict_counts']}", f"- **{cls['status']}**", "",
          "Lưu ý: 12 ô chạy song song ⇒ nếu có 1–2 ô 'CONTRIBUTES' trên nền phần lớn ô không có, đó có thể là nhiễu đa so sánh; không khẳng định.", ""]
    (out / "SUMMARY.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
