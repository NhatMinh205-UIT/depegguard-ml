# -*- coding: utf-8 -*-
r"""
run_attention_m5b.py (v2) — R4 (PLAN_ATTENTION_M5B.md): attention của GAT M5b quanh Terra (loeo_c24) và SVB (loeo_c26). Post-hoc, mô tả.
Chạy trên PC của run1: python research\s6_attention\run_attention_m5b.py

v2 (11/11 tối): v1 tự lặp vòng huấn luyện từng fold, cổng tái lập báo spearman 0,53 (KHÔNG ĐẠT, dừng đúng thiết kế).
v2 gọi ĐÚNG đường ống đã tái lập 0,0 ở R1 (EX.run_feature_set, mọi fold, seed gốc), chỉ bọc factory để giữ lại các mô hình đã train,
rồi đối chiếu OOF đã hiệu chỉnh với OOF run1 (so từng hàng) trước khi đọc attention. Không đạt cổng thì dừng.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from train_v2.common import paths  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.common.groups import restrict_folds, select_columns  # noqa: E402
from train_v2.common.runner import feature_columns  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
SMOKE = "--smoke" in sys.argv      # CHỈ để thử đường ống ở máy khác run1: bỏ cổng tái lập, ghi vào out_smoke_NOT_FOR_USE
OUT = Path(__file__).resolve().parent / ("out_smoke_NOT_FOR_USE" if SMOKE else "out")
RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
BASE, H = "R_n1_1pct_down", 24
TARGETS = {"loeo_c24": ("Terra", pd.Timestamp("2022-05-09 14:00", tz="UTC")),
           "loeo_c26": ("SVB", pd.Timestamp("2023-03-11 01:00", tz="UTC"))}
WIN_H, MIN_DIFF = 72, 0.05
TOL = 1e-9                         # sai số tối đa cho phép của điểm đã hiệu chỉnh so với run1 (R1 đạt 0,0)


class Capture:
    """Bọc factory: gọi y hệt nhưng giữ lại từng mô hình (khóa = seed thật = SEED + k). Không đổi hành vi huấn luyện."""
    def __init__(self, fac):
        self.fac, self.made = fac, {}
        self.probabilistic = getattr(fac, "probabilistic", True)

    def __call__(self, seed):
        m = self.fac(seed)
        self.made[int(seed)] = m
        return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ident = D.run_identity()
    if ident["code_tree_sha256"] != RUN1_CODE_HASH:
        raise SystemExit(f"Mã train_v2 đã đổi so với run1 ({ident['code_tree_sha256']}) — dừng.")
    cell, gm = D.real_loader()(BASE, H)
    ctx = S.Ctx(base=BASE, horizon=H, cell=cell, group_map=gm, profile=S.Profile())
    fac, cfg = S.model_registry(ctx)["M5b"]
    cap = Capture(fac)
    print("Huấn luyện lại M5b ở mọi fold theo đúng đường ống R1 (khoảng vài phút)...", flush=True)
    res = EX.run_feature_set(ctx.cell, ctx.folds(), cap, S.full_cols(ctx), events=ctx.events, horizon_h=ctx.horizon, n_boot=20,
                             cfg=(dict(cfg) if cfg else None), seed=paths.SEED)
    if res["status"] != "OK":
        raise SystemExit(f"M5b không chạy được: {res.get('reason', res['status'])}")
    new = res["oof"]
    run1 = pd.read_parquet(RUN1 / "S6_graph" / f"{BASE}_{H}h" / "oof" / "M5b.parquet")

    # ---- cổng tái lập: toàn bộ OOF đã hiệu chỉnh, so từng hàng với run1 ----
    m = new.merge(run1, on=["fold_id", "row"], how="outer", suffixes=("_new", "_run1"), indicator=True)
    n_both = int((m["_merge"] == "both").sum())
    d = (m.loc[m["_merge"] == "both", "score_new"] - m.loc[m["_merge"] == "both", "score_run1"]).abs()
    max_abs = float(d.max()) if len(d) else float("nan")
    rep = []
    for fid, g in m[m["_merge"] == "both"].groupby("fold_id"):
        rho = float(g["score_new"].rank().corr(g["score_run1"].rank())) if len(g) > 2 else float("nan")
        rep.append(dict(fold=fid, n=len(g), max_abs_diff=float((g["score_new"] - g["score_run1"]).abs().max()), spearman=rho))
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / "repro_by_fold.csv", index=False)
    only = int((m["_merge"] != "both").sum())
    ok = bool(only == 0 and n_both == len(run1) and max_abs <= TOL)
    print(f"Tái lập: {n_both:,} hàng khớp, {only} hàng lệch khóa, max|Δscore| = {max_abs:.3e}  -> {'ĐẠT' if ok else 'KHÔNG ĐẠT'}", flush=True)
    for fid in TARGETS:
        r = rep[rep["fold"] == fid]
        if len(r): print("  ", r.iloc[0].to_dict(), flush=True)
    pd.DataFrame([dict(n_both=n_both, n_only=only, max_abs_diff=max_abs, tol=TOL, ok=ok)]).to_csv(OUT / "repro.csv", index=False)
    if not ok and not SMOKE:
        raise SystemExit("KIỂM TÁI LẬP KHÔNG ĐẠT — dừng, không báo cáo (PLAN R4). Gửi nguyên log này cho Claude.")

    # ---- attention: chỉ ở hai fold mục tiêu, dùng mô hình đã train trong lượt trên ----
    sub = select_columns(ctx.cell, S.full_cols(ctx))
    feats = feature_columns(sub)
    fl = restrict_folds(ctx.cell, ctx.folds(), ctx.cell["coin"].isin(sorted(ctx.cell["coin"].unique())).to_numpy())
    rows = []
    for k, f in enumerate(fl):                      # k = vị trí fold, đúng như run_folds (seed + k)
        if f.fold_id not in TARGETS: continue
        name, t_on = TARGETS[f.fold_id]
        mdl = cap.made.get(int(paths.SEED + k))
        if mdl is None:
            raise SystemExit(f"Không có mô hình cho fold {f.fold_id} (k={k}): fold bị bỏ qua khi train.")
        t = sub.iloc[f.test_idx]
        dt = ((t["event_ts"] - t_on) / pd.Timedelta(hours=1)).abs().to_numpy()
        ev_ix, q_ix = t.index[dt <= WIN_H], t.index[dt > WIN_H]
        a_ev = mdl.mean_attention(sub.loc[ev_ix, feats]).rename(columns={"alpha": "alpha_event"})
        a_q = mdl.mean_attention(sub.loc[q_ix, feats]).rename(columns={"alpha": "alpha_quiet"})
        a = a_ev.merge(a_q, on=["dst", "src"], how="outer")
        a["diff"] = a["alpha_event"] - a["alpha_quiet"]
        a.insert(0, "event", name); a.insert(1, "fold", f.fold_id)
        a["n_event_rows"], a["n_quiet_rows"] = len(ev_ix), len(q_ix)
        a["off_diag"] = a["dst"] != a["src"]
        rows.append(a)
    if len(rows) != len(TARGETS):
        raise SystemExit("Thiếu fold mục tiêu (Terra/SVB) — dừng.")
    A = pd.concat(rows, ignore_index=True)
    A.to_csv(OUT / "attention.csv", index=False)
    pd.set_option("display.width", 220)
    print(A[A["off_diag"]].round(3).to_string(index=False))
    off = A[A["off_diag"]]
    cons = off.groupby(["dst", "src"])["diff"].agg(["min", "max", "count"])
    print("\nCạnh có đủ hai sự kiện, hiệu alpha (sự kiện − nền):"); print(cons[cons["count"] == 2].round(3).to_string())
    print(f"\nQuy tắc: cùng tăng ≥ {MIN_DIFF} ở cả hai sự kiện mới đáng ghi; còn lại = không nhất quán.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
