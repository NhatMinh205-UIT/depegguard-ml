# -*- coding: utf-8 -*-
r"""
run_wf_false_alarms.py — HẬU KIỂM 1: "Cảnh báo giả / tháng" trên WALK-FORWARD (SPEC §7.2) cho M0, M0_dir, M2.
Lý do: S7 đã chạy walk-forward nhưng không lưu OOF và `sets.csv` không in cột này. Script chạy lại ĐÚNG logic S7
(cùng Ctx.folds("walkforward"), cùng mô hình/cột/seed/profile, n_boot=1000), giữ OOF, rồi lấy các số mà mã run1 đã tính sẵn
(`fa_rows_per_month_coin_fpr1/5`, `fa_episodes_per_month_coin_fpr1/5`, `fpr_realized_*`) và tách thêm theo coin / theo phạm vi 5coin.
θ_alert (FPR danh nghĩa ≤ 1% và ≤ 5%) do run1 chọn trên validation của từng fold; script KHÔNG đổi θ.

Cổng tái lập: PR-AUC của M0 và M2 chạy lại phải khớp `run1/S7_generalization/sets.csv` (scheme=walkforward), sai số ≤ 1e-3.
Không khớp => dừng (trừ khi --allow-unreproduced, chỉ để thử trên máy khác nền tảng; kết quả khi đó KHÔNG dùng).

Chạy (PC của run1):
  python research\post_freeze\wf_false_alarms\run_wf_false_alarms.py [--cells R_n1_1pct_down_24h,...] [--n-boot 1000]
Mặc định 6 ô như S7 (down/up × 1h/6h/24h). Resumable theo ô. Ước: ≤ 15 phút (S7 cả 3 lược đồ = 33 phút).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as C  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

OUT = HERE / "out"          # có thể đổi bằng --out-dir
KEYS = ("pr_auc", "recall_rows_fpr1", "recall_rows_fpr5", "event_recall_fpr1", "fpr_realized_fpr1", "fpr_realized_fpr5",
        "fa_rows_per_month_coin_fpr1", "fa_episodes_per_month_coin_fpr1", "fa_rows_per_month_coin_fpr5", "fa_episodes_per_month_coin_fpr5",
        "fa_per_event_fpr1")
COINS5 = ("DAI", "USDC", "USDT", "USDe", "UST")


def per_coin_burden(oof: pd.DataFrame, events: pd.DataFrame, h: int, probabilistic: bool) -> pd.DataFrame:
    """Cảnh báo giả theo coin, CÙNG định nghĩa với mã run1: hàng nền (ngoài vùng sự kiện), y = 0, có θ."""
    P = AG._Prep(oof.reset_index(drop=True), events, horizon_h=h, probabilistic=probabilistic, exclude_lusd_only_clusters=False,
                 lookback_h=AG.LOOKBACK_H, event_region_days=AG.EVENT_REGION_DAYS)
    bg = P.unit_id[P.unit] >= AG._BG
    q = P.y == 0
    rows = []
    for c in sorted(set(P.coin)):
        m = bg & q & (P.coin == c)
        for k, a, has in (("1", P.a1, P.has1), ("5", P.a5, P.has5)):
            mm = m & has
            hrs = int(mm.sum())
            months = hrs / AG.HOURS_PER_MONTH
            fa = int((mm & a).sum())
            ep = float(P._episodes(mm, a).sum())
            rows.append(dict(coin=c, nominal_fpr=f"{k}%", bg_neg_hours=hrs, months=months, fa_rows=fa, fa_episodes=ep,
                             fa_rows_per_month=(fa / months if months > 0 else np.nan), fa_episodes_per_month=(ep / months if months > 0 else np.nan)))
    d = pd.DataFrame(rows)
    out = [d]
    for name, cs in (("5coin", COINS5), ("all", tuple(sorted(set(P.coin))))):
        for nf, g in d[d.coin.isin(cs)].groupby("nominal_fpr"):
            hrs, fa, ep, mo = g.bg_neg_hours.sum(), g.fa_rows.sum(), g.fa_episodes.sum(), g.months.sum()
            out.append(pd.DataFrame([dict(coin=f"[{name}]", nominal_fpr=nf, bg_neg_hours=hrs, months=mo, fa_rows=fa, fa_episodes=ep,
                                          fa_rows_per_month=(fa / mo if mo > 0 else np.nan), fa_episodes_per_month=(ep / mo if mo > 0 else np.nan))]))
    return pd.concat(out, ignore_index=True)


def run1_wf_prauc(base: str, h: int) -> dict:
    f = C.RUN1 / "S7_generalization" / C.lab(base, h) / "sets.csv"
    d = pd.read_csv(f)
    d = d[d["scheme"] == "walkforward"]
    return {r["set"]: float(r["pr_auc"]) for _, r in d.iterrows()}


def do_cell(loader, base: str, h: int, n_boot: int, allow_unrep: bool, log=print) -> None:
    c = C.lab(base, h)
    cdir = OUT / c
    if (cdir / "CELL_DONE.json").is_file():
        log(f"[{c}] đã xong, bỏ qua"); return
    (cdir / "oof").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cell, gm = loader(base, h)
    ctx = S.Ctx(base=base, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
    reg = S.model_registry(ctx)
    dirv = f"M0_dir_{ctx.direction}"
    folds = ctx.folds("walkforward")
    log(f"[{c}] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(folds)} fold walk-forward")
    specs = {"M0": ["A_dev_signed"], dirv: ["A_dev_signed"], "M2": S.full_cols(ctx)}
    ref = run1_wf_prauc(base, h)
    summ, burden, repro = [], [], {}
    for name, cols in specs.items():
        fac, cfg = reg[name]
        res = EX.run_feature_set(cell, folds, fac, cols, events=ctx.events, horizon_h=h, n_boot=n_boot, cfg=(dict(cfg) if cfg else None))
        if res["status"] != "OK":
            raise RuntimeError(f"{c}/{name}: {res.get('reason', res['status'])}")
        oof, m = res["oof"], res["aggregate"]["metrics"]
        oof.to_parquet(cdir / "oof" / f"{name}_wf.parquet", index=False)
        pa = m["pr_auc"]["point"]
        if name in ref:                                        # S7 chỉ có M0 và M2 (M0_dir chưa từng chạy walk-forward)
            ok = abs(pa - ref[name]) <= 1e-3
            repro[name] = dict(pr_auc_new=pa, pr_auc_run1=ref[name], abs_diff=abs(pa - ref[name]), reproduced=bool(ok))
            log(f"[{c}] {name}: tái lập {'ĐẠT' if ok else 'KHÔNG ĐẠT'} (PR-AUC {pa:.6f} vs run1 {ref[name]:.6f})")
            if not ok and not allow_unrep:
                raise SystemExit(f"DỪNG: {c}/{name} không tái lập run1. Không báo số.")
        else:
            repro[name] = dict(pr_auc_new=pa, note="không có số run1 để đối chiếu (chỉ M0, M2 có trong S7)")
        row = dict(cell=c, model=name, n_pos_rows=res["aggregate"]["meta"]["n_pos_rows"], n_rows=res["aggregate"]["meta"]["n_rows"],
                   n_clusters_pos=res["aggregate"]["meta"]["n_clusters_pos"], power_status=res["aggregate"]["flags"]["power_status"])
        for k in KEYS:
            v = m.get(k, {})
            row[k], row[k + "_lo"], row[k + "_hi"] = v.get("point", np.nan), v.get("lo", np.nan), v.get("hi", np.nan)
        summ.append(row)
        b = per_coin_burden(oof, ctx.events, h, getattr(fac, "probabilistic", True))
        burden.append(b.assign(cell=c, model=name))
        # kiểm chéo: tổng theo coin (all) phải khớp số của mã run1
        tot = b[(b.coin == "[all]") & (b.nominal_fpr == "1%")]
        if len(tot) and np.isfinite(m["fa_rows_per_month_coin_fpr1"]["point"]):
            repro[name]["fa_rows_per_month_all_module"] = m["fa_rows_per_month_coin_fpr1"]["point"]
            repro[name]["fa_rows_per_month_all_recomputed"] = float(tot.fa_rows_per_month.iloc[0])
    pd.DataFrame(summ).to_csv(cdir / "wf_summary.csv", index=False)
    pd.concat(burden, ignore_index=True).to_csv(cdir / "wf_false_alarms_by_coin.csv", index=False)
    import json
    (cdir / "CELL_DONE.json").write_text(json.dumps(dict(label=C.LABEL, cell=c, seconds=round(time.time() - t0, 1), n_boot=n_boot,
                                                         repro=repro), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{c}] xong {time.time() - t0:.0f}s")


def combine() -> None:
    a = [pd.read_csv(p / "wf_summary.csv") for p in sorted(OUT.glob("R_n1_*")) if (p / "CELL_DONE.json").is_file()]
    b = [pd.read_csv(p / "wf_false_alarms_by_coin.csv") for p in sorted(OUT.glob("R_n1_*")) if (p / "CELL_DONE.json").is_file()]
    if not a:
        return
    A, B = pd.concat(a, ignore_index=True), pd.concat(b, ignore_index=True)
    A.to_csv(OUT / "wf_summary_all_cells.csv", index=False)
    B.to_csv(OUT / "wf_false_alarms_by_coin_all_cells.csv", index=False)
    B["model"] = B["model"].str.replace(r"^M0_dir_(down|up)$", "M0_dir", regex=True)
    A["model"] = A["model"].str.replace(r"^M0_dir_(down|up)$", "M0_dir", regex=True)
    lines = ["# Cảnh báo giả / tháng / coin — walk-forward (θ khóa trên validation, FPR danh nghĩa 1%)", "", C.LABEL, "",
             "Định nghĩa: hàng-giờ cảnh báo trên hàng NỀN (ngoài vùng sự kiện ±7 ngày, nhãn 0) chia cho số tháng-coin có θ (730,5 giờ/tháng). "
             "Bảng 1 đếm hàng-giờ; bảng 2 đếm ĐỢT (chuỗi giờ liên tiếp = 1 đợt); bảng 3 là FPR thực đo được (nominal = 1%). "
             "Số tháng-coin nhỏ ở LUSD/FRAX (vài chục giờ nền) nên `[all]` kém ổn định hơn `[5coin]`; kết luận chính đọc ở `[5coin]`.", ""]
    for title, col in (("1. Hàng-giờ cảnh báo giả / tháng / coin", "fa_rows_per_month"), ("2. Đợt cảnh báo giả / tháng / coin", "fa_episodes_per_month")):
        t = B[B.coin.isin(["[5coin]", "[all]"]) & (B.nominal_fpr == "1%")].pivot_table(index=["cell", "coin"], columns="model", values=col)
        lines += [f"## {title}", "", "| Ô | Phạm vi | " + " | ".join(t.columns) + " |", "|---|---|" + "---|" * len(t.columns)]
        for (c, sc), r in t.iterrows():
            lines.append(f"| {c} | {sc} | " + " | ".join(f"{v:.2f}" if np.isfinite(v) else "—" for v in r) + " |")
        lines.append("")
    t = A.pivot_table(index="cell", columns="model", values="fpr_realized_fpr1")
    lines += ["## 3. FPR thực đo được trên toàn bộ hàng nhãn 0 của walk-forward (nominal 1%; phạm vi `all`)", "", "| Ô | " + " | ".join(t.columns) + " |", "|---|" + "---|" * len(t.columns)]
    for c, r in t.iterrows():
        lines.append(f"| {c} | " + " | ".join(f"{100 * v:.2f}%" if np.isfinite(v) else "—" for v in r) + " |")
    (OUT / "BANG_RQ2_E4_CANH_BAO_GIA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells")
    ap.add_argument("--n-boot", type=int, default=AG.N_BOOT)
    ap.add_argument("--out-dir", help="thư mục kết quả (mặc định research/post_freeze/wf_false_alarms/out)")
    ap.add_argument("--allow-unreproduced", action="store_true", help="chỉ để thử trên máy khác nền tảng; KHÔNG dùng số liệu sinh ra")
    a = ap.parse_args(argv)
    global OUT
    if a.out_dir:
        OUT = Path(a.out_dir)
    C.assert_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    loader = D.real_loader()
    for base, h in C.parse_cells(a.cells, C.ALL_CELLS):
        do_cell(loader, base, h, a.n_boot, a.allow_unreproduced)
    combine()
    C.write_meta(OUT, "wf_false_alarms", n_boot=a.n_boot, cells=[C.lab(*x) for x in C.parse_cells(a.cells, C.ALL_CELLS)])
    print("XONG →", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
