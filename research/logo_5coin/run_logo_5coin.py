# -*- coding: utf-8 -*-
r"""
run_logo_5coin.py — bỏ-một-nhóm (LOGO) chấm trên phạm vi 5coin (post-hoc). Xem PLAN_LOGO_5COIN.md (quy tắc viết TRƯỚC khi thấy số).

Huấn luyện y như run1 (mọi coin, M2, LOEO from2021, cùng seed); lưu OOF từng tập cột; chấm điểm trên `all` và `5coin` (bỏ LUSD, FRAX).
Dùng lại ĐÚNG hàm của run1 (select_columns, restrict_folds, run_folds, aggregate_oof, compare_oof, news_ok_mask).
Mã nằm ngoài train_v2/ và scripts/ => không đổi code hash của run1.

Cách chạy (thật):   python research\logo_5coin\run_logo_5coin.py --mode real
Thử nhanh (giả):    python research/logo_5coin/run_logo_5coin.py --mode synthetic --quick --cells R_n1_1pct_down:6 --days 120
Tóm tắt:            python research\logo_5coin\run_logo_5coin.py --mode real --summary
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

from train_v2.common import groups as G  # noqa: E402
from train_v2.common import manifest as M  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.ablation import news_ok_mask  # noqa: E402
from train_v2.common.runner import run_folds  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

LABEL = "LOGO_5COIN — post-hoc, kiểm lại kết luận nhóm nguồn của S3 trên phạm vi 5coin; không dùng chọn lại mô hình (SPEC §15)"
RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
EXCL_5COIN = ("LUSD", "FRAX")
CELLS = [("R_n1_0.5pct_down", 24), ("R_n1_0.5pct_down", 6), ("R_n1_0.5pct_up", 24), ("R_n1_0.5pct_up", 6),
         ("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6)]
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5      # "đủ lực" theo PLAN §4
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
THR = REPO / "research" / "threshold_sensitivity" / "out"


def label_of(base: str, h: int) -> str:
    return f"{base}_{h}h"


def fit_oof(ctx: S.Ctx, folds: list, cols: list, row_mask=None) -> pd.DataFrame | None:
    """Giống EX.run_feature_set (coins=None) nhưng KHÔNG chấm điểm: select_columns -> restrict_folds -> run_folds."""
    fac, cfg = S.model_registry(ctx)["M2"]
    sub = G.select_columns(ctx.cell, cols)
    keep = np.ones(len(ctx.cell), dtype=bool) if row_mask is None else np.asarray(row_mask, dtype=bool)
    fl = G.restrict_folds(ctx.cell, folds, keep)
    if not fl:
        return None
    try:
        return run_folds(sub, fl, fac, (dict(cfg) if cfg else None), seed=paths.SEED)
    except RuntimeError:
        return None


def restrict_scope(o: pd.DataFrame, scope: str) -> pd.DataFrame:
    return o if scope == "all" else o[~o["coin"].isin(EXCL_5COIN)].reset_index(drop=True)


def score_scope(oofs: dict, ctx: S.Ctx, scope: str, n_boot: int) -> tuple[list[dict], list[dict]]:
    rows, cmps = [], []
    sub = {k: restrict_scope(v, scope) for k, v in oofs.items() if v is not None}
    for name, o in sub.items():
        if len(o) == 0 or int(o["y"].sum()) == 0:
            rows.append(dict(set=name, scope=scope, error="không có hàng dương"))
            continue
        try:
            a = AG.aggregate_oof(o, ctx.events, horizon_h=ctx.horizon, n_boot=n_boot, probabilistic=True)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(set=name, scope=scope, error=f"{type(e).__name__}: {e}"))
            continue
        m = a["metrics"]
        rows.append(dict(set=name, scope=scope, n_rows=int(len(o)), n_pos_rows=int(o["y"].sum()), n_clusters_pos=a["meta"]["n_clusters_pos"],
                         power_status=a["flags"]["power_status"], pr_auc=m["pr_auc"]["point"], pr_auc_lo=m["pr_auc"].get("lo", np.nan),
                         pr_auc_hi=m["pr_auc"].get("hi", np.nan), recall_fpr1=m["recall_rows_fpr1"]["point"] if "recall_rows_fpr1" in m else np.nan,
                         lead_median_h=m["lead_time_median_fpr1"]["point"] if "lead_time_median_fpr1" in m else np.nan))
    pairs = [(f"FULL", f"FULL_MINUS_{g}") for g in G.GROUPS if f"FULL_MINUS_{g}" in sub and g != "E_news"]
    if "FULL@OK" in sub and "FULL_MINUS_E_news@OK" in sub:
        pairs.append(("FULL@OK", "FULL_MINUS_E_news@OK"))
    for a_, b_ in pairs:
        if a_ not in sub or b_ not in sub:
            continue
        o = sub[a_]
        n_pos = int(o["y"].sum())
        base = dict(scope=scope, comparison=f"{a_}_vs_{b_}", group=b_.replace("FULL_MINUS_", "").replace("@OK", ""), n_pos_rows=n_pos)
        if n_pos == 0:
            cmps.append({**base, "error": "không có hàng dương"})
            continue
        try:
            c = AG.compare_oof(sub[a_], sub[b_], ctx.events, horizon_h=ctx.horizon, n_boot=n_boot, probabilistic_a=True, probabilistic_b=True)
            d = c["deltas"]["d_pr_auc"]
            powered = bool(n_pos >= MIN_POS_ROWS and c["n_clusters_pos"] >= MIN_POS_CLUSTERS)
            cmps.append({**base, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": c["mde"], "n_clusters_pos": c["n_clusters_pos"],
                         "powered": powered, "verdict": c["verdict"], "verdict_before_power": c["verdict_before_power"],
                         "median_per_cluster_delta": c["median_per_cluster_delta"]})
        except Exception as e:  # noqa: BLE001
            cmps.append({**base, "error": f"{type(e).__name__}: {e}"})
    return rows, cmps


def repro_check(base: str, h: int, full_oof: pd.DataFrame | None, mode: str = "real") -> dict:
    """(a) FULL huấn luyện lại phải trùng OOF M2 đã lưu (theo fold_id,row)."""
    if mode != "real":
        return dict(checked=False, reason="chế độ giả: không có OOF thật để so")
    lab = label_of(base, h)
    cands = [RUN1 / "S1_baselines" / lab / "oof" / "M2.parquet", THR / lab / "oof" / "M2.parquet"]
    ref = next((p for p in cands if p.is_file()), None)
    if ref is None or full_oof is None:
        return dict(checked=False, reason="không có OOF M2 tham chiếu" if ref is None else "FULL không chạy được")
    r = pd.read_parquet(ref)
    k = lambda d: d["fold_id"].astype(str) + "|" + d["row"].astype(str)
    a, b = full_oof.assign(_k=k(full_oof)).set_index("_k"), r.assign(_k=k(r)).set_index("_k")
    same_rows = set(a.index) == set(b.index)
    if not same_rows:
        return dict(checked=True, ref=str(ref.relative_to(REPO)), same_rows=False, n_new=len(a), n_ref=len(b), passed=False)
    b = b.loc[a.index]
    dmax = float(np.nanmax(np.abs(a["score"].to_numpy(float) - b["score"].to_numpy(float))))
    dth = float(np.nanmax(np.abs(a["theta"].to_numpy(float) - b["theta"].to_numpy(float))))
    return dict(checked=True, ref=str(ref.relative_to(REPO)), same_rows=True, max_abs_score_diff=dmax, max_abs_theta_diff=dth, passed=bool(dmax <= 1e-6))


def run_cell(base: str, h: int, loader, out_root: Path, profile: S.Profile, mode: str, log=print) -> None:
    lab = label_of(base, h)
    cdir = out_root / lab
    if (cdir / "CELL_DONE.json").is_file():
        log(f"[{lab}] đã xong, bỏ qua")
        return
    t0 = time.time()
    cell, gm = loader(base, h)
    ctx = S.Ctx(base=base, horizon=h, cell=cell, group_map=gm, profile=profile)
    log(f"[{lab}] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(cell.attrs['events'])} onset")
    folds = ctx.folds("loeo", "from2021")
    sets = G.logo_sets(gm)
    (cdir / "oof").mkdir(parents=True, exist_ok=True)

    def get(name: str, cols: list, mask=None):
        p = cdir / "oof" / f"{D.safe(name)}.parquet"
        if p.is_file():
            log(f"  {name}: dùng OOF đã có")
            return pd.read_parquet(p)
        t1 = time.time()
        o = fit_oof(ctx, folds, cols, mask)
        if o is not None:
            o.to_parquet(p, index=False)
        log(f"  {name}: {'xong' if o is not None else 'BLOCKED'} {time.time() - t1:.0f}s")
        return o

    oofs = {name: get(name, cols) for name, cols in sets.items()}
    if "FULL_MINUS_E_news" in sets:
        m = news_ok_mask(cell)
        log(f"  hàng tin OK: {int(m.sum()):,}/{len(m):,}")
        for s in ("FULL", "FULL_MINUS_E_news"):
            oofs[s + "@OK"] = get(s + "@OK", sets[s], m)
    oofs = {k: v for k, v in oofs.items() if v is not None}

    rep = repro_check(base, h, oofs.get("FULL"), mode)
    log(f"  tái lập OOF FULL vs M2 đã lưu: {rep}")
    rows, cmps = [], []
    for scope in ("all", "5coin"):
        r, c = score_scope(oofs, ctx, scope, profile.n_boot)
        rows += r
        cmps += c
    # số hàng dương theo coin trên FULL (mô tả)
    pos_by_coin = oofs["FULL"].groupby("coin")["y"].agg(["size", "sum"]).rename(columns={"size": "n_rows", "sum": "n_pos"}).reset_index()
    pos_by_coin.to_csv(cdir / "pos_by_coin.csv", index=False)
    pd.DataFrame(rows).assign(base=base, horizon=h).to_csv(cdir / "set_scores.csv", index=False)
    pd.DataFrame(cmps).assign(base=base, horizon=h).to_csv(cdir / "compare.csv", index=False)
    (cdir / "CELL_DONE.json").write_text(json.dumps(dict(label=LABEL, mode=mode, seconds=round(time.time() - t0, 1), n_rows=int(len(cell)),
                                                          n_pos=int(cell["y"].sum()), n_boot=profile.n_boot, repro=rep,
                                                          finished_utc=datetime.now(timezone.utc).isoformat()), indent=2, default=str), encoding="utf-8")
    log(f"[{lab}] xong {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ tóm tắt theo quy tắc PLAN §4
def classify(rows: pd.DataFrame) -> str:
    p = rows[rows["powered"] == True]  # noqa: E712
    if p.empty:
        return "KHÔNG_ĐỦ_LỰC"
    if (p["verdict"] == "NEGATIVE").any():
        return "CÓ_HẠI"
    n_c = int((p["verdict"] == "CONTRIBUTES").sum())
    if n_c >= 0.5 * len(p) and n_c > 0:
        return "ĐÓNG_GÓP_NHẤT_QUÁN"
    if n_c > 0:
        return "DẤU_HIỆU_LẺ"
    return "KHÔNG_CÓ_BẰNG_CHỨNG"


def make_summary(out_root: Path) -> None:
    frames, repros = [], []
    for d in sorted(out_root.iterdir()):
        if (d / "CELL_DONE.json").is_file():
            frames.append(pd.read_csv(d / "compare.csv").assign(cell=d.name))
            repros.append(dict(cell=d.name, **json.loads((d / "CELL_DONE.json").read_text(encoding="utf-8")).get("repro", {})))
    if not frames:
        raise SystemExit("Chưa có ô nào xong")
    cmp = pd.concat(frames, ignore_index=True)
    cmp.to_csv(out_root / "compare_all_cells.csv", index=False)
    f = lambda x: "" if pd.isna(x) else f"{x:+.3f}"
    lines = ["# SUMMARY — LOGO trên 5coin (post-hoc)", "", f"Sinh lúc {datetime.now(timezone.utc).isoformat()}. Quy tắc: `PLAN_LOGO_5COIN.md` §4.", ""]
    lines += ["## 0. Kiểm tái lập (FULL huấn luyện lại vs OOF M2 đã lưu)", "", "| Ô | Đã kiểm | Cùng hàng | Chênh điểm tối đa | Qua |", "|---|---|---|---|---|"]
    for r in repros:
        lines.append(f"| {r['cell']} | {r.get('checked')} | {r.get('same_rows', '')} | {r.get('max_abs_score_diff', '')} | {r.get('passed', '')} |")
    bad = [r["cell"] for r in repros if r.get("checked") and not r.get("passed")]
    n_chk = sum(1 for r in repros if r.get("checked"))
    msg = ("**CẢNH BÁO: có ô không tái lập, không diễn giải ô đó: " + ", ".join(bad) + "**") if bad else (
        f"Mọi ô đã kiểm ({n_chk}/{len(repros)}) đều tái lập." if n_chk else "CHƯA ô nào được kiểm tái lập (chế độ giả hoặc thiếu OOF tham chiếu).")
    lines += ["", msg, ""]
    s5 = cmp[(cmp["scope"] == "5coin")]
    groups = [g for g in ("A", "B", "C", "D", "E_macro", "E_news") if g in set(s5["group"].dropna())]
    lines += ["## 1. Phân loại nhóm trên 5coin (ô đủ lực = ≥30 hàng dương và ≥5 cụm dương)", "", "| Nhóm | Số ô đủ lực | CONTRIBUTES | NEGATIVE | Phân loại |", "|---|---|---|---|---|"]
    cls = {}
    for g in groups:
        r = s5[s5["group"] == g]
        p = r[r["powered"] == True]  # noqa: E712
        cls[g] = classify(r)
        lines.append(f"| {g} | {len(p)}/{len(r)} | {int((p['verdict'] == 'CONTRIBUTES').sum())} | {int((p['verdict'] == 'NEGATIVE').sum())} | **{cls[g]}** |")
    lines += ["", "## 2. Chi tiết từng ô (ΔPR-AUC = FULL − FULL_MINUS_nhóm; > 0 = nhóm đóng góp)", ""]
    for scope, title in (("5coin", "5coin (phạm vi chính)"), ("all", "all (chỉ tham khảo, có artifact LUSD/FRAX)")):
        lines += [f"### {title}", "", "| Ô | Nhóm | Hàng dương | Cụm | Đủ lực | ΔPR-AUC [CI95] | MDE | Kết luận |", "|---|---|---|---|---|---|---|---|"]
        for _, r in cmp[cmp["scope"] == scope].sort_values(["cell", "group"]).iterrows():
            if "error" in r and isinstance(r.get("error"), str):
                lines.append(f"| {r['cell']} | {r['group']} | {r['n_pos_rows']} |  |  | lỗi: {r['error']} |  |  |")
                continue
            lines.append(f"| {r['cell']} | {r['group']} | {int(r['n_pos_rows'])} | {int(r['n_clusters_pos'])} | {'có' if r['powered'] else 'không'} | "
                         f"{f(r['d_pr_auc'])} [{f(r['d_lo'])}; {f(r['d_hi'])}] | {r['mde']:.3f} | {r['verdict']} |")
        lines.append("")
    lines += ["## 3. Nhắc", "", "- Ô 6h và 24h cùng ngưỡng/hướng dùng gần như cùng sự kiện: không phải xác nhận độc lập.",
              "- 48 phép so sánh; một ô CONTRIBUTES lẻ loi không phải bằng chứng.",
              "- LOGO đo đóng góp biên; nhóm tương quan có thể che nhau. Không viết 'vô dụng'.",
              "- KHÔNG_CÓ_BẰNG_CHỨNG = không phát hiện được; với MDE khoảng 0,14–0,16, hiệu ứng nhỏ hơn mức đó không thể loại trừ."]
    (out_root / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    (out_root / "classification.json").write_text(json.dumps(dict(by_group=cls, rule="PLAN_LOGO_5COIN.md §4"), ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))


def parse_cells(spec: str | None) -> list[tuple[str, int]]:
    if not spec:
        return CELLS
    out = []
    for tok in spec.split(","):
        b, h = tok.rsplit(":", 1)
        out.append((b, int(h)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--cells", default=None, help="vd. R_n1_0.5pct_down:24,R_n1_1pct_down:6 (mặc định: 8 ô trong PLAN §2)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--days", type=int, default=240, help="chỉ dữ liệu giả")
    ap.add_argument("--quick", action="store_true", help="chỉ dữ liệu giả")
    ap.add_argument("--summary", action="store_true", help="chỉ tạo SUMMARY.md từ các ô đã xong")
    a = ap.parse_args(argv)
    out_root = Path(a.out) if a.out else REPO / "research" / "logo_5coin" / ("out" if a.mode == "real" else "out_synthetic")
    if a.summary:
        make_summary(out_root)
        return 0
    h0 = M.code_hash(REPO)["tree_sha256"]
    if a.mode == "real":
        if a.quick:
            raise SystemExit("--quick không được dùng ở chế độ thật")
        D.preflight_real(REPO)
        if h0 != RUN1_CODE_HASH:
            raise SystemExit(f"Code hash {h0} khác run1 {RUN1_CODE_HASH}: dừng.")
        loader, profile = D.real_loader(), S.Profile()
    else:
        loader = D.synthetic_loader(a.days)
        profile = S.Profile.quick_profile() if a.quick else S.Profile()
    out_root.mkdir(parents=True, exist_ok=True)
    for b, h in parse_cells(a.cells):
        run_cell(b, h, loader, out_root, profile, a.mode)
    h1 = M.code_hash(REPO)["tree_sha256"]
    (out_root / "META.json").write_text(json.dumps(dict(label=LABEL, mode=a.mode, code_hash_start=h0, code_hash_end=h1, run1_code_hash=RUN1_CODE_HASH,
                                                         hash_unchanged=(h0 == h1), n_boot=profile.n_boot, seed=paths.SEED,
                                                         finished_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding="utf-8")
    print("XONG. code hash không đổi:", h0 == h1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
