# -*- coding: utf-8 -*-
r"""
run_local_shap.py — HẬU KIỂM 2: SHAP CỤC BỘ (waterfall) của M2 cho Terra/UST, SVB/USDC, USDe/Binance (SPEC §11).
Đã có từ S8/R3: bảng `shap_local_events.csv` = top-10 đặc trưng tại MỘT hàng (hàng dương sớm nhất) của mỗi sự kiện, ô down 24h và down 6h.
Script này MỞ RỘNG: giải thích M2 tại nhiều mốc trước onset (−24h, −12h, −6h, −3h, −1h) + hàng dương sớm nhất, xuất bảng CSV dài và
hình waterfall + hình diễn biến SHAP theo nhóm A–E.

Cách làm = y hệt S8 (research/explain_s8/run_explain.py): fit lại M2 bằng chính run_folds của run1 (LOEO từ 2021, seed = SEED + chỉ số fold),
TreeSHAP chính xác của LightGBM (`pred_contrib=True`, thang log-odds, trước Platt). Mỗi sự kiện được giải thích bởi mô hình của fold
KHÔNG chứa sự kiện đó trong train (loeo cụm Terra/SVB/USDe), nên là giải thích ngoài mẫu.
Cổng tái lập: M2 fit lại phải khớp OOF run1 (`S1_baselines/<ô>/oof/M2.parquet`) — PR-AUC sai ≤ 1e-3; không khớp thì dừng.
Kiểm đồng nhất: sigmoid(base + ΣSHAP) phải bằng điểm thô của mô hình (ghi vào cột identity_err).

Giới hạn khi đọc (ghi trong hình): SHAP mô tả mô hình dùng gì, không phải nguyên nhân; điểm của SVB và USDe gần 0 nên SHAP chỉ cho biết vì sao
điểm thấp, không phải vì sao có thể cảnh báo được; mỗi sự kiện là MỘT sự kiện (không khái quát).

Chạy (PC của run1): python research\post_freeze\local_shap\run_local_shap.py [--cells R_n1_1pct_down_24h,R_n1_1pct_down_6h] [--docs-figures E:\...\docs\figures]
Ước: vài phút/ô (M2 200 cây; không chạy M1).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "explain_s8"))
import _common as C  # noqa: E402
import run_explain as RE  # noqa: E402  (chỉ dùng capturing, LOCAL_EVENTS, pr_auc; không chạy lại phần cũ)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.common import groups as G  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.folds import make_folds, validate_folds  # noqa: E402
from train_v2.common.runner import META_COLS, run_folds  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402

OUT = HERE / "out"
OFFSETS = (-24, -12, -6, -3, -1)                       # giờ so với onset (âm = trước onset)
CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6)]
TOP_TABLE, TOP_FIG = 15, 10
DOCS_PICK = ((24, "first_pos"), (24, -1), (6, -6), (6, -1))   # (horizon, mốc) copy sang docs/figures
CAVEAT = ("SHAP mô tả cách mô hình dùng đặc trưng, không phải nguyên nhân. NaN = thiếu dữ liệu; SHAP của cột thiếu thường chỉ là dấu nhận ra coin. "
          "Một sự kiện, một mô hình (M2). Hậu kiểm sau đóng băng.")


def fmt(x) -> str:
    return "NaN" if not np.isfinite(x) else f"{x:.4g}"


def onset_of(events: pd.DataFrame, coin: str, a: str, b: str):
    e = events[events["coin"].astype(str) == coin].copy()
    e["onset_ts"] = pd.to_datetime(e["onset_ts"], utc=True)
    lo, hi = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1)
    e = e[(e.onset_ts >= lo) & (e.onset_ts <= hi)].sort_values("onset_ts")
    return None if e.empty else e.onset_ts.iloc[0]


def waterfall(path: Path, title: str, base: float, phi: np.ndarray, feats: list, xv: np.ndarray, p_cal: float, alert: bool) -> None:
    order = np.argsort(-np.abs(phi))[:TOP_FIG]
    vals = [float(phi[j]) for j in order] + [float(phi.sum() - phi[order].sum())]
    labels = [f"{feats[j]} = {fmt(xv[j])}" for j in order] + [f"{len(feats) - TOP_FIG} cột còn lại"]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    cum, n = base, len(vals)
    for i, (v, lb) in enumerate(zip(vals, labels)):
        y = n - 1 - i
        ax.barh(y, v, left=cum, color="#c0392b" if v > 0 else "#2874a6", height=0.7)
        ax.text(max(cum, cum + v) + 0.02, y, f"{v:+.2f}", va="center", fontsize=8)
        cum += v
    ax.set_yticks(range(n)); ax.set_yticklabels(labels[::-1], fontsize=8)
    ax.axvline(base, ls=":", color="gray"); ax.axvline(cum, color="black", lw=1)
    ax.set_xlabel(f"log-odds (thô, trước Platt).  Nền E[f]={base:.2f} → f(x)={cum:.2f};  điểm đã hiệu chỉnh={p_cal:.2e};  cảnh báo FPR 1%: {'CÓ' if alert else 'KHÔNG'}", fontsize=8)
    ax.set_title(textwrap.fill(title, 115) + "\n" + textwrap.fill(CAVEAT, 125), fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def group_figure(path: Path, d: pd.DataFrame, h: int) -> None:
    ev = list(RE.LOCAL_EVENTS)
    fig, axes = plt.subplots(1, len(ev), figsize=(14, 4.2), sharey=True)
    for ax, e in zip(np.atleast_1d(axes), ev):
        g = d[(d.event == e) & (d.kind == "group") & d.offset_h.apply(lambda v: isinstance(v, (int, float, np.integer, np.floating)))]
        for grp, gg in g.groupby("group"):
            gg = gg.sort_values("offset_h")
            ax.plot(gg.offset_h, gg.shap_logodds, marker="o", label=grp)
        ax.axhline(0, color="gray", lw=0.6); ax.set_title(e, fontsize=10); ax.set_xlabel("giờ so với onset"); ax.invert_xaxis() if False else None
    np.atleast_1d(axes)[0].set_ylabel("tổng SHAP theo nhóm (log-odds)")
    np.atleast_1d(axes)[-1].legend(fontsize=8, title="nhóm")
    fig.suptitle(textwrap.fill(f"M2 down {h}h — tổng SHAP theo nhóm trước onset. {CAVEAT}", 170), fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def do_cell(loader, base: str, h: int, allow_unrep: bool, docs_dir: Path | None, log=print) -> None:
    c = C.lab(base, h)
    odir = OUT / c
    odir.mkdir(parents=True, exist_ok=True); (odir / "figures").mkdir(exist_ok=True)
    t0 = time.time()
    cell, gm = loader(base, h)
    cols = G.logo_sets(gm)["FULL"]
    sub = G.select_columns(cell, cols)
    feats = [x for x in sub.columns if x not in META_COLS]
    grp_of = {x: gm[x] for x in feats}
    folds0 = make_folds(cell, "loeo", scope_start=S.SCOPES["from2021"])
    if errs := validate_folds(cell, folds0):
        raise RuntimeError(f"validate_folds lỗi: {errs[:3]}")
    folds = G.restrict_folds(cell, folds0, np.ones(len(cell), bool))
    st2: dict = {}
    oof = run_folds(sub, folds, RE.capturing(LGBMModel, st2), None, seed=paths.SEED)
    log(f"[{c}] fit lại M2 xong ({time.time() - t0:.0f}s), {len(folds)} fold")

    old = pd.read_parquet(C.RUN1 / "S1_baselines" / c / "oof" / "M2.parquet")
    m = oof.merge(old, on=["fold_id", "row"], suffixes=("_new", "_old"))
    pa_new, pa_old = RE.pr_auc(oof["y"], oof["score"]), RE.pr_auc(old["y"], old["score"])
    ok = len(m) == len(old) == len(oof) and abs(pa_new - pa_old) < 1e-3
    repro = dict(status="REPRODUCED" if ok else "NOT_REPRODUCED", pr_auc_new=pa_new, pr_auc_run1=pa_old,
                 max_abs_score_diff=float(np.abs(m["score_new"] - m["score_old"]).max()) if len(m) else None, n_new=len(oof), n_old=len(old))
    (odir / "repro_check.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")
    log(f"[{c}] tái lập M2: {repro['status']} (PR-AUC {pa_new:.6f} vs {pa_old:.6f})")
    if not ok and not allow_unrep:
        raise SystemExit(f"DỪNG: {c} không tái lập M2 của run1. Không báo SHAP.")

    row2k = np.full(len(cell), -1)
    for k, f in enumerate(folds):
        row2k[f.test_idx] = k
    ts = cell["event_ts"]; cn = cell["coin"].to_numpy(); yv = cell["y"].to_numpy()
    oofi = oof.set_index(["fold_id", "row"])
    rows, summ = [], []
    for ev, (coin, a, b) in RE.LOCAL_EVENTS.items():
        onset = onset_of(cell.attrs["events"], coin, a, b)
        if onset is None:
            summ.append(dict(cell=c, event=ev, status="KHÔNG CÓ ONSET trong cửa sổ")); continue
        targets = [(o, onset + pd.Timedelta(hours=o)) for o in OFFSETS]
        pos = np.flatnonzero((cn == coin) & (yv == 1) & (ts >= pd.Timestamp(a, tz="UTC")) & (ts <= pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1)))
        if len(pos):
            i0 = pos[np.argmin(ts.iloc[pos].to_numpy())]
            targets.append(("first_pos", ts.iloc[i0]))
        for off, tt in targets:
            idx = np.flatnonzero((cn == coin) & (ts == tt))
            off_h = off if off != "first_pos" else float((tt - onset) / pd.Timedelta(hours=1))
            if len(idx) == 0:
                summ.append(dict(cell=c, event=ev, offset=off, target_ts=str(tt), status="KHÔNG CÓ HÀNG (ô không chọn giờ này)")); continue
            i = int(idx[0]); k = int(row2k[i])
            if k < 0:
                summ.append(dict(cell=c, event=ev, offset=off, target_ts=str(tt), status="HÀNG KHÔNG NẰM TRONG TEST CỦA FOLD NÀO")); continue
            f = folds[k]; m2 = st2[paths.SEED + k]
            xrow = sub.iloc[[i]][feats]
            contrib = m2.model.booster_.predict(xrow.to_numpy(dtype=np.float32), pred_contrib=True)[0]
            phi, bs = contrib[:-1].astype(np.float64), float(contrib[-1])
            fx = bs + float(phi.sum()); p_sig = 1.0 / (1.0 + np.exp(-fx))
            p_raw = float(m2.predict_proba(xrow)[0])
            o = oofi.loc[(f.fold_id, i)]
            sc, th1, th5 = float(o["score"]), float(o["theta"]), float(o["theta5"])
            xv = xrow.to_numpy(dtype=np.float64)[0]
            common = dict(cell=c, event=ev, coin=coin, onset_ts=str(onset), offset=off, offset_h=off_h, target_ts=str(tt), fold_id=f.fold_id, y=int(yv[i]),
                          score_raw=p_raw, score_calibrated=sc, theta_fpr1=th1, alert_fpr1=bool(np.isfinite(th1) and sc >= th1), theta_fpr5=th5,
                          alert_fpr5=bool(np.isfinite(th5) and sc >= th5), base_logodds=bs, fx_logodds=fx, identity_err=abs(p_sig - p_raw))
            for r, j in enumerate(np.argsort(-np.abs(phi))[:TOP_TABLE], 1):
                rows.append(dict(**common, kind="feature", rank=r, feature=feats[j], group=grp_of[feats[j]], value=xv[j], shap_logodds=float(phi[j])))
            for g in G.GROUPS:
                cs = [feats.index(x) for x in feats if grp_of[x] == g]
                if cs:
                    rows.append(dict(**common, kind="group", rank=None, feature=f"[GROUP {g}]", group=g, value=np.nan, shap_logodds=float(phi[cs].sum())))
            summ.append(dict(**common, status="OK", top_feature=feats[int(np.argmax(np.abs(phi)))]))
            name = f"post_freeze_local_shap_{ev}_{h}h_{'first_pos' if off == 'first_pos' else f'm{abs(int(off))}h'}.png"
            waterfall(odir / "figures" / name,
                      f"M2 (down {h}h) — {ev}: {coin}, {tt:%Y-%m-%d %H:%M} UTC ({off_h:+.0f}h so với onset {onset:%Y-%m-%d %H:%M}); y={int(yv[i])}, fold {f.fold_id}",
                      bs, phi, feats, xv, sc, bool(np.isfinite(th1) and sc >= th1))
            if docs_dir is not None and (h, off) in DOCS_PICK:
                docs_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(odir / "figures" / name, docs_dir / name)
    D_ = pd.DataFrame(rows)
    D_.to_csv(odir / "local_shap_long.csv", index=False)
    pd.DataFrame(summ).to_csv(odir / "local_shap_summary.csv", index=False)
    if len(D_):
        gf = odir / "figures" / f"post_freeze_local_shap_groups_{h}h.png"
        group_figure(gf, D_, h)
        if docs_dir is not None:
            docs_dir.mkdir(parents=True, exist_ok=True); shutil.copyfile(gf, docs_dir / gf.name)
    bad = D_[(D_.kind == "feature") & (D_.identity_err > 1e-6)] if len(D_) else D_
    (odir / "CELL_DONE.json").write_text(json.dumps(dict(label=C.LABEL, cell=c, seconds=round(time.time() - t0, 1), repro=repro,
                                                         n_rows_explained=int(D_[["event", "offset"]].drop_duplicates().shape[0]) if len(D_) else 0,
                                                         identity_violations=int(len(bad))), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[{c}] xong {time.time() - t0:.0f}s; {len(D_)} dòng; identity>1e-6: {len(bad)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells")
    ap.add_argument("--docs-figures", help="thư mục docs/figures để copy các hình chính (mặc định không copy)")
    ap.add_argument("--out-dir")
    ap.add_argument("--allow-unreproduced", action="store_true", help="chỉ để thử trên máy khác nền tảng; KHÔNG dùng số liệu sinh ra")
    a = ap.parse_args(argv)
    global OUT
    if a.out_dir:
        OUT = Path(a.out_dir)
    C.assert_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    loader = D.real_loader()
    cells = C.parse_cells(a.cells, CELLS)
    for base, h in cells:
        do_cell(loader, base, h, a.allow_unreproduced, Path(a.docs_figures) if a.docs_figures else None)
    C.write_meta(OUT, "local_shap", cells=[C.lab(*x) for x in cells], offsets=list(OFFSETS))
    print("XONG →", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
