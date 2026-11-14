# -*- coding: utf-8 -*-
r"""
run_gnn_loso.py — HẬU KIỂM 4: LOSO (leave-one-stablecoin-out) cho GNN M5a (GraphSAGE) và M5b (GAT), 1 seed chuẩn 20261103.
Ngoài train_v2/, không đụng run1. Kế hoạch đặt TRƯỚC: docs/PLAN_POST_FREEZE_2026-11-14.md §4.

KHAI BÁO CONFOUND TOPOLOGY (bắt buộc khi đọc kết quả): mỗi fold LOSO giữ lại MỘT coin làm test. Mã GNN của run1 khi FIT chỉ cho hàng thuộc train làm láng giềng
(gnn_models.py: `_avail`), nên coin bị giữ lại biến mất khỏi đồ thị lúc huấn luyện (đồ thị 6 nút, thiếu các cạnh của nó); lúc chấm điểm snapshot đủ 7 nút.
Vì vậy LOSO ở đây đồng thời kiểm (i) khả năng khái quát hóa sang coin chưa thấy VÀ (ii) một thay đổi cấu trúc liên kết giữa train và test.
Hai tác động này KHÔNG tách được từ một lần chạy. Cột `topology_by_fold.csv` ghi bậc của nút bị giữ lại: UST là nút cô lập (bậc 0) nên fold UST không đổi topology;
các fold DAI/USDC/USDT/USDe/LUSD/FRAX có đổi.
Đối chứng cùng fold: M0 (luật), M2 (LightGBM), M5x (XGBoost từng coin, không láng giềng). Tùy chọn --with-noedge: M5a/M5b với ĐỒ THỊ RỖNG (kinds=()), cùng cấu trúc mạng,
để thấy phần nào của kết quả do cạnh. Bản noedge là đối chứng thêm, KHÔNG phải bản chính.

Cổng: M0 và M2 chạy lại phải khớp PR-AUC của run1/S7 (scheme=loso) trong 1e-3 (chứng minh cùng thiết kế fold). Không khớp => dừng.
Chạy (PC của run1): python research\post_freeze\gnn_loso\run_gnn_loso.py [--cells R_n1_1pct_down_24h,R_n1_1pct_down_6h] [--with-noedge]
Mặc định 2 ô down. Ô up: thêm --cells R_n1_1pct_up_24h,R_n1_1pct_up_6h (tốn hơn nhiều). Resumable theo (ô, mô hình). Ước (CHƯA đo): ≈ 3 phút/mô hình/ô down.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as C  # noqa: E402
from train_v2.common import experiments as EX  # noqa: E402
from train_v2.graph import edges as E  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402
from train_v2.pipeline import driver as D  # noqa: E402
from train_v2.pipeline import stages as S  # noqa: E402
from train_v2.seq.windows import CellContext  # noqa: E402

OUT = HERE / "out"
DEFAULT_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6)]
ALL_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6)]
PAIRS = (("M5a", "M5x"), ("M5b", "M5x"), ("M5a", "M2"), ("M5b", "M2"), ("M5a", "M0"), ("M5b", "M0"), ("M5a", "M5b"))
CONFOUND = ("CONFOUND TOPOLOGY: rút một nút khỏi đồ thị 7 nút vừa kiểm tra khái quát hóa sang coin mới, vừa làm đổi cấu trúc liên kết giữa train (6 nút) và test (7 nút). "
            "Không tách được hai tác động từ một lần chạy. UST là nút cô lập nên fold UST không đổi topology.")


def specs(ctx, with_noedge: bool) -> dict:
    reg = S.model_registry(ctx)
    cols = S.full_cols(ctx)
    d = {"M0": (reg["M0"], ["A_dev_signed"]), "M2": (reg["M2"], cols), "M5x": (reg["M5x"], cols),
         "M5a": (reg["M5a"], cols), "M5b": (reg["M5b"], cols)}
    if with_noedge:
        for n in ("M5a", "M5b"):
            fac, cfg = reg[n]
            d[n + "_noedge"] = ((fac, {**cfg, "kinds": ()}), cols)
    return d


def topology_table(cell: pd.DataFrame, folds) -> pd.DataFrame:
    coins = CellContext(cell["coin"].to_numpy(), cell["event_ts"]).coins
    full = E.adjacency(coins, E.KINDS, True)
    rows = []
    for f in folds:
        held = f.meta["test_coin"]
        rest = [c for c in coins if c != held]
        tr = E.adjacency(rest, E.KINDS, True)
        i = coins.index(held)
        rows.append(dict(fold_id=f.fold_id, held_out=held, nodes_train=len(rest), nodes_test=len(coins),
                         message_edges_full=int((full > 0).sum()), message_edges_train=int((tr > 0).sum()),
                         message_edges_removed=int((full > 0).sum() - (tr > 0).sum()),
                         degree_in_held=int((full[i] > 0).sum()), degree_out_held=int((full[:, i] > 0).sum()),
                         topology_changes=bool((full[i] > 0).any() or (full[:, i] > 0).any())))
    return pd.DataFrame(rows)


def run1_loso_prauc(base: str, h: int) -> dict:
    d = pd.read_csv(C.RUN1 / "S7_generalization" / C.lab(base, h) / "sets.csv")
    d = d[d["scheme"] == "loso"]
    return {r["set"]: float(r["pr_auc"]) for _, r in d.iterrows()}


def do_cell(loader, base: str, h: int, n_boot: int, with_noedge: bool, log=print) -> None:
    c = C.lab(base, h)
    cdir = OUT / c; (cdir / "oof").mkdir(parents=True, exist_ok=True)
    cell, gm = loader(base, h)
    ctx = S.Ctx(base=base, horizon=h, cell=cell, group_map=gm, profile=S.Profile())
    folds = ctx.folds("loso")
    log(f"== {c}: {len(cell):,} hàng, {len(folds)} fold LOSO ({[f.meta['test_coin'] for f in folds]})")
    topology_table(cell, folds).to_csv(cdir / "topology_by_fold.csv", index=False)
    ref = run1_loso_prauc(base, h)
    oofs, rows, repro = {}, [], {}
    for name, ((fac, cfg), cols) in specs(ctx, with_noedge).items():
        f = cdir / "oof" / f"{name}_loso.parquet"
        t0 = time.time()
        if f.is_file():
            o = pd.read_parquet(f); o["event_ts"] = pd.to_datetime(o["event_ts"], utc=True); o["onset_ts"] = pd.to_datetime(o["onset_ts"], utc=True)
            log(f"   {name}: đã có, nạp lại")
        else:
            res = EX.run_feature_set(cell, folds, fac, cols, events=ctx.events, horizon_h=h, n_boot=20, cfg=(dict(cfg) if cfg else None))
            if res["status"] != "OK":
                raise RuntimeError(f"{c}/{name}: {res.get('reason', res['status'])}")
            o = res["oof"]; o.to_parquet(f, index=False)
            log(f"   {name}: xong {time.time() - t0:.0f}s, {len(o)} hàng OOF, {o['fold_id'].nunique()} fold")
        oofs[name] = (o, getattr(fac, "probabilistic", True))
        agg = AG.aggregate_oof(o, ctx.events, horizon_h=h, n_boot=n_boot, probabilistic=oofs[name][1])
        m = agg["metrics"]; pa = m["pr_auc"]["point"]
        if name in ref:
            ok = abs(pa - ref[name]) <= 1e-3
            repro[name] = dict(pr_auc_new=pa, pr_auc_run1=ref[name], reproduced=bool(ok))
            log(f"   {name}: tái lập S7/loso {'ĐẠT' if ok else 'KHÔNG ĐẠT'} ({pa:.6f} vs {ref[name]:.6f})")
            if not ok:
                raise SystemExit(f"DỪNG: {c}/{name} không khớp S7 LOSO của run1 — thiết kế fold khác. Không báo số.")
        r = dict(cell=c, model=name, n_pos_rows=agg["meta"]["n_pos_rows"], n_clusters_pos=agg["meta"]["n_clusters_pos"], n_units=agg["meta"]["n_units"],
                 power_status=agg["flags"]["power_status"])
        for k in ("prevalence", "pr_auc", "recall_rows_fpr1", "event_recall_fpr1", "fpr_realized_fpr1", "brier", "ece"):
            v = m.get(k, {}); r[k], r[k + "_lo"], r[k + "_hi"] = v.get("point", np.nan), v.get("lo", np.nan), v.get("hi", np.nan)
        rows.append(r)
    pd.DataFrame(rows).to_csv(cdir / "loso_sets.csv", index=False)
    # theo coin bị giữ lại (mỗi fold = một coin)
    pc = []
    for name, (o, prob) in oofs.items():
        cr, _ = S.breakdown(ctx, name, o, probabilistic=prob)
        pc += [{**r, "cell": c} for r in cr]
    pd.DataFrame(pc).to_csv(cdir / "loso_per_coin.csv", index=False)
    # so sánh ghép đôi (all và 5coin) — dùng bootstrap theo cụm của run1
    cmp = []
    for scope in C.SCOPES:
        ex = C.SCOPES[scope]
        for ca, cb in PAIRS + ((("M5a", "M5a_noedge"), ("M5b", "M5b_noedge")) if with_noedge else ()):
            if ca not in oofs or cb not in oofs:
                continue
            fa, fb = (oofs[ca][0], oofs[cb][0]) if not ex else tuple(x[~x["coin"].isin(ex)].reset_index(drop=True) for x in (oofs[ca][0], oofs[cb][0]))
            npos = int(fa["y"].sum())
            if npos == 0:
                continue
            row = dict(cell=c, scope=scope, comparison=f"{ca}_vs_{cb}", n_pos_rows=npos)
            try:
                res = AG.compare_oof(fa, fb, ctx.events, horizon_h=h, n_boot=n_boot, probabilistic_a=oofs[ca][1], probabilistic_b=oofs[cb][1],
                                     reference_is_rule=(cb == "M0"))
                d = res["deltas"]["d_pr_auc"]
                cmp.append({**row, "d_pr_auc": d["point"], "d_lo": d["lo"], "d_hi": d["hi"], "mde": res["mde"], "n_clusters_pos": res["n_clusters_pos"],
                            "powered": bool(npos >= C.MIN_POS_ROWS and res["n_clusters_pos"] >= C.MIN_POS_CLUSTERS), "verdict": res["verdict"]})
            except Exception as e:  # noqa: BLE001
                cmp.append({**row, "error": f"{type(e).__name__}: {e}"})
    pd.DataFrame(cmp).to_csv(cdir / "loso_comparisons.csv", index=False)
    (cdir / "CELL_DONE.json").write_text(json.dumps(dict(label=C.LABEL, cell=c, confound=CONFOUND, repro=repro, with_noedge=with_noedge, n_boot=n_boot),
                                                    ensure_ascii=False, indent=1), encoding="utf-8")


def combine() -> None:
    parts = {n: [pd.read_csv(p / n) for p in sorted(OUT.glob("R_n1_*")) if (p / "CELL_DONE.json").is_file() and (p / n).is_file()]
             for n in ("loso_sets.csv", "loso_per_coin.csv", "loso_comparisons.csv", "topology_by_fold.csv")}
    for n, v in parts.items():
        if v:
            pd.concat(v, ignore_index=True).to_csv(OUT / n.replace(".csv", "_all_cells.csv"), index=False)
    (OUT / "KHAI_BAO_CONFOUND_TOPOLOGY.md").write_text(f"# LOSO cho GNN — khai báo\n\n{C.LABEL}\n\n{CONFOUND}\n\n"
                                                      "Mã GNN run1 chỉ dùng hàng train làm láng giềng khi fit (`gnn_models.py`, `_avail`); khi chấm điểm snapshot đủ 7 nút. "
                                                      "Đây là một seed (20261103), nên không có khoảng ồn seed; `n_clusters_pos` nhỏ nên mọi so sánh phải đọc theo cờ `powered`/`verdict`.\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells")
    ap.add_argument("--n-boot", type=int, default=AG.N_BOOT)
    ap.add_argument("--with-noedge", action="store_true", help="thêm đối chứng GNN với đồ thị rỗng (kinds=())")
    ap.add_argument("--out-dir")
    a = ap.parse_args(argv)
    global OUT
    if a.out_dir:
        OUT = Path(a.out_dir)
    C.assert_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    loader = D.real_loader()
    cells = C.parse_cells(a.cells, DEFAULT_CELLS if not a.cells else ALL_CELLS)
    for b, h in cells:
        if (OUT / C.lab(b, h) / "CELL_DONE.json").is_file():
            print(f"[{C.lab(b, h)}] đã xong, bỏ qua"); continue
        do_cell(loader, b, h, a.n_boot, a.with_noedge)
    combine()
    C.write_meta(OUT, "gnn_loso", cells=[C.lab(*x) for x in cells], with_noedge=a.with_noedge, confound=CONFOUND)
    print("XONG →", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
