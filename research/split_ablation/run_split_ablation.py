# -*- coding: utf-8 -*-
"""
run_split_ablation.py — PHÂN TÍCH POST-HOC: kết quả phụ thuộc cách chia dữ liệu đến mức nào?

MỤC ĐÍCH (một câu): cùng dữ liệu, cùng nhãn, cùng đặc trưng, cùng mô hình; CHỈ đổi cách chia train/test, rồi xem PR-AUC
đổi thế nào. Dùng để giải thích vì sao các bài dùng chia ngẫu nhiên theo dòng (vd. Lee, Chiu & Hsieh 2025) báo số cao.
KHÔNG phải kết quả chính, KHÔNG dùng để chọn lại mô hình/đặc trưng/ngưỡng (SPEC §15). Không tune gì cả.

BA MỨC CHIA (rò rỉ tăng dần):
  loeo    chia theo cụm sự kiện, test = ±7 ngày quanh cụm, purge+embargo 24h  (đúng run1; có kiểm tra tái tạo OOF run1)
  block   5-fold theo KHỐI 14 ngày xáo ngẫu nhiên, purge+embargo 24h quanh mỗi khối test, KHÔNG có luật "cụm sự kiện nằm một phía"
  random  5-fold ngẫu nhiên theo DÒNG, phân tầng theo y (giống Lee et al.), không purge, không embargo

SO SÁNH CÔNG BẰNG: PR-AUC phụ thuộc tỷ lệ dương, mà OOF của LOEO chỉ phủ vùng ±7 ngày quanh sự kiện. Nên chỉ số CHÍNH tính trên
CÙNG tập hàng U = hợp các hàng test của LOEO (universe="matchedU"). Thêm universe="full_scope" (toàn bộ hàng từ 2021, tỷ lệ dương
tự nhiên thấp hơn) chỉ để tham khảo, không so được với LOEO.

ĐIỀU KHIỂN (control): M0_dir là luật không học gì; điểm = -A_dev_signed nên PR-AUC của nó KHÔNG được đổi theo cách chia
(chỉ các chỉ số dùng θ đổi vì θ lấy từ validation). Nếu PR-AUC M0_dir đổi => có lỗi trong script.

CHỈ SỐ GIẢI THÍCH CƠ CHẾ: same_event_leak_frac = tỷ lệ hàng dương của test mà TRAIN có hàng dương cùng (coin, onset) — tức mô hình
đã thấy chính sự kiện đó khi học. LOEO phải bằng 0 theo thiết kế.

Quy tắc diễn giải ĐẶT TRƯỚC khi chạy: xem PLAN_SPLIT_ABLATION.md cùng thư mục. Kết quả nào cũng được báo cáo.
Dữ liệu thật yêu cầu GOLD + allowlist FINAL (cell_loader tự khóa). --synthetic chỉ để kiểm đường ống.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from train_v2.classic.lgbm_model import LGBMModel  # noqa: E402
from train_v2.classic.rule_model import rule_factory  # noqa: E402
from train_v2.common import groups as G  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.folds import (VAL_FRAC, _D, _keep_mask, _ns, _val_blocks, make_folds,  # noqa: E402
                                   row_clusters, validate_folds)
from train_v2.common.interfaces import Fold  # noqa: E402
from train_v2.common.runner import META_COLS, run_folds  # noqa: E402
from train_v2.metrics import aggregate as AG  # noqa: E402

LABEL = "SPLIT_ABLATION — post-hoc, không phải kết quả chính; không dùng chọn lại mô hình (SPEC §15)"
SCOPE_START = "2021-01-01"
PRIMARY = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6)]
SUPPLEMENTARY = [("R_n1_1pct_up", 6), ("R_n1_1pct_up", 24)]
SCHEMES = ("loeo", "block", "random")
COIN_SCOPES = {"all": None, "5coin": ("LUSD", "FRAX")}  # 5coin = bỏ LUSD, FRAX (artifact thành phần, báo cáo S8)
BLOCK_DAYS = 14
K_FOLDS = 5
METRIC_KEYS = ("pr_auc", "roc_auc", "recall_rows_fpr1", "precision_fpr1", "event_recall_fpr1", "lead_time_median_fpr1",
               "recall_rows_fpr5", "precision_fpr5", "event_recall_fpr5")


# ------------------------------------------------------------------ các cách chia
def _inscope(cell: pd.DataFrame):
    t = _ns(cell["event_ts"])
    ins = t >= np.datetime64(pd.Timestamp(SCOPE_START).tz_localize(None), "ns")
    return t, ins


def block_folds(cell: pd.DataFrame, seed: int) -> list[Fold]:
    t, ins = _inscope(cell)
    y = cell["y"].to_numpy()
    rid, _ = row_clusters(cell)
    idx = np.flatnonzero(ins)
    t0 = t[idx].min()
    bid = np.full(len(cell), -1, dtype=np.int64)
    bid[idx] = ((t[idx] - t0) // (BLOCK_DAYS * _D)).astype(np.int64)
    ub = np.unique(bid[idx])
    np.random.default_rng(seed).shuffle(ub)
    folds = []
    for i in range(K_FOLDS):
        tb = ub[np.arange(len(ub)) % K_FOLDS == i]
        test = idx[np.isin(bid[idx], tb)]
        pool_mask = ins.copy()
        pool_mask[test] = False
        for b in tb:  # purge + embargo quanh TỪNG khối test
            rows = idx[bid[idx] == b]
            pool_mask &= _keep_mask(t, t[rows].min(), t[rows].max())
        pool = np.flatnonzero(pool_mask)
        val, blocks = _val_blocks(pool, t, VAL_FRAC, np.random.default_rng(seed + i), rid)
        train = pool[~np.isin(pool, val)]
        for lo, hi in blocks:
            train = train[_keep_mask(t[train], lo, hi)]
        folds.append(Fold(fold_id=f"block_{i}", train_idx=np.sort(train).astype(np.int64), val_idx=np.sort(val).astype(np.int64),
                          test_idx=np.sort(test).astype(np.int64), status="OK",
                          meta=dict(scheme="block", n_pos_test=int(y[test].sum()))))
    return folds


def random_folds(cell: pd.DataFrame, seed: int) -> list[Fold]:
    from sklearn.model_selection import StratifiedKFold, train_test_split
    _, ins = _inscope(cell)
    y = cell["y"].to_numpy()
    idx = np.flatnonzero(ins)
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for i, (a, b) in enumerate(skf.split(idx, y[idx])):
        pool, test = idx[a], idx[b]
        train, val = train_test_split(pool, test_size=0.15, stratify=y[pool], random_state=seed + i)
        folds.append(Fold(fold_id=f"random_{i}", train_idx=np.sort(train).astype(np.int64), val_idx=np.sort(val).astype(np.int64),
                          test_idx=np.sort(test).astype(np.int64), status="OK",
                          meta=dict(scheme="random", n_pos_test=int(y[test].sum()))))
    return folds


def build_folds(cell: pd.DataFrame, scheme: str, seed: int) -> list[Fold]:
    if scheme == "loeo":
        f0 = make_folds(cell, "loeo", scope_start=SCOPE_START)
        errs = validate_folds(cell, f0)
        if errs:
            raise RuntimeError(f"validate_folds lỗi: {errs[:3]}")
        return G.restrict_folds(cell, f0, np.ones(len(cell), bool))
    if scheme == "block":
        return block_folds(cell, seed)
    if scheme == "random":
        return random_folds(cell, seed)
    raise ValueError(scheme)


def same_event_leak(cell: pd.DataFrame, folds: list[Fold], universe_rows: np.ndarray | None) -> dict:
    """Tỷ lệ hàng dương của test có hàng dương cùng (coin, onset) nằm trong TRAIN của chính fold đó."""
    y = cell["y"].to_numpy()
    key = (cell["coin"].astype(str) + "|" + pd.to_datetime(cell["onset_ts"], utc=True).astype("int64").astype(str)).to_numpy()
    n_pos = n_leak = 0
    for f in folds:
        te = f.test_idx
        if universe_rows is not None:
            te = te[np.isin(te, universe_rows)]
        te = te[y[te] == 1]
        if len(te) == 0:
            continue
        tr = f.train_idx
        trk = set(key[tr[y[tr] == 1]].tolist())
        n_pos += len(te)
        n_leak += int(np.fromiter((k in trk for k in key[te]), dtype=bool, count=len(te)).sum())
    return dict(n_test_pos=n_pos, n_test_pos_with_same_event_in_train=n_leak,
                same_event_leak_frac=(n_leak / n_pos) if n_pos else float("nan"))


# ------------------------------------------------------------------ chỉ số
def own_operating(oof: pd.DataFrame) -> dict:
    """P/R/F1 gộp theo hàng tại θ(FPR 1%) và θ5(FPR 5%) — cùng cách đã tính cho 5 coin ở báo cáo S8."""
    out = {}
    y = oof["y"].to_numpy().astype(bool)
    for tag, col in (("fpr1", "theta"), ("fpr5", "theta5")):
        th = oof[col].to_numpy(float)
        ok = np.isfinite(th)
        pred = ok & (oof["score"].to_numpy(float) >= np.where(ok, th, np.inf))
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        fn = int((~pred & y & ok).sum())
        P = tp / (tp + fp) if tp + fp else float("nan")
        R = tp / (tp + fn) if tp + fn else float("nan")
        F = 2 * P * R / (P + R) if np.isfinite(P) and np.isfinite(R) and (P + R) > 0 else float("nan")
        out.update({f"own_P_{tag}": P, f"own_R_{tag}": R, f"own_F1_{tag}": F})
    return out


def score_one(oof: pd.DataFrame, events: pd.DataFrame, h: int, probabilistic: bool, n_boot: int) -> dict:
    if len(oof) == 0 or int(oof["y"].sum()) == 0:
        return dict(error="không có hàng dương")
    try:
        agg = AG.aggregate_oof(oof.reset_index(drop=True), events, horizon_h=h, n_boot=n_boot, probabilistic=probabilistic)
    except Exception as e:  # ghi lại, không nuốt im lặng
        return dict(error=f"{type(e).__name__}: {e}")
    m = agg["metrics"]
    row = dict(n_rows=int(len(oof)), n_pos_rows=int(oof["y"].sum()), prevalence=float(oof["y"].mean()),
               n_clusters_pos=agg["meta"]["n_clusters_pos"], power_status=agg["flags"]["power_status"],
               mde=agg["flags"]["mde_at_n_clusters_pos"])
    for k in METRIC_KEYS:
        v = m.get(k)
        row[k] = v["point"] if v else float("nan")
        if k == "pr_auc":
            row["pr_auc_lo"] = v.get("lo", float("nan")) if v else float("nan")
            row["pr_auc_hi"] = v.get("hi", float("nan")) if v else float("nan")
    p, r = row["precision_fpr1"], row["recall_rows_fpr1"]
    row["f1_fpr1"] = 2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and (p + r) > 0 else float("nan")
    row["lift"] = row["pr_auc"] / row["prevalence"] if row["prevalence"] > 0 else float("nan")
    row.update(own_operating(oof))
    return row


# ------------------------------------------------------------------ một ô
def run_cell(base: str, h: int, loader, out_root: Path, *, synthetic: bool, n_boot: int, tree_cfg: dict, full_scope: bool, log=print) -> pd.DataFrame:
    label = f"{base}_{h}h"
    odir = out_root / label
    (odir / "oof").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cell, gm = loader(base, h)
    direction = "down" if base.endswith("_down") else "up"
    events = cell.attrs["events"]
    full_cols = G.logo_sets(gm)["FULL"]
    models = {
        f"M0_dir_{direction}": (rule_factory(f"M0_dir_{direction}"), ["A_dev_signed"], {}, False),
        "M2": (LGBMModel, full_cols, dict(tree_cfg), True),
    }
    log(f"[{label}] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(full_cols)} cột")

    folds = {s: build_folds(cell, s, paths.SEED) for s in SCHEMES}
    U = np.unique(np.concatenate([f.test_idx for f in folds["loeo"]]))  # tập hàng chấm điểm CHUNG
    fold_rows, leak_rows = [], []
    for s, fl in folds.items():
        for f in fl:
            fold_rows.append(dict(scheme=s, fold_id=f.fold_id, n_train=len(f.train_idx), n_val=len(f.val_idx), n_test=len(f.test_idx),
                                  n_pos_train=int(cell["y"].to_numpy()[f.train_idx].sum()), n_pos_test=int(cell["y"].to_numpy()[f.test_idx].sum())))
        leak_rows.append(dict(scheme=s, universe="matchedU", **same_event_leak(cell, fl, U)))
        leak_rows.append(dict(scheme=s, universe="full_scope", **same_event_leak(cell, fl, None)))
    pd.DataFrame(fold_rows).to_csv(odir / "fold_summary.csv", index=False)
    pd.DataFrame(leak_rows).to_csv(odir / "same_event_leak.csv", index=False)
    log(f"[{label}] rò rỉ cùng sự kiện (matchedU): " + ", ".join(
        f"{r['scheme']}={r['same_event_leak_frac']:.2f}" for r in leak_rows if r["universe"] == "matchedU"))

    oofs: dict[tuple[str, str], pd.DataFrame] = {}
    for mname, (fac, cols, cfg, _) in models.items():
        sub = G.select_columns(cell, cols)
        for s in SCHEMES:
            oofs[(mname, s)] = run_folds(sub, folds[s], fac, cfg or None, seed=paths.SEED)
            oofs[(mname, s)].to_parquet(odir / "oof" / f"{mname}__{s}.parquet", index=False)
            log(f"[{label}] {mname} {s}: xong ({time.time() - t0:.0f}s)")

    # --- kiểm tra tái tạo LOEO so với OOF run1 (chỉ dữ liệu thật)
    repro = {"label": label, "synthetic": synthetic}
    if not synthetic:
        r1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
        paths_old = {f"M0_dir_{direction}": r1 / "S0_rule" / label / "oof" / f"M0_dir_{direction}.parquet",
                     "M2": r1 / "S1_baselines" / label / "oof" / "M2.parquet"}
        ES = paths.load_eval_scoring()
        for mname, f in paths_old.items():
            if not f.is_file():
                repro[mname] = {"status": "NO_RUN1_OOF", "path": str(f)}
                continue
            old, new = pd.read_parquet(f), oofs[(mname, "loeo")]
            m = new.merge(old, on=["fold_id", "row"], suffixes=("_new", "_old"))
            pn, po = float(ES.pr_auc(new["y"], new["score"])), float(ES.pr_auc(old["y"], old["score"]))
            ok = (len(m) == len(old) == len(new)) and abs(pn - po) < 1e-3
            repro[mname] = dict(status="REPRODUCED" if ok else "NOT_REPRODUCED", n_new=int(len(new)), n_old=int(len(old)),
                                n_matched=int(len(m)), pr_auc_new=pn, pr_auc_old=po,
                                max_abs_score_diff=float(np.abs(m["score_new"] - m["score_old"]).max()) if len(m) else float("nan"))
            log(f"[{label}] tái tạo {mname}: {repro[mname]['status']} (PR-AUC {pn:.4f} vs run1 {po:.4f})")
    (odir / "repro_check.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- chấm điểm
    rows = []
    for (mname, s), oof in oofs.items():
        prob = models[mname][3]
        for universe in ("matchedU", "full_scope") if full_scope else ("matchedU",):
            # matchedU: cùng tập hàng cho mọi cách chia. Cửa sổ ±7 ngày của LOEO có thể chồng nhau => một hàng xuất hiện ở 2 fold;
            # giữ lần xuất hiện đầu để mỗi hàng chỉ tính một lần (n_rows bằng nhau giữa 3 cách chia).
            o = oof[oof["row"].isin(U)].drop_duplicates("row") if universe == "matchedU" else oof
            if universe == "full_scope" and s == "loeo":
                continue  # OOF của LOEO chỉ phủ U: không có "toàn bộ phạm vi"
            for cs, excl in COIN_SCOPES.items():
                oo = o if excl is None else o[~o["coin"].isin(excl)]
                nb = n_boot if universe == "matchedU" else max(100, n_boot // 5)
                res = score_one(oo, events, h, prob, nb)
                rows.append(dict(base=base, horizon=h, model=mname, scheme=s, universe=universe, coin_scope=cs, **res))
    df = pd.DataFrame(rows)
    df.to_csv(odir / "results.csv", index=False)
    n_dup = int(oofs[(f"M0_dir_{direction}", "loeo")][lambda d: d["row"].isin(U)].duplicated("row").sum())
    ctl = df[(df["model"] == f"M0_dir_{direction}") & (df["universe"] == "matchedU")]
    ctl_chk = {}
    for cs, g in ctl.groupby("coin_scope"):
        v = g.set_index("scheme")["pr_auc"].reindex(list(SCHEMES))
        spread = float(v.max() - v.min()) if v.notna().all() else float("nan")
        ctl_chk[cs] = dict(pr_auc_by_scheme={k: float(x) for k, x in v.items()}, spread=spread,
                           status="CONTROL_OK" if spread < 1e-6 else ("CONTROL_NOT_COMPUTABLE" if spread != spread else "CONTROL_VIOLATED"))
    (odir / "control_check.json").write_text(json.dumps(dict(label=label, n_loeo_duplicate_rows_in_U=n_dup, **ctl_chk), indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[{label}] điều khiển M0_dir: " + ", ".join(f"{k}={v['status']}" for k, v in ctl_chk.items()) + f"; hàng trùng LOEO trong U: {n_dup}")
    log(f"[{label}] xong {time.time() - t0:.0f}s")
    return df


def code_hash() -> str | None:
    try:
        from train_v2.common import manifest as M
        return M.code_hash(REPO)["tree_sha256"]
    except Exception as e:  # noqa: BLE001
        return f"KHÔNG TÍNH ĐƯỢC: {type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default="primary", choices=["primary", "all"], help="primary = down 24h và down 6h; all = thêm up 6h, up 24h")
    ap.add_argument("--n-boot", type=int, default=AG.N_BOOT)
    ap.add_argument("--no-full-scope", action="store_true", help="bỏ phần tham khảo 'toàn bộ phạm vi' (nhanh hơn)")
    ap.add_argument("--skip-done", action="store_true", help="bỏ qua ô đã có results.csv (chạy tiếp sau khi bị ngắt)")
    ap.add_argument("--out", default=str(REPO / "research" / "split_ablation" / "out"))
    ap.add_argument("--synthetic", action="store_true", help="dữ liệu GIẢ để kiểm đường ống (không phải kết quả)")
    ap.add_argument("--days", type=int, default=700, help="chỉ cho --synthetic")
    ap.add_argument("--trees", type=int, default=None, help="ghi đè n_estimators CHỈ khi --synthetic")
    a = ap.parse_args()

    h_before = code_hash()
    tree_cfg: dict = {}
    if a.synthetic:
        from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell
        gm = {c: g for c, g in SYNTH_GROUP_MAP.items() if g != "N"}
        if a.trees:
            tree_cfg = dict(n_estimators=a.trees)

        def loader(base, h):
            return make_synth_cell(n_days=a.days, horizon_h=h, base=base, seed=paths.SEED + (0 if base.endswith("_down") else 1)), gm
        out_root = Path(a.out + "_SYNTHETIC")
    else:
        if a.trees:
            raise SystemExit("--trees chỉ dùng với --synthetic (siêu tham số thật đã đóng băng)")
        from train_v2.common.cell_loader import load_cell, read_allowlist
        al = read_allowlist()
        gm_real = G.group_map_from_allowlist(al)

        def loader(base, h):
            return load_cell(base, h, allowlist=al), gm_real
        out_root = Path(a.out)

    out_root.mkdir(parents=True, exist_ok=True)
    cells = PRIMARY + (SUPPLEMENTARY if a.cells == "all" else [])
    allr = []
    for b, h in cells:
        done = out_root / f"{b}_{h}h" / "results.csv"
        if a.skip_done and done.is_file():
            print(f"[{b}_{h}h] đã có results.csv, bỏ qua (--skip-done)")
            allr.append(pd.read_csv(done))
            continue
        allr.append(run_cell(b, h, loader, out_root, synthetic=a.synthetic, n_boot=a.n_boot, tree_cfg=tree_cfg, full_scope=not a.no_full_scope))
    res = pd.concat(allr, ignore_index=True)
    res.to_csv(out_root / "results_all.csv", index=False)

    h_after = code_hash()
    run1_hash = None
    rj = REPO / "data" / "evaluation" / "train_v2" / "run1" / "RUN.json"
    if rj.is_file():
        run1_hash = json.loads(rj.read_text(encoding="utf-8")).get("code_tree_sha256")
    me = Path(__file__).read_bytes()
    meta = dict(label=LABEL, synthetic=a.synthetic, script_sha256=hashlib.sha256(me).hexdigest(), n_boot=a.n_boot,
                code_tree_sha256_before=h_before, code_tree_sha256_after=h_after, code_tree_sha256_run1=run1_hash,
                code_tree_unchanged=bool(h_before == h_after and (run1_hash is None or h_after == run1_hash)),
                created_utc=pd.Timestamp.now("UTC").isoformat())
    (out_root / "META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"XONG. Kết quả: {out_root}\ncode_tree_unchanged = {meta['code_tree_unchanged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
