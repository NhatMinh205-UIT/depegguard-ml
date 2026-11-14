# -*- coding: utf-8 -*-
"""
run_explain.py — "S8_explain": SHAP + permutation importance cho M2 (và M1), theo SPEC r2 §5C và §11.

ĐÂY LÀ PHẦN SPEC ĐÃ ĐĂNG KÝ NHƯNG CHƯA THỰC HIỆN Ở run1 (configs/train_v2_config.json: "not_yet_implemented": ["SHAP/permutation"]).
Chạy SAU khi đã có kết quả S0–S7. Chỉ để GIẢI THÍCH mô hình đã báo cáo; KHÔNG dùng để chọn lại mô hình/đặc trưng/ngưỡng (SPEC §15).
Mã nằm NGOÀI train_v2/ và scripts/ để không đổi code_tree_sha256 của run1.

Thiết kế (bám SPEC §11):
  * Mô hình: M2 LightGBM (siêu tham số đóng băng, seed = SEED + chỉ số fold, y hệt run1) trên FULL (164 đặc trưng + 14 cờ), LOEO từ 2021.
    M1 Logistic cho permutation.
  * Tái tạo: gọi chính run_folds() của run1 với một lớp bọc chỉ để GIỮ mô hình đã fit => OOF phải khớp OOF đã lưu của run1
    (bước kiểm tra bắt buộc; không khớp => cảnh báo to và gắn nhãn NOT_REPRODUCED).
  * SHAP: TreeSHAP chính xác của LightGBM (booster.predict(pred_contrib=True), cùng thuật toán shap.TreeExplainer exact), thang log-odds.
      - toàn cục theo đặc trưng: mean|phi| (mọi hàng test) và (chỉ hàng dương)
      - theo nhóm: tổng mean|phi| theo nhóm A/B/C/D/E_macro/E_news (cờ _missing thuộc nhóm của đặc trưng)
      - theo loại stablecoin (RQ1-E4) và cohort 'common' (bỏ UST)
      - local cho 3 sự kiện: Terra (UST), SVB (USDC), USDe-Binance
  * Permutation: xáo theo KHỐI 24 giờ (trong từng coin, mỗi hàng nhận giá trị từ một khối khác theo vị trí trong khối), 10 lần lặp,
    chỉ số = mức giảm PR-AUC; mức nhóm (6 nhóm) và mức đặc trưng (top-20 theo SHAP trên fold đại diện); M2 và M1.
  * Fold đại diện (quy tắc đặt TRƯỚC khi xem kết quả, ghi vào đầu ra): fold có nhiều CỤM dương nhất trong tập test;
    hòa => nhiều hàng dương test hơn; hòa nữa => fold đứng trước.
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
from train_v2.classic.logit_model import LogisticModel  # noqa: E402
from train_v2.common import groups as G  # noqa: E402
from train_v2.common import paths  # noqa: E402
from train_v2.common.folds import make_folds, row_clusters, validate_folds  # noqa: E402
from train_v2.common.runner import META_COLS, run_folds  # noqa: E402

# hằng số lặp lại từ train_v2/pipeline/stages.py (không import stages để khỏi kéo torch/graph khi chỉ cần giải thích)
SCOPES = {"from2021": "2021-01-01", "full": None}
COIN_TYPE = {"USDC": "fiat_backed", "USDT": "fiat_backed", "DAI": "crypto_collateralized", "LUSD": "crypto_collateralized",
             "FRAX": "hybrid_algorithmic", "USDe": "synthetic", "UST": "failed_algorithmic"}

N_PERM = 10
TOP_K = 20
BLOCK_H = 24
PRIMARY = [("R_n1_1pct_down", 24)]
SUPPLEMENTARY = [("R_n1_1pct_down", 6), ("R_n1_1pct_up", 6), ("R_n1_1pct_up", 24)]
LOCAL_EVENTS = {  # tên -> (coin, từ, đến)  — cửa sổ chứa onset đã biết
    "Terra_UST": ("UST", "2022-05-01", "2022-05-31"),
    "SVB_USDC": ("USDC", "2023-03-08", "2023-03-14"),
    "USDe_Binance": ("USDe", "2025-10-09", "2025-10-12"),
}
LABEL = "EXPLAIN_S8 — SPEC §5C/§11, chạy sau S0–S7; chỉ để giải thích, không dùng chọn lại mô hình (SPEC §15)"


def cell_label(base: str, h: int) -> str:
    return f"{base}_{h}h"


# ------------------------------------------------------------------ giữ mô hình đã fit mà không đổi hành vi run_folds
def capturing(cls, store: dict):
    class C(cls):  # type: ignore[misc, valid-type]
        def fit(self, *a, **k):
            r = super().fit(*a, **k)
            store[self.seed] = r
            return r
    C.__name__ = cls.__name__
    C.probabilistic = getattr(cls, "probabilistic", True)
    return C


def pr_auc(y, s) -> float:
    return float(paths.load_eval_scoring().pr_auc(np.asarray(y), np.asarray(s)))


# ------------------------------------------------------------------ xáo theo khối 24h
def block_donor_index(coin: np.ndarray, ts: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Với mỗi hàng test trả về chỉ số hàng 'cho' giá trị. Trong từng coin: chia theo khối 24h, sắp khối theo thứ tự ngẫu nhiên rồi
    cho khối i nhận giá trị của khối kế tiếp (hoán vị vòng => không khối nào giữ nguyên); hàng thứ p của khối nhận hàng (p mod len) của khối cho.
    Trả về (idx, số_coin_không_xáo_được_vì_chỉ_có_1_khối)."""
    n = len(coin)
    idx = np.arange(n)
    t_ns = ts.astype("datetime64[ns]").astype("int64")
    skipped = 0
    for c in pd.unique(coin):
        rows = np.flatnonzero(coin == c)
        rows = rows[np.argsort(t_ns[rows], kind="stable")]
        b = (t_ns[rows] - t_ns[rows].min()) // (BLOCK_H * 3600 * 10**9)
        ub = np.unique(b)
        if len(ub) < 2:
            skipped += 1
            continue
        members = {u: rows[b == u] for u in ub}
        order = rng.permutation(ub)
        for i, u in enumerate(order):
            donor = members[order[(i + 1) % len(order)]]
            mine = members[u]
            idx[mine] = donor[np.arange(len(mine)) % len(donor)]
    return idx, skipped


# ------------------------------------------------------------------ chạy một ô
def run_cell(base: str, h: int, loader, out_root: Path, *, synthetic: bool, run_m1: bool, n_perm: int, log=print) -> dict:
    label = cell_label(base, h)
    odir = out_root / label
    odir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cell, gm = loader(base, h)
    cols = G.logo_sets(gm)["FULL"]
    sub = G.select_columns(cell, cols)
    feats = [c for c in sub.columns if c not in META_COLS]
    grp_of = {c: gm[c] for c in feats}
    groups = list(G.GROUPS)
    log(f"[{label}] {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(feats)} cột")

    # folds y hệt run1: Ctx.folds() rồi restrict_folds (cohort 'all' của S1)
    folds0 = make_folds(cell, "loeo", scope_start=SCOPES["from2021"])
    errs = validate_folds(cell, folds0)
    if errs:
        raise RuntimeError(f"validate_folds lỗi: {errs[:3]}")
    keep = np.ones(len(cell), bool)
    folds = G.restrict_folds(cell, folds0, keep)
    log(f"[{label}] {len(folds)} fold LOEO")

    # --- fit M2 (và M1) bằng chính run_folds của run1
    st2: dict = {}
    oof2 = run_folds(sub, folds, capturing(LGBMModel, st2), None, seed=paths.SEED)
    st1: dict = {}
    oof1 = run_folds(sub, folds, capturing(LogisticModel, st1), None, seed=paths.SEED) if run_m1 else None
    log(f"[{label}] đã fit xong ({time.time() - t0:.0f}s)")

    # --- kiểm tra tái tạo so với OOF đã lưu của run1
    repro = {"label": label, "synthetic": synthetic}
    if not synthetic:
        for name, oof in (("M2", oof2), ("M1", oof1)):
            if oof is None:
                continue
            f = REPO / "data" / "evaluation" / "train_v2" / "run1" / "S1_baselines" / label / "oof" / f"{name}.parquet"
            if not f.is_file():
                repro[name] = {"status": "NO_RUN1_OOF", "path": str(f)}
                continue
            old = pd.read_parquet(f)
            m = oof.merge(old, on=["fold_id", "row"], suffixes=("_new", "_old"))
            d = float(np.abs(m["score_new"] - m["score_old"]).max()) if len(m) else float("nan")
            pa_new, pa_old = pr_auc(oof["y"], oof["score"]), pr_auc(old["y"], old["score"])
            ok = (len(m) == len(old) == len(oof)) and abs(pa_new - pa_old) < 1e-3
            repro[name] = {"status": "REPRODUCED" if ok else "NOT_REPRODUCED", "n_new": int(len(oof)), "n_old": int(len(old)),
                           "n_matched": int(len(m)), "max_abs_score_diff": d, "pr_auc_new": pa_new, "pr_auc_old": pa_old}
            log(f"[{label}] kiểm tra tái tạo {name}: {repro[name]['status']} (PR-AUC {pa_new:.4f} vs run1 {pa_old:.4f}, max|Δscore|={d:.2e})")
    (odir / "repro_check.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- fold đại diện (quy tắc cố định trước)
    rid, _ = row_clusters(cell)
    y_all = cell["y"].to_numpy()
    fold_info = []
    for k, f in enumerate(folds):
        te = f.test_idx
        pos = te[y_all[te] == 1]
        fold_info.append(dict(k=k, fold_id=f.fold_id, n_test=int(len(te)), n_pos_test=int(len(pos)),
                              n_pos_clusters=int(len(set(rid[pos].tolist()) - {-1})), status=f.status))
    fi = pd.DataFrame(fold_info)
    rep_k = int(fi.sort_values(["n_pos_clusters", "n_pos_test", "k"], ascending=[False, False, True]).iloc[0]["k"])
    fi["representative"] = fi["k"] == rep_k
    fi.to_csv(odir / "folds.csv", index=False)
    log(f"[{label}] fold đại diện: {folds[rep_k].fold_id}")

    # --- SHAP (TreeSHAP chính xác)
    Xs, phis, meta_rows = [], [], []
    for k, f in enumerate(folds):
        m2 = st2.get(paths.SEED + k)
        if m2 is None:
            continue
        te = f.test_idx
        Xte = sub.iloc[te][feats]
        phi = m2.model.booster_.predict(Xte.to_numpy(dtype=np.float32), pred_contrib=True)[:, :-1].astype(np.float32)
        phis.append(phi)
        Xs.append(Xte.to_numpy(dtype=np.float32))
        meta_rows.append(pd.DataFrame({"k": k, "fold_id": f.fold_id, "row": te, "coin": cell["coin"].to_numpy()[te],
                                       "event_ts": cell["event_ts"].to_numpy()[te], "y": y_all[te]}))
    PHI = np.vstack(phis)
    XV = np.vstack(Xs)
    META = pd.concat(meta_rows, ignore_index=True)
    absphi = np.abs(PHI)
    ctype = META["coin"].map(COIN_TYPE).fillna("unknown").to_numpy()

    def imp_table(mask: np.ndarray) -> pd.Series:
        return pd.Series(absphi[mask].mean(axis=0) if mask.any() else np.full(len(feats), np.nan), index=feats)

    allm = np.ones(len(META), bool)
    posm = (META["y"] == 1).to_numpy()
    commonm = (META["coin"] != "UST").to_numpy()
    repm = (META["k"] == rep_k).to_numpy()
    feat_tab = pd.DataFrame({
        "group": [grp_of[c] for c in feats],
        "mean_abs_shap_all_rows": imp_table(allm).values,
        "mean_abs_shap_pos_rows": imp_table(posm).values,
        "mean_abs_shap_common": imp_table(commonm).values,
        "mean_abs_shap_rep_fold": imp_table(repm).values,
    }, index=feats)
    # hướng ảnh hưởng: tương quan hạng giữa giá trị đặc trưng và phi (chỉ hàng có giá trị)
    dirc = {}
    for j, c in enumerate(feats):
        v = XV[:, j]
        ok = ~np.isnan(v)
        if ok.sum() > 50 and np.nanstd(v[ok]) > 0:
            dirc[c] = float(pd.Series(v[ok]).rank().corr(pd.Series(PHI[ok, j]).rank()))
        else:
            dirc[c] = np.nan
    feat_tab["rank_corr_value_vs_shap"] = pd.Series(dirc)
    feat_tab["share_nan_in_test"] = np.isnan(XV).mean(axis=0)
    feat_tab = feat_tab.sort_values("mean_abs_shap_rep_fold", ascending=False)
    feat_tab.to_csv(odir / "shap_features.csv", index_label="feature")

    rows = []
    for gname, mask in (("all_rows", allm), ("pos_rows", posm), ("common_no_UST", commonm), ("rep_fold", repm)):
        s = imp_table(mask)
        tot = float(s.sum())
        for g in groups:
            v = float(s[[c for c in feats if grp_of[c] == g]].sum()) if any(grp_of[c] == g for c in feats) else 0.0
            rows.append(dict(subset=gname, group=g, sum_mean_abs_shap=v, share=v / tot if tot > 0 else np.nan))
    pd.DataFrame(rows).to_csv(odir / "shap_group.csv", index=False)

    rows = []
    for tname in sorted(set(ctype)):
        mk = ctype == tname
        s = imp_table(mk)
        tot = float(s.sum())
        for g in groups:
            cs = [c for c in feats if grp_of[c] == g]
            v = float(s[cs].sum()) if cs else 0.0
            rows.append(dict(coin_type=tname, n_rows=int(mk.sum()), n_pos_rows=int((posm & mk).sum()), group=g,
                             sum_mean_abs_shap=v, share=v / tot if tot > 0 else np.nan))
    pd.DataFrame(rows).to_csv(odir / "shap_group_by_coin_type.csv", index=False)

    # --- SHAP local cho 3 sự kiện
    loc_rows = []
    ts_all = pd.to_datetime(META["event_ts"], utc=True)
    ts_all_ns = ts_all.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    for name, (coin, a, b) in LOCAL_EVENTS.items():
        sel = np.flatnonzero((META["coin"] == coin).to_numpy() & posm & (ts_all_ns >= np.datetime64(a, "ns"))
                             & (ts_all_ns <= np.datetime64(b, "ns") + np.timedelta64(1, "D")))
        if len(sel) == 0:
            loc_rows.append(dict(event=name, status="KHÔNG CÓ HÀNG DƯƠNG của coin này trong ô này", feature=None))
            continue
        i = sel[np.argmin(ts_all_ns[sel])]  # hàng dương SỚM NHẤT = cơ hội cảnh báo sớm nhất
        order = np.argsort(-np.abs(PHI[i]))[:10]
        sc = float(st2[paths.SEED + int(META.loc[i, "k"])].predict_proba(sub.iloc[[int(META.loc[i, "row"])]][feats])[0])
        for r, j in enumerate(order, 1):
            loc_rows.append(dict(event=name, status="OK", coin=coin, event_ts=str(META.loc[i, "event_ts"]), fold_id=META.loc[i, "fold_id"],
                                 score_raw=sc, rank=r, feature=feats[j], group=grp_of[feats[j]], value=float(XV[i, j]),
                                 shap_logodds=float(PHI[i, j]), n_pos_rows_event=int(len(sel))))
        for g in groups:
            cs = [feats.index(c) for c in feats if grp_of[c] == g]
            loc_rows.append(dict(event=name, status="OK_GROUP", coin=coin, event_ts=str(META.loc[i, "event_ts"]), fold_id=META.loc[i, "fold_id"],
                                 score_raw=sc, rank=None, feature=f"[GROUP {g}]", group=g, value=np.nan,
                                 shap_logodds=float(PHI[i, cs].sum()), n_pos_rows_event=int(len(sel))))
    pd.DataFrame(loc_rows).to_csv(odir / "shap_local_events.csv", index=False)

    # --- permutation importance (khối 24h, N_PERM lần)
    top = list(feat_tab.index[:TOP_K])
    sets = {f"[GROUP {g}]": [c for c in feats if grp_of[c] == g] for g in groups if any(grp_of[c] == g for c in feats)}
    sets.update({c: [c] for c in top})
    ts_cell_ns = cell["event_ts"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    models = {"M2": st2}
    if run_m1:
        models["M1"] = st1
    perm_rows = []
    for mname, store in models.items():
        fold_data = []
        for k, f in enumerate(folds):
            m = store.get(paths.SEED + k)
            if m is None:
                continue
            te = f.test_idx
            Xte = sub.iloc[te][feats].reset_index(drop=True)
            fold_data.append((k, f, m, Xte, y_all[te], cell["coin"].to_numpy()[te], ts_cell_ns[te]))
        base_scores = [m.predict_proba(X) for (_, _, m, X, _, _, _) in fold_data]
        yv = np.concatenate([d[4] for d in fold_data])
        base_pooled = pr_auc(yv, np.concatenate(base_scores))
        base_fold = {d[0]: (pr_auc(d[4], s) if d[4].sum() >= 10 else np.nan) for d, s in zip(fold_data, base_scores)}
        acc = {nm: dict(pooled=[], rep=[], fold=[]) for nm in sets}
        skipped_total = 0
        for r in range(n_perm):
            perm_scores = {nm: [] for nm in sets}
            for d, _bs in zip(fold_data, base_scores):
                k, f, m, X, y, coin, ts = d
                rng = np.random.default_rng(paths.SEED + 7919 * (k + 1) + 104729 * (r + 1))
                idx, sk = block_donor_index(coin, ts, rng)
                skipped_total += sk
                Xv = X.to_numpy()
                for nm, cs in sets.items():
                    Xp = X.copy()
                    ci = [X.columns.get_loc(c) for c in cs]
                    Xp.iloc[:, ci] = Xv[:, ci][idx]
                    perm_scores[nm].append(m.predict_proba(Xp))
            for nm in sets:
                pooled = pr_auc(yv, np.concatenate(perm_scores[nm]))
                acc[nm]["pooled"].append(base_pooled - pooled)
                per_fold = []
                for d, s in zip(fold_data, perm_scores[nm]):
                    b = base_fold[d[0]]
                    per_fold.append(b - pr_auc(d[4], s) if np.isfinite(b) else np.nan)
                acc[nm]["fold"].append(per_fold)
                acc[nm]["rep"].append(per_fold[[d[0] for d in fold_data].index(rep_k)] if rep_k in [d[0] for d in fold_data] else np.nan)
        kinds = {nm: ("group" if nm.startswith("[GROUP") else "feature") for nm in sets}
        for nm in sets:
            pooled = np.array(acc[nm]["pooled"], float)
            fold_arr = np.array(acc[nm]["fold"], float)  # (repeats, folds)
            fm = np.nanmean(fold_arr, axis=0)
            perm_rows.append(dict(model=mname, kind=kinds[nm], name=nm, n_cols=len(sets[nm]), baseline_pr_auc_pooled_raw=base_pooled,
                                  drop_pooled_mean=float(pooled.mean()), drop_pooled_sd=float(pooled.std(ddof=1)) if len(pooled) > 1 else np.nan,
                                  drop_rep_fold_mean=float(np.nanmean(acc[nm]["rep"])), drop_rep_fold_sd=float(np.nanstd(acc[nm]["rep"], ddof=1)) if n_perm > 1 else np.nan,
                                  n_folds_with_metric=int(np.isfinite(fm).sum()),
                                  drop_per_fold_mean_of_means=float(np.nanmean(fm)) if np.isfinite(fm).any() else np.nan,
                                  drop_per_fold_sd_between_folds=float(np.nanstd(fm, ddof=1)) if np.isfinite(fm).sum() > 1 else np.nan,
                                  n_repeats=n_perm, coins_not_permutable_total=int(skipped_total)))
        log(f"[{label}] permutation {mname}: xong ({time.time() - t0:.0f}s)")
    pd.DataFrame(perm_rows).to_csv(odir / "permutation.csv", index=False)

    meta = dict(label=LABEL, cell=label, rep_fold=folds[rep_k].fold_id, rep_rule="max cụm dương test; hòa: nhiều hàng dương test; hòa: fold trước",
                n_folds=len(folds), n_rows_test_total=int(len(META)), n_pos_test_total=int(posm.sum()), n_perm=n_perm, block_h=BLOCK_H,
                top_k=TOP_K, shap_method="LightGBM pred_contrib (TreeSHAP chính xác, log-odds, trước Platt)",
                permutation_metric="mức giảm PR-AUC trên điểm thô (chưa Platt); pooled qua fold và theo fold",
                xy_sha256=cell.attrs.get("xy_sha256"), allowlist_sha256=cell.attrs.get("allowlist_sha256"), seed=paths.SEED,
                seconds=round(time.time() - t0, 1), repro=repro)
    (odir / "META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default="primary", choices=["primary", "all"], help="primary = ô chính 1%%/24h/down (SPEC §5D); all = thêm 3 ô bổ sung")
    ap.add_argument("--skip-m1", action="store_true", help="bỏ M1 (nhanh hơn; SPEC yêu cầu cả M1 nên mặc định chạy)")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--out", default=str(REPO / "research" / "explain_s8" / "out"))
    ap.add_argument("--synthetic", action="store_true", help="dữ liệu GIẢ để kiểm đường ống (không phải kết quả)")
    ap.add_argument("--days", type=int, default=700, help="chỉ cho --synthetic")
    a = ap.parse_args()

    if a.synthetic:
        from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell
        gm = {c: g for c, g in SYNTH_GROUP_MAP.items() if g != "N"}

        def loader(base, h):
            return make_synth_cell(n_days=a.days, horizon_h=h, base=base, seed=paths.SEED + (0 if base.endswith("_down") else 1)), gm
        out_root = Path(a.out + "_SYNTHETIC")
    else:
        from train_v2.common.cell_loader import load_cell, read_allowlist
        al = read_allowlist()
        gm_real = G.group_map_from_allowlist(al)

        def loader(base, h):
            return load_cell(base, h, allowlist=al), gm_real
        out_root = Path(a.out)

    cells = PRIMARY + (SUPPLEMENTARY if a.cells == "all" else [])
    out_root.mkdir(parents=True, exist_ok=True)
    for base, h in cells:
        run_cell(base, h, loader, out_root, synthetic=a.synthetic, run_m1=not a.skip_m1, n_perm=a.n_perm)
    me = Path(__file__).read_bytes()
    (out_root / "SCRIPT_SHA256.txt").write_text(hashlib.sha256(me).hexdigest() + "\n" + LABEL + "\n", encoding="utf-8")
    print(f"XONG. Kết quả: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
