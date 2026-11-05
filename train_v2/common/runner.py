# -*- coding: utf-8 -*-
"""
runner.py — chạy một mô hình qua các fold của MỘT ô (cell) và trả về dự đoán out-of-fold (OOF).

Quy trình mỗi fold (D2, D3): fit trên train -> điểm trên val -> hiệu chỉnh Platt (nếu val có hàng dương) ->
θ_alert = ngưỡng để FPR ≤ 1% trên hàng ÂM của val -> đóng băng -> chấm test. Không bao giờ fit thứ gì trên test.
Tổng hợp OOF + bootstrap theo cụm là việc của metrics/aggregate.py; ở đây chỉ có `summarize_oof` tối thiểu để chạy thử.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import paths

META_COLS = ("coin", "event_ts", "y", "onset_ts")
FPR_TARGET = 0.01


def feature_columns(cell: pd.DataFrame) -> list[str]:
    return [c for c in cell.columns if c not in META_COLS]


def _platt(score_val: np.ndarray, y_val: np.ndarray):
    """Trả về hàm hiệu chỉnh hoặc None nếu validation không có đủ hai lớp."""
    if y_val.sum() == 0 or y_val.sum() == len(y_val):
        return None
    from sklearn.linear_model import LogisticRegression

    z = np.log(np.clip(score_val, 1e-6, 1 - 1e-6) / (1 - np.clip(score_val, 1e-6, 1 - 1e-6)))[:, None]
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y_val)

    def f(s):
        zz = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))[:, None]
        return lr.predict_proba(zz)[:, 1]

    return f


def theta_from_val_negatives(score_val: np.ndarray, y_val: np.ndarray, fpr: float = FPR_TARGET) -> float:
    """Ngưỡng nhỏ nhất sao cho tỷ lệ hàng ÂM của validation có `score >= θ` không vượt `fpr`.
    Quy tắc cảnh báo ở mọi nơi là `score >= θ` (khớp eval_scoring.lead_time_hours). Dùng nextafter để điểm trùng
    (ties) không làm FPR vượt mục tiêu."""
    neg = np.asarray(score_val, float)[np.asarray(y_val) == 0]
    if len(neg) == 0:
        return float("nan")
    q = float(np.quantile(neg, 1.0 - fpr, method="higher"))
    return float(np.nextafter(q, np.inf))


def run_folds(
    cell: pd.DataFrame,
    folds: list,
    model_factory: Callable[[int], object],
    cfg: dict | None = None,
    *,
    seed: int = paths.SEED,
    permute_train_labels: bool = False,  # chỉ cho test "nhãn xáo trộn": kết quả phải tụt về ngẫu nhiên
) -> pd.DataFrame:
    """OOF: một hàng cho mỗi (fold, hàng test) với score (đã hiệu chỉnh nếu có), theta, y, coin, event_ts, onset_ts."""
    feats = feature_columns(cell)
    out = []
    for k, f in enumerate(folds):
        if len(f.train_idx) == 0 or len(f.test_idx) == 0:
            continue
        Xtr, ytr = cell.iloc[f.train_idx][feats], cell["y"].to_numpy()[f.train_idx]
        if permute_train_labels:
            ytr = np.random.default_rng(seed + k).permutation(ytr)
        if ytr.sum() == 0:
            continue  # không có hàng dương để học: bỏ qua fold (ghi nhận bên dưới)
        has_val = len(f.val_idx) > 0
        Xva = cell.iloc[f.val_idx][feats] if has_val else None
        yva = cell["y"].to_numpy()[f.val_idx] if has_val else None
        m0 = model_factory(seed + k)
        run_cfg = dict(cfg or {})
        if getattr(m0, "needs_meta", False):
            # mô hình cần (coin, event_ts, onset_ts) của hàng train (vd. late fusion chia khối thời gian bên trong).
            # Chỉ truyền meta của hàng TRAIN; không bao giờ truyền val/test.
            run_cfg["__meta_train"] = cell.iloc[f.train_idx][["coin", "event_ts", "onset_ts"]].reset_index(drop=True)
        if getattr(m0, "needs_context", False):
            # mô hình chuỗi/đồ thị cần ĐẶC TRƯNG (không nhãn) của các hàng quá khứ/đồng thời để dựng cửa sổ/đồ thị.
            # Không truyền nhãn. Cửa sổ ≤ 24h và embargo 24h bảo đảm hàng train không nhìn vào vùng test (xem seq/windows.py).
            if not (isinstance(cell.index, pd.RangeIndex) and cell.index.start == 0 and cell.index.step == 1):
                raise ValueError("needs_context yêu cầu cell.index = RangeIndex(0..n-1) để X.index là vị trí hàng")
            run_cfg["__context"] = dict(X=cell[feats], coin=cell["coin"].to_numpy(), event_ts=cell["event_ts"],
                                        train_pos=np.asarray(f.train_idx))
        m = m0.fit(Xtr, ytr, Xva, yva, run_cfg)
        s_val = m.predict_proba(Xva) if has_val else np.array([])
        # mô hình không xác suất (M0 luật) có `probabilistic=False`: không hiệu chỉnh Platt, θ lấy trên điểm thô
        cal = _platt(s_val, yva) if (has_val and getattr(m, "probabilistic", True)) else None
        if has_val and cal is not None:
            s_val = cal(s_val)  # θ tính trên điểm ĐÃ hiệu chỉnh của validation (không dùng test)
        theta = theta_from_val_negatives(s_val, yva) if has_val else float("nan")
        theta5 = theta_from_val_negatives(s_val, yva, 0.05) if has_val else float("nan")
        s_te_raw = m.predict_proba(cell.iloc[f.test_idx][feats])
        score = cal(s_te_raw) if cal is not None else s_te_raw
        t = cell.iloc[f.test_idx]
        out.append(pd.DataFrame({
            "fold_id": f.fold_id, "row": f.test_idx, "coin": t["coin"].to_numpy(), "event_ts": t["event_ts"].to_numpy(),
            "y": t["y"].to_numpy(), "onset_ts": t["onset_ts"].to_numpy(), "score": score, "theta": theta, "theta5": theta5,
            "calibrated": cal is not None, "val_has_pos": bool(has_val and yva.sum() > 0),
        }))
    if not out:
        raise RuntimeError("Không fold nào chạy được (train không có hàng dương?)")
    return pd.concat(out, ignore_index=True)


def summarize_oof(oof: pd.DataFrame) -> dict:
    """Tóm tắt TỐI THIỂU để chạy thử (không phải kết quả nghiên cứu): PR-AUC gộp so với tỷ lệ dương,
    recall theo sự kiện và FPR thực tại θ của từng fold. Báo cáo chính dùng metrics/aggregate.py (cluster bootstrap)."""
    ev = paths.load_eval_scoring()
    y, s = oof["y"].to_numpy(), oof["score"].to_numpy()
    prev = float(y.mean())
    pr = float(ev.pr_auc(y, s))
    alert = (oof["score"] >= oof["theta"]).to_numpy() & oof["theta"].notna().to_numpy()
    pos = oof[oof["y"] == 1].assign(alert=alert[oof["y"].to_numpy() == 1])
    per_event = pos.groupby(["coin", "onset_ts"])["alert"].any()
    neg_alert = alert[y == 0]
    return dict(
        n_rows=int(len(oof)), n_pos_rows=int(y.sum()), n_events=int(len(per_event)), prevalence=prev,
        pr_auc_pooled=pr, pr_auc_over_prevalence=pr / prev if prev > 0 else float("nan"),
        event_recall_at_theta=float(per_event.mean()) if len(per_event) else float("nan"),
        fpr_at_theta=float(neg_alert.mean()) if len(neg_alert) else float("nan"),
        n_folds=int(oof["fold_id"].nunique()),
        note="điểm giữa các fold chưa chắc cùng thang; chưa có khoảng tin cậy (cluster bootstrap ở metrics/aggregate.py)",
    )
