# -*- coding: utf-8 -*-
"""aggregate_oof / compare_oof trên OOF dựng tay có đáp án biết trước, cộng ca tiêm lỗi."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from train_v2.common import paths
from train_v2.metrics import aggregate as AG

ES = paths.load_eval_scoring()
T0 = pd.Timestamp("2022-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
NB = 200  # n_boot cho test (SPEC dùng 1000; hàm mặc định vẫn là 1000)


def build(clusters, *, horizon=6, coins=("A", "B", "C"), score_fn=None, theta=0.5, theta5=0.4, state_h=12,
          bg=None, window_days=7):
    """clusters: list các cụm; mỗi cụm là list (coin, onset_hour). Mỗi cụm là một fold; hàng của MỌI coin trong ±7 ngày.
    y=1 ở hàng t có onset của chính coin đó trong (t, t+horizon]; hàng trong `state_h` giờ sau onset bị bỏ (như elig)."""
    rows, events = [], []
    rid = 0
    for ci, cl in enumerate(clusters):
        f, l = min(h for _, h in cl), max(h for _, h in cl)
        lo, hi = f - window_days * 24, l + window_days * 24
        on = {}
        for c, h in cl:
            on.setdefault(c, []).append(h)
            events.append((c, T0 + h * HOUR))
        for c in coins:
            for h in range(lo, hi + 1):
                ons = on.get(c, [])
                if any(0 <= h - o < state_h for o in ons):
                    continue
                nxt = [o for o in ons if 0 < o - h <= horizon]
                rows.append(dict(fold_id=f"c{ci}", row=rid, coin=c, event_ts=T0 + h * HOUR, y=int(bool(nxt)),
                                 onset_ts=(T0 + nxt[0] * HOUR) if nxt else pd.NaT))
                rid += 1
    if bg:
        for c in bg["coins"]:
            for h in range(bg["start"], bg["start"] + bg["n"]):
                rows.append(dict(fold_id="bg", row=rid, coin=c, event_ts=T0 + h * HOUR, y=0, onset_ts=pd.NaT))
                rid += 1
    d = pd.DataFrame(rows)
    d["theta"], d["theta5"], d["calibrated"], d["val_has_pos"] = theta, theta5, True, True
    rng = np.random.default_rng(1)
    if score_fn is None:
        d["score"] = np.where(d["y"] == 1, 0.8, 0.1) + rng.uniform(-0.01, 0.01, len(d))
    else:
        d["score"] = score_fn(d, rng)
    if bg and "alert_fn" in bg:
        m = (d["fold_id"] == "bg").to_numpy()
        d.loc[m, "score"] = np.where(bg["alert_fn"](np.arange(m.sum())), 0.9, 0.1)
    ev = pd.DataFrame(events, columns=["coin", "onset_ts"])
    return d, ev


CL = [[("A", 24 * 20), ("B", 24 * 20 + 10)], [("A", 24 * 60)], [("C", 24 * 100)], [("B", 24 * 140)], [("A", 24 * 180), ("C", 24 * 180 + 5)]]


# ------------------------------------------------------------------ đáp án biết trước
def test_perfect_scores():
    d, ev = build(CL, horizon=6)
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=NB)
    m = r["metrics"]
    assert m["pr_auc"]["point"] == pytest.approx(1.0) and m["roc_auc"]["point"] == pytest.approx(1.0)
    assert m["event_recall_fpr1"]["point"] == 1.0 and m["recall_rows_fpr1"]["point"] == 1.0
    assert m["precision_fpr1"]["point"] == 1.0 and m["fpr_realized_fpr1"]["point"] == 0.0
    assert m["lead_time_median_fpr1"]["point"] == pytest.approx(6.0)  # cảnh báo đầu ở onset-6h
    assert r["meta"]["n_events_evaluable"] == 7 and r["meta"]["n_clusters_pos"] == 5
    assert m["brier"]["point"] < 0.05 and m["ece"]["point"] < 0.2


def test_pr_auc_point_equals_frozen_function():
    d, ev = build(CL, horizon=6, score_fn=lambda d, rng: rng.uniform(0, 1, len(d)))
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=20)
    assert r["metrics"]["pr_auc"]["point"] == ES.pr_auc(d["y"], d["score"])


def test_random_scores_near_prevalence_and_reversed_low():
    d, ev = build(CL, horizon=6, score_fn=lambda d, rng: rng.uniform(0, 1, len(d)))
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=20)
    prev = r["metrics"]["prevalence"]["point"]
    assert r["metrics"]["pr_auc"]["point"] < 4 * prev and 0.4 < r["metrics"]["roc_auc"]["point"] < 0.6
    d2, _ = build(CL, horizon=6, score_fn=lambda d, rng: np.where(d["y"] == 1, 0.1, 0.8) + rng.uniform(-0.01, 0.01, len(d)))
    r2 = AG.aggregate_oof(d2, ev, horizon_h=6, n_boot=20)
    assert r2["metrics"]["pr_auc"]["point"] < prev * 1.5 and r2["metrics"]["roc_auc"]["point"] < 0.05


def test_hand_computed_operating_point():
    # 1 cụm, coin A onset ở giờ 400, horizon 4 => 4 hàng dương. Chỉ cảnh báo 2 trong 4 hàng dương và 3 hàng âm.
    d, ev = build([[("A", 400)]], horizon=4, coins=("A",))
    pos = d.index[d["y"] == 1].tolist(); neg = d.index[d["y"] == 0].tolist()
    d["score"] = 0.1
    d.loc[pos[:2], "score"] = 0.9      # TP=2
    d.loc[neg[:3], "score"] = 0.9      # FP=3
    r = AG.aggregate_oof(d, ev, horizon_h=4, n_boot=10)["metrics"]
    assert r["recall_rows_fpr1"]["point"] == pytest.approx(2 / 4)
    assert r["precision_fpr1"]["point"] == pytest.approx(2 / 5)
    assert r["fpr_realized_fpr1"]["point"] == pytest.approx(3 / len(neg))
    assert r["event_recall_fpr1"]["point"] == 1.0  # có ≥1 cảnh báo trên hàng dương của sự kiện
    # lead = hàng dương đầu tiên bị cảnh báo là onset-4h => 4h, nhưng nếu cảnh báo trên hàng âm sớm hơn 24h thì lead lớn hơn
    assert r["lead_time_median_fpr1"]["point"] >= 4.0


def test_alert_only_after_onset_gives_no_lead_and_no_detection():
    d, ev = build([[("A", 400)]], horizon=4, coins=("A",))
    d["score"] = 0.1
    after = d["event_ts"] > T0 + 400 * HOUR
    d.loc[after, "score"] = 0.9
    r = AG.aggregate_oof(d, ev, horizon_h=4, n_boot=10)["metrics"]
    assert r["event_recall_fpr1"]["point"] == 0.0 and np.isnan(r["lead_time_median_fpr1"]["point"])


def test_rows_without_theta_are_flagged_not_filled():
    d, ev = build(CL, horizon=6)
    d.loc[d["fold_id"] == "c1", "theta"] = np.nan
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10)
    assert r["flags"]["n_rows_without_theta"] == int((d["fold_id"] == "c1").sum())
    assert r["meta"]["n_events_evaluable"] == 7  # sự kiện vẫn được chấm PR-AUC; điểm vận hành bỏ hàng không có θ
    assert r["metrics"]["pr_auc"]["point"] == pytest.approx(1.0)


def test_false_alerts_outside_event_region_rate_and_episodes():
    # nền: 2 coin × 1440 giờ; cảnh báo mỗi 10 giờ (đợt đơn lẻ) => 10% hàng
    d, ev = build(CL, horizon=6, bg=dict(coins=["A", "B"], start=24 * 300, n=1440, alert_fn=lambda i: i % 10 == 0))
    m = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10)["metrics"]
    assert m["fa_rows_per_month_coin_fpr1"]["point"] == pytest.approx(0.1 * AG.HOURS_PER_MONTH, rel=0.02)
    assert m["fa_episodes_per_month_coin_fpr1"]["point"] == pytest.approx(m["fa_rows_per_month_coin_fpr1"]["point"], rel=0.05)
    # đợt 3 giờ liên tiếp => số đợt = số hàng / 3
    d, ev = build(CL, horizon=6, bg=dict(coins=["A"], start=24 * 300, n=1440, alert_fn=lambda i: (i % 12) < 3))
    m = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10)["metrics"]
    assert m["fa_episodes_per_month_coin_fpr1"]["point"] == pytest.approx(m["fa_rows_per_month_coin_fpr1"]["point"] / 3, rel=0.03)


def test_loeo_like_input_has_no_outside_region_hours():
    d, ev = build(CL, horizon=6)
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10)
    assert np.isnan(r["metrics"]["fa_rows_per_month_coin_fpr1"]["point"]) and r["flags"]["fa_outside_event_region_note"]


def test_negative_rows_within_7_days_belong_to_cluster_unit():
    d, ev = build(CL, horizon=6)
    P = AG._Prep(d, ev, horizon_h=6, probabilistic=True, exclude_lusd_only_clusters=False, lookback_h=24, event_region_days=7)
    assert P.U == 5 and (P.unit_id < AG._BG).all()  # 5 cụm, không có khối nền
    # mỗi fold LOEO ↔ một đơn vị
    for f in d["fold_id"].unique():
        assert len(np.unique(P.unit[(P.o["fold_id"] == f).to_numpy()])) == 1


# ------------------------------------------------------------------ bootstrap theo cụm
def test_cluster_bootstrap_is_wider_than_row_bootstrap_under_cluster_effect():
    """Tiêm lỗi (metrics/README #4): bootstrap theo hàng cho khoảng tin cậy hẹp bất thường khi chất lượng khác nhau theo cụm."""
    good = {"c0", "c2"}

    def sf(d, rng):
        s = rng.uniform(0, 1, len(d))
        perfect = np.where(d["y"] == 1, 0.8, 0.1) + rng.uniform(-0.01, 0.01, len(d))
        return np.where(d["fold_id"].isin(good), perfect, s)

    d, ev = build(CL, horizon=6, score_fn=sf)
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=400)["metrics"]["pr_auc"]
    rng = np.random.default_rng(0)
    y, s = d["y"].to_numpy(), d["score"].to_numpy()
    rows = [ES.pr_auc(y[i], s[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(150))]
    row_w = np.nanpercentile(rows, 97.5) - np.nanpercentile(rows, 2.5)
    assert (r["hi"] - r["lo"]) > 1.5 * row_w


def test_bootstrap_reproducible_and_seed_sensitive():
    d, ev = build(CL, horizon=6, score_fn=lambda d, rng: rng.uniform(0, 1, len(d)))
    a = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=60, seed=5)["metrics"]["pr_auc"]
    b = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=60, seed=5)["metrics"]["pr_auc"]
    c = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=60, seed=6)["metrics"]["pr_auc"]
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"]) and (a["lo"], a["hi"]) != (c["lo"], c["hi"])
    assert a["lo"] <= a["point"] <= a["hi"] or a["n_valid_boot"] < 60


def test_default_n_boot_is_1000():
    assert AG.N_BOOT == 1000


# ------------------------------------------------------------------ cờ và độ nhạy
def test_flags_insufficient_pos_and_power():
    d, ev = build([[("A", 24 * 20)], [("B", 24 * 60)]], horizon=1, coins=("A", "B"))
    r = AG.aggregate_oof(d, ev, horizon_h=1, n_boot=10)
    assert r["flags"]["power_status"] == "INSUFFICIENT_POWER" and r["flags"]["power_reasons"]
    assert set(r["flags"]["INSUFFICIENT_POS_FOLDS"]) == {"c0", "c1"}  # mỗi fold chỉ 1 hàng dương < 10
    assert (r["per_fold"]["n_events"] == 1).all()
    assert "chưa chắc cùng thang" in r["flags"]["scale_note"]


def test_enough_rows_and_clusters_is_ok():
    cl = [[("A", 24 * (20 + 40 * i))] for i in range(8)]
    d, ev = build(cl, horizon=24, coins=("A",))
    r = AG.aggregate_oof(d, ev, horizon_h=24, n_boot=10)
    assert r["flags"]["power_status"] == "OK" and r["flags"]["INSUFFICIENT_POS_FOLDS"] == []
    assert r["flags"]["mde_at_n_clusters_pos"] == pytest.approx(0.142, abs=0.001)


def test_mde_matches_spec_table():
    for n, v in {5: 0.179, 8: 0.142, 15: 0.104, 55: 0.054}.items():
        assert AG.mde(n) == pytest.approx(v, abs=0.002)


def test_exclude_lusd_only_clusters():
    cl = [[("LUSD", 24 * 20)], [("LUSD", 24 * 60)], [("A", 24 * 100), ("LUSD", 24 * 100 + 3)], [("B", 24 * 140)]]
    d, ev = build(cl, horizon=6, coins=("A", "B", "LUSD"))
    full = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10)
    sens = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10, exclude_lusd_only_clusters=True)
    assert full["flags"]["lusd_only_clusters"] == [0, 1]
    assert sens["meta"]["n_clusters_pos"] == 2 and full["meta"]["n_clusters_pos"] == 4  # cụm hỗn hợp (A+LUSD) được giữ
    assert sens["flags"]["n_rows_dropped_lusd"] == int(d["fold_id"].isin(["c0", "c1"]).sum())
    assert sens["flags"]["excluded_lusd_only"] and not full["flags"]["excluded_lusd_only"]


def test_probabilistic_false_skips_calibration():
    d, ev = build(CL, horizon=6, score_fn=lambda d, rng: np.where(d["y"] == 1, 8.0, 1.0))  # điểm luật, ngoài [0,1]
    r = AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10, probabilistic=False, )
    assert "brier" not in r["metrics"] and r["reliability"] is None
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        AG.aggregate_oof(d, ev, horizon_h=6, n_boot=10, probabilistic=True)


# ------------------------------------------------------------------ đầu vào hỏng phải bị chặn
def test_bad_inputs_raise():
    d, ev = build(CL, horizon=6)
    with pytest.raises(ValueError, match="trùng"):
        AG.aggregate_oof(pd.concat([d, d.iloc[:1]]), ev, horizon_h=6, n_boot=5)
    bad = d.copy(); bad.loc[0, "score"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        AG.aggregate_oof(bad, ev, horizon_h=6, n_boot=5)
    bad = d.copy(); bad.loc[0, "y"] = 2
    with pytest.raises(ValueError, match="y phải"):
        AG.aggregate_oof(bad, ev, horizon_h=6, n_boot=5)
    with pytest.raises(KeyError):
        AG.aggregate_oof(d.drop(columns=["theta"]), ev, horizon_h=6, n_boot=5)
    with pytest.raises(ValueError, match="không nằm trong `events`"):
        AG.aggregate_oof(d, ev.iloc[1:], horizon_h=6, n_boot=5)  # thiếu một onset trong events


# ------------------------------------------------------------------ so sánh ghép cặp + tam giác bằng chứng
def _pair(strong_for_b=False):
    a, ev = build(CL, horizon=6)
    b, _ = build(CL, horizon=6, score_fn=lambda d, rng: rng.uniform(0, 1, len(d)))
    return a, b, ev


def test_compare_perfect_vs_random():
    a, b, ev = _pair()
    r = AG.compare_oof(a, b, ev, horizon_h=6, n_boot=NB)
    assert r["deltas"]["d_pr_auc"]["point"] > 0.5 and r["triangle"]["a_effect"] and r["triangle"]["c_practical"]
    assert r["verdict"] in ("CONTRIBUTES", "WEAK_EVIDENCE") and not r["underpowered"]
    rev = AG.compare_oof(b, a, ev, horizon_h=6, n_boot=NB)
    assert rev["deltas"]["d_pr_auc"]["point"] < -0.5 and rev["verdict"] in ("NEGATIVE", "NO_EVIDENCE")


def test_compare_identical_is_no_evidence_and_no_lift():
    a, _, ev = _pair()
    r = AG.compare_oof(a, a.copy(), ev, horizon_h=6, n_boot=30, reference_is_rule=True)
    assert r["deltas"]["d_pr_auc"]["point"] == 0 and r["verdict"] == "NO_EVIDENCE" and r["NO_LIFT_OVER_RULE"] is True
    a, b, ev = _pair()
    assert AG.compare_oof(a, b, ev, horizon_h=6, n_boot=30, reference_is_rule=True)["NO_LIFT_OVER_RULE"] is False


def test_compare_small_delta_is_insufficient_power_not_a_win():
    """SPEC §8: Δ < MDE => INSUFFICIENT_POWER. Hai mô hình gần như bằng nhau, A hơn rất nhẹ."""
    def sf(eps):
        def f(d, rng):
            r = np.random.default_rng(7)
            return np.where(d["y"] == 1, 0.5 + eps, 0.5) + r.normal(0, 0.3, len(d))
        return f
    a, ev = build(CL, horizon=6, score_fn=lambda d, rng: np.clip(sf(0.1)(d, rng), 0, 1))
    b, _ = build(CL, horizon=6, score_fn=lambda d, rng: np.clip(sf(0.0)(d, rng), 0, 1))
    r = AG.compare_oof(a, b, ev, horizon_h=6, n_boot=NB)
    if abs(r["deltas"]["d_pr_auc"]["point"]) < r["mde"]:
        assert r["verdict"] in ("INSUFFICIENT_POWER", "NO_EVIDENCE")


def test_compare_rejects_mismatched_rows_or_labels():
    a, b, ev = _pair()
    with pytest.raises(ValueError, match="cùng tập hàng"):
        AG.compare_oof(a, b.iloc[1:], ev, horizon_h=6, n_boot=5)
    b2 = b.copy(); b2.loc[b2.index[3], "y"] = 1 - b2.loc[b2.index[3], "y"]
    with pytest.raises(ValueError, match="khác nhau ở y/coin"):
        AG.compare_oof(a, b2, ev, horizon_h=6, n_boot=5)


# ------------------------------------------------------------------ đường ống thật trên dữ liệu giả
def test_end_to_end_with_lightgbm_oof():
    pytest.importorskip("lightgbm")
    from train_v2.classic.lgbm_model import LGBMModel
    from train_v2.common.folds import make_folds
    from train_v2.common.make_synth_xy import make_synth_cell
    from train_v2.common.runner import run_folds

    cell = make_synth_cell(n_days=700, horizon_h=24)
    folds = make_folds(cell, "loeo")
    oof = run_folds(cell, folds, LGBMModel, dict(n_estimators=40))
    r = AG.aggregate_oof(oof, cell.attrs["events"], horizon_h=24, n_boot=60)
    assert r["metrics"]["pr_auc"]["point"] == ES.pr_auc(oof["y"], oof["score"])
    assert r["metrics"]["pr_auc"]["point"] > 5 * r["metrics"]["prevalence"]["point"]
    assert 0.0 < r["metrics"]["event_recall_fpr1"]["point"] <= 1.0
    assert r["meta"]["n_clusters_pos"] >= 3 and len(r["per_fold"]) == oof["fold_id"].nunique()
    # fold nhỏ vẫn nằm trong OOF gộp (D3-2)
    assert r["meta"]["n_rows"] == len(oof)
