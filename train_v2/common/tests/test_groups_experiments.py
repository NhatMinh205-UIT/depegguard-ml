# -*- coding: utf-8 -*-
"""Nhóm nguồn, tập cột (S/LOGO/ladder), cohort theo coin, thu hẹp fold và chạy một tập cột."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_v2.classic.lgbm_model import LGBMModel
from train_v2.common import experiments as EX
from train_v2.common import groups as G
from train_v2.common.folds import make_folds, validate_folds
from train_v2.common.interfaces import Model
from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def real_allowlist():
    return json.loads((REPO / "configs" / "feature_allowlist.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def world():
    cell = make_synth_cell(n_days=700, horizon_h=24)
    return cell, make_folds(cell, "loeo")


# ------------------------------------------------------------------ nhóm theo allowlist thật (chỉ tên cột)
def test_real_allowlist_maps_every_column_to_one_spec_group(real_allowlist):
    gm = G.group_map_from_allowlist(real_allowlist)
    assert len(gm) == len(real_allowlist["features"]) + len(real_allowlist["missing_flags"]) == 178
    assert set(gm.values()) == set(G.GROUPS)
    assert not any(c.startswith(("A_cexdex_now_",)) for c in gm)
    by = G.columns_by_group(gm)
    assert sum(len(v) for v in by.values()) == len(gm)                      # mỗi cột đúng một nhóm
    # cờ _missing đi cùng nhóm của feature gốc
    for f in real_allowlist["missing_flags"]:
        stem = f[: -len("_missing")]
        if stem in gm:
            assert gm[f] == gm[stem], f


def test_unmapped_column_raises(real_allowlist):
    bad = json.loads(json.dumps(real_allowlist))
    bad["group_of"][bad["features"][0]] = "?"
    with pytest.raises(ValueError, match="không thuộc nhóm"):
        G.group_map_from_allowlist(bad)


def test_set_identities_from_spec(real_allowlist):
    for gm in (G.group_map_from_allowlist(real_allowlist), {k: v for k, v in SYNTH_GROUP_MAP.items() if v != "N"}):
        ss, lg, ld = G.single_source_sets(gm), G.logo_sets(gm), G.ladder_sets(gm)
        singles = [set(ss[k]) for k in ("S1", "S2", "S3", "S4", "S5", "S6")]
        assert sum(len(s) for s in singles) == len(set().union(*singles))   # S1…S6 đôi một rời nhau
        assert set().union(*singles) == set(ss["S_FULL"]) == set(gm)        # hợp = FULL
        assert set(ld["L5"]) == set(lg["FULL_MINUS_E_news"])                # L5 ≡ FULL bỏ tin (SPEC §5B/§5E)
        assert set(ld["L6"]) == set(lg["FULL"]) and set(ld["L1"]) == set(ss["S1"])
        for g in G.GROUPS:
            assert set(lg[f"FULL_MINUS_{g}"]) == set(gm) - set(G.columns_by_group(gm)[g])
        sizes = [len(ld[k]) for k in ("L1", "L2", "L3", "L4", "L5", "L6")]
        assert sizes == sorted(sizes) and len(set(sizes)) == 6              # bậc cộng dồn tăng chặt


def test_synth_noise_group_only_in_full():
    ss = G.single_source_sets(SYNTH_GROUP_MAP)
    noise = {c for c, g in SYNTH_GROUP_MAP.items() if g == "N"}
    assert noise <= set(ss["S_FULL"]) and not any(noise & set(ss[k]) for k in ("S1", "S2", "S3", "S4", "S5", "S6"))


# ------------------------------------------------------------------ chọn cột, cohort, thu hẹp fold
def test_select_columns_keeps_order_attrs_and_blocks_bad_input(world):
    cell, _ = world
    sub = G.select_columns(cell, ["B_flow_net", "A_zscore"])
    assert (sub["coin"].to_numpy() == cell["coin"].to_numpy()).all() and sub.attrs["horizon_h"] == cell.attrs["horizon_h"]
    assert set(sub.columns) == {"coin", "event_ts", "y", "onset_ts", "A_zscore", "B_flow_net"}
    with pytest.raises(KeyError):
        G.select_columns(cell, ["nope"])
    with pytest.raises(ValueError, match="meta"):
        G.select_columns(cell, ["y"])


def test_eligible_coins_follow_spec_zero_percent_rule(world):
    cell, _ = world
    by = G.columns_by_group(SYNTH_GROUP_MAP)
    assert G.eligible_coins(cell, by["D"]) == ["USDC", "USDT"]                      # D reserve chỉ USDC/USDT
    assert set(G.eligible_coins(cell, by["C"])) == {"USDC", "USDT", "DAI", "USDe"} & set(cell["coin"].unique())  # UST/FRAX/LUSD không có C
    assert set(G.eligible_coins(cell, by["A"])) == set(cell["coin"].unique())
    assert G.common_coins(cell, {k: v for k, v in SYNTH_GROUP_MAP.items() if v != "N"}) == ["USDC", "USDT"]


def test_restrict_folds_keeps_design_and_validates(world):
    cell, folds = world
    keep = cell["coin"].isin(["USDC", "USDT"]).to_numpy()
    rf = G.restrict_folds(cell, folds, keep)
    assert 0 < len(rf) <= len(folds)
    for f in rf:
        for a in (f.train_idx, f.val_idx, f.test_idx):
            assert keep[a].all()
        assert f.meta["restricted"] is True
    assert validate_folds(cell, rf) == []                                          # không phá ràng buộc chia
    with pytest.raises(ValueError, match="độ dài"):
        G.restrict_folds(cell, folds, keep[:-1])
    orig = {f.fold_id: f for f in folds}
    for f in rf:                                                                    # chỉ thu hẹp, không thêm hàng
        assert set(f.test_idx) <= set(orig[f.fold_id].test_idx) and set(f.train_idx) <= set(orig[f.fold_id].train_idx)


# ------------------------------------------------------------------ chạy một tập cột
class _Spy(LGBMModel):
    seen: list = []

    def fit(self, X_train, y_train, X_val, y_val, cfg):
        _Spy.seen.append(list(X_train.columns))
        return super().fit(X_train, y_train, X_val, y_val, cfg)


def test_model_sees_only_the_requested_columns(world):
    cell, folds = world
    cols = G.single_source_sets(SYNTH_GROUP_MAP)["S2"]
    _Spy.seen = []
    r = EX.run_feature_set(cell, folds, _Spy, cols, events=cell.attrs["events"], horizon_h=24, n_boot=10, cfg=dict(n_estimators=20))
    assert r["status"] == "OK" and _Spy.seen and all(s == sorted(cols) or set(s) == set(cols) for s in _Spy.seen)
    assert all(not (set(s) & {"A_zscore", "N_noise_1", "y", "coin"}) for s in _Spy.seen)


def test_signal_source_beats_pure_noise(world):
    cell, folds = world
    ss = G.single_source_sets(SYNTH_GROUP_MAP)
    noise = sorted(c for c, g in SYNTH_GROUP_MAP.items() if g == "N")
    ev = cell.attrs["events"]
    a = EX.run_feature_set(cell, folds, LGBMModel, ss["S1"], events=ev, horizon_h=24, n_boot=10, cfg=dict(n_estimators=60))
    n = EX.run_feature_set(cell, folds, LGBMModel, noise, events=ev, horizon_h=24, n_boot=10, cfg=dict(n_estimators=60))
    pa, pn = a["aggregate"]["metrics"]["pr_auc"]["point"], n["aggregate"]["metrics"]["pr_auc"]["point"]
    prev = a["aggregate"]["metrics"]["prevalence"]["point"]
    assert pa > 4 * prev and pn < 2.5 * prev and pa > 2 * pn                        # nhiễu thuần không thắng nguồn có tín hiệu


def test_cohort_run_uses_only_eligible_coins_and_full_events(world):
    cell, folds = world
    cols = G.single_source_sets(SYNTH_GROUP_MAP)["S4"]
    coins = G.eligible_coins(cell, cols)
    r = EX.run_feature_set(cell, folds, LGBMModel, cols, events=cell.attrs["events"], horizon_h=24, n_boot=10,
                           cfg=dict(n_estimators=20), coins=coins)
    if r["status"] == "OK":
        assert set(r["oof"]["coin"].unique()) <= set(coins) == {"USDC", "USDT"}
        assert r["aggregate"]["meta"]["n_events_total"] == len(cell.attrs["events"])   # cụm hệ thống không đổi theo cohort
        assert r["dropped_coins"] == sorted(set(cell["coin"].unique()) - set(coins))


def test_blocked_paths_are_reported_not_silenced(world, monkeypatch):
    cell, folds = world
    cols = G.single_source_sets(SYNTH_GROUP_MAP)["S1"]
    r = EX.run_feature_set(cell, folds, LGBMModel, cols, events=cell.attrs["events"], horizon_h=24, n_boot=5, coins=[])
    assert r["status"] == "BLOCKED_NO_COIN"

    def boom(*a, **k):
        raise RuntimeError("Không fold nào chạy được")
    monkeypatch.setattr(EX, "run_folds", boom)
    r = EX.run_feature_set(cell, folds, LGBMModel, cols, events=cell.attrs["events"], horizon_h=24, n_boot=5)
    assert r["status"] == "BLOCKED_NO_FOLD" and "fold" in r["reason"]


def test_results_table_shapes(world):
    cell, folds = world
    ss = G.single_source_sets(SYNTH_GROUP_MAP)
    res = {k: EX.run_feature_set(cell, folds, LGBMModel, ss[k], events=cell.attrs["events"], horizon_h=24, n_boot=8,
                                 cfg=dict(n_estimators=20)) for k in ("S1", "S_FULL")}
    res["BAD"] = dict(status="BLOCKED_NO_FOLD", reason="x", n_cols=0, coins=[])
    t = EX.results_table(res)
    assert list(t["set"]) == ["S1", "S_FULL", "BAD"] and t.loc[2, "status"] == "BLOCKED_NO_FOLD"
    assert t.loc[0, "pr_auc_lo"] <= t.loc[0, "pr_auc"] <= t.loc[0, "pr_auc_hi"] or np.isnan(t.loc[0, "pr_auc_lo"])
