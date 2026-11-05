# -*- coding: utf-8 -*-
"""Lọc E_news_coverage_status, cohort has_dev, biến thể M0 đăng ký (D7, D8, D10, D11)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_v2.classic.rule_model import REGISTERED, RuleModel, rule_factory
from train_v2.common import cell_loader as CL
from train_v2.common import experiments as EX
from train_v2.common import groups as G
from train_v2.common import paths
from train_v2.common.folds import make_folds, validate_folds
from train_v2.common.make_synth_xy import make_synth_cell, make_synth_xy_parquet
from train_v2.metrics import aggregate as AG

ES = paths.load_eval_scoring()


# ------------------------------------------------------------------ E_news_coverage_status
@pytest.fixture(scope="module")
def synth_parquet(tmp_path_factory):
    p = tmp_path_factory.mktemp("xy") / "xy_synth.parquet"
    make_synth_xy_parquet(p, n_days=200)
    return p


@pytest.fixture(scope="module")
def draft_allowlist(tmp_path_factory, synth_parquet):
    import pyarrow.parquet as pq

    from train_v2.common.allowlist_rules import build_draft
    d = build_draft(synth_parquet)
    d["status"] = "FINAL"
    out = tmp_path_factory.mktemp("al") / "feature_allowlist.json"
    out.write_text(json.dumps(d), encoding="utf-8")
    return out


def test_loader_exposes_coverage_status_when_present(synth_parquet, draft_allowlist):
    cell = CL.load_cell("R_n1_1pct_down", 24, allowlist=draft_allowlist, path=synth_parquet)
    cov = cell.attrs.get("e_news_coverage_status")
    assert cov is not None and len(cov) == len(cell)
    assert set(np.unique(cov)) <= {"OK", "SOURCE_UNVERIFIED_GAP", "COIN_NOT_LAUNCHED", "OUTSIDE_NEWS_COVERAGE"}
    assert cell.attrs["e_news_filtered"] is False


def test_require_e_news_ok_drops_unverified_gap(synth_parquet, draft_allowlist):
    unf = CL.load_cell("R_n1_1pct_down", 24, allowlist=draft_allowlist, path=synth_parquet)
    flt = CL.load_cell("R_n1_1pct_down", 24, allowlist=draft_allowlist, path=synth_parquet, require_e_news_ok=True)
    cov_unf = unf.attrs["e_news_coverage_status"]
    assert (cov_unf != "OK").any()                                             # có hàng không-OK trong bản chưa lọc
    cov_flt = flt.attrs["e_news_coverage_status"]
    assert (cov_flt == "OK").all() and len(flt) < len(unf) and flt.attrs["e_news_filtered"] is True


def test_require_e_news_ok_raises_when_column_absent(synth_parquet, draft_allowlist, tmp_path):
    import pyarrow.parquet as pq

    df = pd.read_parquet(synth_parquet).drop(columns=["E_news_coverage_status"])
    q = tmp_path / "xy_no_cov.parquet"
    df.to_parquet(q, index=False)
    with pytest.raises(KeyError, match="E_news_coverage_status"):
        CL.load_cell("R_n1_1pct_down", 24, allowlist=draft_allowlist, path=q, require_e_news_ok=True)
    # không bật filter vẫn chạy được
    cell = CL.load_cell("R_n1_1pct_down", 24, allowlist=draft_allowlist, path=q)
    assert cell.attrs["e_news_coverage_status"] is None


def test_require_e_news_ok_all_filtered_out_raises(synth_parquet, draft_allowlist, tmp_path):
    df = pd.read_parquet(synth_parquet)
    df["E_news_coverage_status"] = "OUTSIDE_NEWS_COVERAGE"
    q = tmp_path / "xy_no_ok.parquet"
    df.to_parquet(q, index=False)
    with pytest.raises(ValueError, match="Không còn hàng elig"):
        CL.load_cell("R_n1_1pct_down", 24, allowlist=draft_allowlist, path=q, require_e_news_ok=True)


# ------------------------------------------------------------------ D7: biến thể M0 đã đăng ký
def test_m0_variants_registered():
    assert set(REGISTERED) == {"M0", "M0_dir_down", "M0_dir_up"}
    assert REGISTERED["M0"]["transform"] == "abs"
    assert REGISTERED["M0_dir_down"]["transform"] == "neg"
    assert REGISTERED["M0_dir_up"]["transform"] == "pos"


def test_rule_factory_builds_prewired_variant():
    with pytest.raises(KeyError):
        rule_factory("M9")
    F = rule_factory("M0_dir_down")
    assert F.__name__ == "Rule_M0_dir_down"
    X = pd.DataFrame({"A_dev_signed": [-0.01, 0.02, np.nan], "other": [0, 0, 0]})
    m = F(0).fit(X, np.array([1, 0, 0]), None, None, {})
    assert m.name == "M0_dir_down" and m.cfg["transform"] == "neg"
    p = m.predict_proba(X)
    assert p[0] == pytest.approx(0.01) and p[1] == pytest.approx(-0.02) and p[2] == -1.0        # thiếu => không bắn
    # cfg bổ sung do runner truyền vẫn áp được
    m2 = F(0).fit(X, np.array([1, 0, 0]), None, None, {"transform": "abs"})
    assert m2.cfg["transform"] == "neg"                                                        # biến thể đăng ký ưu tiên


def test_m0_dir_down_catches_down_better_than_abs_on_down_label():
    # dữ liệu: nhãn=1 khi dev âm sâu (down); dev dương không phải là dương
    r = np.random.default_rng(0)
    n = 2000
    dev = r.normal(0, 0.005, n)
    y = (dev < -0.01).astype(int)
    mpos = r.random(n) < 0.3  # thêm dương lạc
    dev2 = dev.copy(); dev2[mpos] = +0.02 + r.normal(0, 0.002, int(mpos.sum()))
    X = pd.DataFrame({"A_dev_signed": dev2, "other": 0.0})
    m_abs = RuleModel().fit(X, y, None, None, {"transform": "abs"})
    m_neg = RuleModel().fit(X, y, None, None, {"transform": "neg"})
    pr_abs = ES.pr_auc(y, m_abs.predict_proba(X))
    pr_neg = ES.pr_auc(y, m_neg.predict_proba(X))
    assert pr_neg > pr_abs                                                                      # neg cho chiều down tốt hơn abs


# ------------------------------------------------------------------ D8: cohort has_dev
@pytest.fixture(scope="module")
def world():
    cell = make_synth_cell(n_days=700, horizon_h=24)
    return cell, make_folds(cell, "loeo")


def test_rows_with_column_not_na_builds_mask(world):
    cell, _ = world
    mask = G.rows_with_column_not_na(cell, "A_dev_signed")
    assert mask.dtype == bool and len(mask) == len(cell)
    assert np.array_equal(mask, cell["A_dev_signed"].notna().to_numpy())
    with pytest.raises(KeyError):
        G.rows_with_column_not_na(cell, "nope")


def test_run_feature_set_accepts_row_mask_and_validates(world):
    from train_v2.classic.lgbm_model import LGBMModel
    cell, folds = world
    mask = G.rows_with_column_not_na(cell, "A_dev_signed")
    cols = G.single_source_sets({c: g for c, g in __import__("train_v2.common.make_synth_xy", fromlist=["SYNTH_GROUP_MAP"]).SYNTH_GROUP_MAP.items() if g != "N"})["S1"]
    r = EX.run_feature_set(cell, folds, LGBMModel, cols, events=cell.attrs["events"], horizon_h=24,
                           n_boot=10, cfg=dict(n_estimators=20), row_mask=mask)
    assert r["status"] == "OK"
    # mọi hàng OOF phải có dev không NaN
    rows = r["oof"]["row"].to_numpy()
    assert cell["A_dev_signed"].notna().to_numpy()[rows].all()
    with pytest.raises(ValueError, match="cùng độ dài"):
        EX.run_feature_set(cell, folds, LGBMModel, cols, events=cell.attrs["events"], horizon_h=24,
                           n_boot=5, row_mask=mask[:-1])


def test_cohort_has_dev_fair_vs_m0(world):
    """D8: báo M1/M2 trên cohort "A_dev_signed không NaN" để so với M0 công bằng (M0 không bắn khi NaN)."""
    from train_v2.classic.lgbm_model import LGBMModel
    cell, folds = world
    mask = G.rows_with_column_not_na(cell, "A_dev_signed")
    ev = cell.attrs["events"]
    cols = [c for c in cell.columns if c in ("A_zscore", "A_gap_abs", "A_imb", "A_dev_signed")]
    r_all = EX.run_feature_set(cell, folds, LGBMModel, cols, events=ev, horizon_h=24, n_boot=10, cfg=dict(n_estimators=20))
    r_cov = EX.run_feature_set(cell, folds, LGBMModel, cols, events=ev, horizon_h=24, n_boot=10, cfg=dict(n_estimators=20), row_mask=mask)
    # không bị crash và cohort khác nhau => số hàng khác nhau
    assert r_all["status"] == "OK" and r_cov["status"] == "OK"
    assert len(r_cov["oof"]) < len(r_all["oof"]) or int(mask.sum()) == len(cell)
