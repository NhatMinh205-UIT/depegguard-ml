# -*- coding: utf-8 -*-
"""LOGO và Ladder trên dữ liệu GIẢ: nhóm tín hiệu/nhiễu, lọc tin OK, hướng so sánh, trường hợp bị chặn."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train_v2.classic.logit_model import LogisticModel
from train_v2.classic.rule_model import RuleModel
from train_v2.common import ablation as AB
from train_v2.common import groups as G
from train_v2.common.folds import make_folds, validate_folds
from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell

REPO = Path(__file__).resolve().parents[3]
GM = {c: g for c, g in SYNTH_GROUP_MAP.items() if g != "N"}
NB = 40


@pytest.fixture(scope="module")
def world():
    cell = make_synth_cell(n_days=600, horizon_h=24)
    folds = make_folds(cell, "loeo")
    assert validate_folds(cell, folds) == []
    return cell, folds, cell.attrs["events"]


@pytest.fixture(scope="module")
def logo(world):
    cell, folds, ev = world
    return AB.run_logo(cell, folds, LogisticModel, GM, events=ev, horizon_h=24, n_boot=NB)


@pytest.fixture(scope="module")
def ladder(world):
    cell, folds, ev = world
    return AB.run_ladder(cell, folds, LogisticModel, GM, events=ev, horizon_h=24, n_boot=NB, rule_factory_l0=RuleModel)


# ------------------------------------------------------------------ news_ok_mask
def test_news_ok_mask_uses_attrs_and_marks_gap_rows(world):
    cell = world[0]
    m = AB.news_ok_mask(cell)
    assert m.dtype == bool and len(m) == len(cell)
    assert 0 < (~m).sum() < len(m) * 0.1          # dải SOURCE_UNVERIFIED_GAP của dữ liệu giả
    cov = np.asarray(cell.attrs["e_news_coverage_status"], dtype=object)
    assert (cov[m] == "OK").all() and (cov[~m] != "OK").all()


def test_news_ok_mask_filtered_missing_wrong_length_and_na(world):
    cell = world[0]
    c = cell.copy(); c.attrs = dict(cell.attrs, e_news_filtered=True)
    assert AB.news_ok_mask(c).all()
    c = cell.copy(); c.attrs = {k: v for k, v in cell.attrs.items() if k != "e_news_coverage_status"}
    with pytest.raises(KeyError, match="e_news_coverage_status"):
        AB.news_ok_mask(c)
    c = cell.copy(); c.attrs = dict(cell.attrs, e_news_coverage_status=np.array(["OK"] * 3, dtype=object))
    with pytest.raises(ValueError, match="độ dài"):
        AB.news_ok_mask(c)
    cov = pd.array(["OK", None, "OK"], dtype="string")
    c = cell.iloc[:3].copy(); c.attrs = dict(cell.attrs, e_news_coverage_status=cov)
    assert AB.news_ok_mask(c).tolist() == [True, False, True]   # NA không bao giờ được coi là OK


# ------------------------------------------------------------------ LOGO
def test_logo_structure_and_same_folds(logo):
    assert set(logo["sets"]) == {"FULL", "FULL_MINUS_A", "FULL_MINUS_B", "FULL_MINUS_C", "FULL_MINUS_D", "FULL_MINUS_E_macro", "FULL_MINUS_E_news"}
    assert {k for k in logo["results"] if k.endswith("@OK")} == {"FULL@OK", "FULL_MINUS_E_news@OK"}
    assert all(r["status"] == "OK" for r in logo["results"].values())
    assert set(logo["comparisons"]) == {f"FULL_vs_{k}" for k in logo["sets"] if k != "FULL"}
    base = logo["results"]["FULL"]["oof"][["fold_id", "row"]]
    for k in ("FULL_MINUS_A", "FULL_MINUS_C"):
        o = logo["results"][k]["oof"][["fold_id", "row"]]
        assert base.equals(o)                                                  # cùng fold, cùng hàng


def test_logo_signal_group_contributes_noise_groups_do_not(logo):
    cmp = logo["comparisons"]
    a = cmp["FULL_vs_FULL_MINUS_A"]
    assert a["status"] == "OK" and a["deltas"]["d_pr_auc"]["point"] > 0.1 and a["deltas"]["d_pr_auc"]["lo"] > 0
    assert a["verdict"] == "CONTRIBUTES"
    for g in ("C", "D", "E_macro"):
        c = cmp[f"FULL_vs_FULL_MINUS_{g}"]
        assert c["verdict"] != "CONTRIBUTES", g
        assert abs(c["deltas"]["d_pr_auc"]["point"]) < a["deltas"]["d_pr_auc"]["point"] / 3, g


def test_logo_news_comparison_uses_only_ok_rows(world, logo):
    cell = world[0]
    ok = AB.news_ok_mask(cell)
    c = logo["comparisons"]["FULL_vs_FULL_MINUS_E_news"]
    assert (c["set_a"], c["set_b"]) == ("FULL@OK", "FULL_MINUS_E_news@OK")
    for k in ("FULL@OK", "FULL_MINUS_E_news@OK"):
        assert ok[logo["results"][k]["oof"]["row"].to_numpy()].all()
    assert not ok[logo["results"]["FULL"]["oof"]["row"].to_numpy()].all()     # bản mọi hàng có hàng không-OK (mặt nạ có tác dụng)
    for g in ("A", "C"):                                                       # nhóm khác không bị lọc tin
        assert (logo["comparisons"][f"FULL_vs_FULL_MINUS_{g}"]["set_a"]) == "FULL"


# ------------------------------------------------------------------ Ladder
def test_ladder_structure_direction_and_l0(ladder):
    assert list(ladder["sets"]) == ["L1", "L2", "L3", "L4", "L5", "L6"]
    assert set(ladder["comparisons"]) == {"L1_vs_L0", "L2_vs_L1", "L3_vs_L2", "L4_vs_L3", "L5_vs_L4", "L6_vs_L5"}
    for k, c in ladder["comparisons"].items():
        assert c["status"] == "OK", k
    c = ladder["comparisons"]["L1_vs_L0"]
    assert c["deltas"]["d_pr_auc"]["point"] > 0.1 and c["NO_LIFT_OVER_RULE"] is False
    assert (ladder["comparisons"]["L2_vs_L1"]["set_a"], ladder["comparisons"]["L2_vs_L1"]["set_b"]) == ("L2", "L1")


def test_ladder_l6_vs_l5_only_on_ok_rows_and_l5_equals_full_minus_news(world, ladder, logo):
    cell = world[0]
    ok = AB.news_ok_mask(cell)
    c = ladder["comparisons"]["L6_vs_L5"]
    assert (c["set_a"], c["set_b"]) == ("L6@OK", "L5@OK") and "OK" in c["note"]
    for k in ("L5@OK", "L6@OK"):
        assert ok[ladder["results"][k]["oof"]["row"].to_numpy()].all()
    assert ladder["sets"]["L5"] == logo["sets"]["FULL_MINUS_E_news"]            # L5 ≡ FULL_MINUS_E_news (về tập cột)
    assert ladder["sets"]["L6"] == logo["sets"]["FULL"]
    # cùng tập cột + cùng hàng OK => cùng so sánh (LOGO E_news ≡ L6−L5)
    a, b = logo["comparisons"]["FULL_vs_FULL_MINUS_E_news"], c
    assert a["deltas"]["d_pr_auc"]["point"] == pytest.approx(b["deltas"]["d_pr_auc"]["point"], abs=1e-12)


def test_ladder_blocked_when_no_ok_rows_but_other_steps_still_run(world):
    cell, folds, ev = world
    c2 = cell.copy()
    c2.attrs = dict(cell.attrs, e_news_coverage_status=np.array(["OUTSIDE_NEWS_COVERAGE"] * len(cell), dtype=object))
    r = AB.run_ladder(c2, folds, LogisticModel, GM, events=ev, horizon_h=24, n_boot=10)
    assert r["comparisons"]["L6_vs_L5"]["status"] == "BLOCKED"
    assert r["results"]["L5@OK"]["status"].startswith("BLOCKED")
    assert r["comparisons"]["L2_vs_L1"]["status"] == "OK"                       # bước khác vẫn chạy
    t = AB.comparison_table(r["comparisons"])
    assert t.loc[t["comparison"] == "L6_vs_L5", "status"].iloc[0] == "BLOCKED"


def test_ladder_raises_if_coverage_info_absent(world):
    cell, folds, ev = world
    c2 = cell.copy()
    c2.attrs = {k: v for k, v in cell.attrs.items() if k != "e_news_coverage_status"}
    with pytest.raises(KeyError):
        AB.run_ladder(c2, folds, LogisticModel, GM, events=ev, horizon_h=24, n_boot=10)


def test_tables_have_expected_columns(logo, ladder):
    st, ct = AB.sets_table(ladder), AB.comparison_table(ladder["comparisons"])
    assert {"set", "status", "pr_auc", "coins"} <= set(st.columns)
    assert {"comparison", "d_pr_auc", "d_pr_lo", "d_pr_hi", "verdict", "mde", "note"} <= set(ct.columns)
    assert len(ct) == 6


# ------------------------------------------------------------------ allowlist thật (chỉ tên cột)
def test_real_allowlist_l5_equals_full_minus_news_and_l6_equals_full():
    al = json.loads((REPO / "configs" / "feature_allowlist.json").read_text(encoding="utf-8"))
    gm = G.group_map_from_allowlist(al)
    lad, lg = G.ladder_sets(gm), G.logo_sets(gm)
    assert lad["L5"] == lg["FULL_MINUS_E_news"] and lad["L6"] == lg["FULL"] and len(lg["FULL"]) == 178


# ------------------------------------------------------------------ script
def test_script_runs_and_writes_outputs(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import run_synth_logo_ladder as S

    rc = S.main(["--models", "M1", "--horizons", "24", "--days", "500", "--n-boot", "10", "--cohort", "all", "--out", str(tmp_path)])
    assert rc == 0
    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert man["synthetic"] is True and "KHÔNG PHẢI" in man["banner"]
    sets = pd.read_csv(tmp_path / "sets_table.csv")
    cmp = pd.read_csv(tmp_path / "comparisons_table.csv")
    assert {"logo", "ladder"} == set(sets["kind"])
    assert {"L6_vs_L5", "FULL_vs_FULL_MINUS_E_news"} <= set(cmp["comparison"])
    assert "DỮ LIỆU GIẢ" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_script_rejects_unknown_model():
    sys.path.insert(0, str(REPO / "scripts"))
    import run_synth_logo_ladder as S

    with pytest.raises(SystemExit):
        S.main(["--models", "M9"])
