# -*- coding: utf-8 -*-
"""Test load_cell trên XY GIẢ có tên cột giống XY thật. Không đọc dữ liệu thật."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from train_v2.common import allowlist_rules, cell_loader, paths
from train_v2.common.folds import make_folds, validate_folds
from train_v2.common.make_synth_xy import FEATURES, make_synth_xy_parquet

BASE = "R_n1_1pct_down"


@pytest.fixture(scope="module")
def xy(tmp_path_factory):
    d = tmp_path_factory.mktemp("xy")
    info = make_synth_xy_parquet(d / "xy_synth.parquet", n_days=400)
    return info["path"]


@pytest.fixture()
def allow(tmp_path, xy):
    """Allowlist FINAL cho dữ liệu giả: mọi FEATURES + 2 cờ thiếu."""
    al = dict(
        status="FINAL",
        features=list(FEATURES),
        missing_flags=["A_zscore_missing", "E_news_tone_missing"],
        group_of={c: c.split("_")[0] for c in FEATURES},
    )
    p = tmp_path / "allow.json"
    p.write_text(json.dumps(al), encoding="utf-8")
    return p


# ------------------------------------------------------------------ đường PASS
@pytest.mark.parametrize("h", [1, 6, 24])
def test_load_cell_basic(xy, allow, h):
    cell = cell_loader.load_cell(BASE, h, allowlist=allow, path=xy)
    assert cell.attrs["horizon_h"] == h
    assert set(cell["y"].unique()) <= {0, 1} and cell["y"].sum() > 0
    assert cell["event_ts"].dt.tz is not None
    # onset_ts có đúng ở hàng y=1, NaT ở hàng y=0, và nằm trong (t, t+h]
    pos = cell[cell["y"] == 1]
    assert pos["onset_ts"].notna().all() and cell.loc[cell["y"] == 0, "onset_ts"].isna().all()
    dt = (pos["onset_ts"] - pos["event_ts"]).dt.total_seconds() / 3600
    assert (dt > 0).all() and (dt <= h).all()
    # cột feature là float32, thiếu = NaN (không bị điền 0)
    for c in cell.attrs["feature_cols"]:
        assert cell[c].dtype == np.float32
    assert cell["D_reserve_chg"].isna().mean() > 0.5
    assert cell["C_maker_ratio"].isna().mean() > 0.5
    # cờ thiếu khớp với NaN gốc
    assert ((cell["A_zscore_missing"] == 1) == cell["A_zscore"].isna()).all()


def test_elig_filter_matches_rule(xy, allow):
    raw = pd.read_parquet(xy)
    cell = cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)
    e = raw[f"elig_{BASE}_24h"]
    assert len(cell) == int(e.sum())
    assert (raw.loc[e, f"y_onset_{BASE}_24h"] != -1).all()
    assert not raw.loc[e, f"ev_state_{BASE}"].any()


def test_events_attr_has_all_onsets_even_if_filtered_out(xy, allow):
    raw = pd.read_parquet(xy)
    cell = cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)
    n_on = int(raw[f"ev_onset_{BASE}"].sum())
    ev = cell.attrs["events"]
    assert len(ev) == n_on
    # hàng onset không nằm trong cell (vì ev_state) nhưng sự kiện vẫn có trong attrs
    key = set(zip(cell["coin"], cell["event_ts"]))
    assert sum((c, t) in key for c, t in zip(ev["coin"], ev["onset_ts"])) == 0


def test_end_to_end_folds_validate(xy, allow):
    cell = cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)
    folds = make_folds(cell, "loeo")
    assert len(folds) >= 2
    assert validate_folds(cell, folds) == []


def test_interfaces_load_cell_delegates(xy, allow, tmp_path, monkeypatch):
    """Chữ ký công khai chỉ (base, horizon); đường mặc định vẫn qua khóa GOLD + allowlist."""
    from train_v2.common.interfaces import load_cell

    monkeypatch.setattr(paths, "XY_V4_10_SHA256", paths.sha256_file(xy))
    monkeypatch.setattr(paths, "xy_path", lambda: xy)
    monkeypatch.setattr(cell_loader, "default_allowlist", lambda: allow)
    marker = tmp_path / "GOLD_V1_APPROVED.md"
    monkeypatch.setattr(cell_loader, "gold_marker", lambda: marker)
    with pytest.raises(PermissionError):  # chưa có GOLD
        load_cell(BASE, 6)
    marker.write_text(paths.XY_V4_10_SHA256, encoding="utf-8")
    assert load_cell(BASE, 6).attrs["horizon_h"] == 6


# ------------------------------------------------------------------ tiêm lỗi: phải bị chặn
def test_excluded_columns_never_loaded(xy, allow):
    cell = cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)
    assert not any(c in cell.columns for c in paths.EXCLUDED_FROM_MODEL)


def test_allowlist_with_forbidden_column_rejected(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps(dict(status="FINAL", features=["A_zscore", "A_cexdex_now_gap"])), encoding="utf-8")
    with pytest.raises(ValueError, match="bị cấm"):
        cell_loader.read_allowlist(p)


def test_allowlist_duplicate_rejected(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps(dict(status="FINAL", features=["A_zscore"], missing_flags=["A_zscore"])), encoding="utf-8")
    with pytest.raises(ValueError, match="trùng"):
        cell_loader.read_allowlist(p)


def test_draft_allowlist_rejected_unless_allowed(xy, tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps(dict(status="DRAFT_NEEDS_DECISION", features=["A_zscore"], needs_decision=[{"id": "x"}])), encoding="utf-8")
    with pytest.raises(PermissionError, match="chưa phải FINAL"):
        cell_loader.load_cell(BASE, 24, allowlist=p, path=xy)
    cell = cell_loader.load_cell(BASE, 24, allowlist=p, path=xy, allow_draft=True)
    assert cell.attrs["allowlist_status"].startswith("DRAFT")


def test_missing_allowlist_file(xy, tmp_path):
    with pytest.raises(FileNotFoundError):
        cell_loader.load_cell(BASE, 24, allowlist=tmp_path / "none.json", path=xy)


def test_bad_horizon(xy, allow):
    with pytest.raises(ValueError):
        cell_loader.load_cell(BASE, 12, allowlist=allow, path=xy)


def test_missing_feature_column(xy, tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps(dict(status="FINAL", features=["A_khong_ton_tai"])), encoding="utf-8")
    with pytest.raises(KeyError):
        cell_loader.load_cell(BASE, 24, allowlist=p, path=xy)


def test_non_numeric_feature_rejected(xy, tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps(dict(status="FINAL", features=["C_aave_status"])), encoding="utf-8")
    with pytest.raises(TypeError):
        cell_loader.load_cell(BASE, 24, allowlist=p, path=xy)


def test_gold_lock_blocks_real_xy(xy, allow, tmp_path, monkeypatch):
    """Coi file giả là 'XY thật' (đổi SHA kỳ vọng): không có marker => PermissionError; có marker => đọc được."""
    monkeypatch.setattr(paths, "XY_V4_10_SHA256", paths.sha256_file(xy))
    marker = tmp_path / "GOLD_V1_APPROVED.md"
    monkeypatch.setattr(cell_loader, "gold_marker", lambda: marker)
    with pytest.raises(PermissionError, match="GOLD_V1_APPROVED"):
        cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)
    marker.write_text("GOLD approved, sha256 khác\n", encoding="utf-8")  # có file nhưng sai hash
    with pytest.raises(PermissionError):
        cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)
    marker.write_text(f"GOLD_V1 APPROVED sha256={paths.XY_V4_10_SHA256}\n", encoding="utf-8")
    assert len(cell_loader.load_cell(BASE, 24, allowlist=allow, path=xy)) > 0


def test_default_path_requires_real_sha(allow, tmp_path, monkeypatch):
    """Không truyền path: file mặc định phải đúng SHA XY v4.10, nếu không dừng."""
    fake = tmp_path / "fake.parquet"
    make_synth_xy_parquet(fake, n_days=60)
    monkeypatch.setattr(paths, "xy_path", lambda: fake)
    with pytest.raises(RuntimeError, match="khác XY v4.10"):
        cell_loader.load_cell(BASE, 24, allowlist=allow)


def _rewrite(xy, tmp_path, fn):
    d = pd.read_parquet(xy)
    fn(d)
    out = tmp_path / "bad.parquet"
    d.to_parquet(out, index=False)
    return out


def test_label_without_onset_raises(xy, allow, tmp_path):
    def f(d):
        d[f"ev_onset_{BASE}"] = False  # nhãn y=1 nhưng không còn onset nào
    bad = _rewrite(xy, tmp_path, f)
    with pytest.raises(ValueError):
        cell_loader.load_cell(BASE, 24, allowlist=allow, path=bad)


def test_label_onset_too_far_raises(xy, allow, tmp_path):
    def f(d):
        i = d.index[(d[f"y_onset_{BASE}_6h"] == 1)][0]
        d.loc[i, f"y_onset_{BASE}_6h"] = 1
        # đẩy nhãn y=1 sang một hàng cách onset > 6h
        j = d.index[(d[f"elig_{BASE}_6h"]) & (d[f"y_onset_{BASE}_6h"] == 0) & (d["coin"] == d.loc[i, "coin"])][0]
        d.loc[j, f"y_onset_{BASE}_6h"] = 1
    bad = _rewrite(xy, tmp_path, f)
    with pytest.raises(ValueError):
        cell_loader.load_cell(BASE, 6, allowlist=allow, path=bad)


def test_elig_row_with_minus_one_raises(xy, allow, tmp_path):
    def f(d):
        i = d.index[d[f"elig_{BASE}_24h"]][5]
        d.loc[i, f"y_onset_{BASE}_24h"] = -1
    bad = _rewrite(xy, tmp_path, f)
    with pytest.raises(ValueError, match="không nhất quán"):
        cell_loader.load_cell(BASE, 24, allowlist=allow, path=bad)


# ------------------------------------------------------------------ allowlist_rules
def test_allowlist_rules_classification(xy):
    d = allowlist_rules.build_draft(xy)
    assert "A_cexdex_now_gap" in d["excluded"] and "A_cexdex_now_dev_abs" in d["excluded"]
    assert "A_zscore_available_time" in d["excluded"]
    assert "C_aave_status" in d["excluded"]
    assert "B_flow_net_source_quality_flag" in d["excluded"]
    assert "E_fred_age_h" in d["excluded"]
    assert "C_liq_events_complete" in d["excluded"]  # cờ chất lượng dạng số cũng bị loại
    pair = next(n for n in d["needs_decision"] if n["id"] == "version:A_gap_abs")
    assert {"A_gap_abs_missing", "A_gap_abs_v2_missing"} <= set(pair["columns"])  # cờ không mồ côi
    assert "A_gap_abs_missing" not in d["missing_flags"]
    assert set(d["missing_flags"]) == {"A_zscore_missing", "E_news_tone_missing"}
    ids = {n["id"] for n in d["needs_decision"]}
    assert "version:A_gap_abs" in ids and "staleness" in ids
    assert "A_gap_abs" not in d["features"] and "A_gap_abs_v2" not in d["features"]
    assert "A_zscore" in d["features"]
    assert d["status"] == "DRAFT_NEEDS_DECISION"
    # không cột nào vừa là feature vừa bị loại
    assert not (set(d["features"]) & set(d["excluded"]))
    assert not (set(d["features"] + d["missing_flags"]) & set(paths.EXCLUDED_FROM_MODEL))


def test_draft_from_rules_cannot_load_real_data_path(xy, tmp_path):
    d = allowlist_rules.build_draft(xy)
    p = tmp_path / "draft.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(PermissionError):
        cell_loader.read_allowlist(p)


# ------------------------------------------------------------------ quyết định allowlist
def _synth_resolutions():
    return {
        "version:A_gap_abs": dict(keep=["A_gap_abs_v2", "A_gap_abs_v2_missing"], drop="rest", why="test"),
        "staleness": dict(keep=[], drop="rest", why="test"),
    }


def test_apply_resolutions_makes_loadable_final(xy, tmp_path):
    d = allowlist_rules.apply_resolutions(allowlist_rules.build_draft(xy), _synth_resolutions())
    assert d["needs_decision"] == [] and "A_gap_abs_v2" in d["features"] and "A_gap_abs" not in d["features"]
    assert "A_gap_abs_v2_missing" in d["missing_flags"] and "A_gap_abs_missing" not in d["missing_flags"]
    assert "A_gap_abs" in d["excluded"] and "A_gap_abs_missing" in d["excluded"]
    assert not (set(d["features"] + d["missing_flags"]) & set(d["excluded"]))
    d.update(status="FINAL")
    p = tmp_path / "final.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    cell = cell_loader.load_cell(BASE, 24, allowlist=p, path=xy)  # FINAL: tải được, không cần allow_draft
    assert "A_gap_abs_v2" in cell.columns and "A_gap_abs" not in cell.columns


def test_resolutions_must_cover_every_decision(xy):
    draft = allowlist_rules.build_draft(xy)
    with pytest.raises(ValueError, match="không khớp"):
        allowlist_rules.apply_resolutions(draft, {"staleness": dict(keep=[], drop="rest", why="x")})
    bad = _synth_resolutions()
    bad["version:A_gap_abs"] = dict(keep=["A_gap_abs_v2"], drop=["A_gap_abs"], why="x")  # bỏ sót hai cờ
    with pytest.raises(ValueError, match="không phủ đúng"):
        allowlist_rules.apply_resolutions(draft, bad)
    bad["version:A_gap_abs"] = dict(keep=["khong_thuoc_muc"], drop="rest", why="x")
    with pytest.raises(ValueError):
        allowlist_rules.apply_resolutions(draft, bad)


def test_policy_excluded_columns_dropped_with_their_flags():
    import pyarrow as pa

    cols = {"A_dev_roll_abs_zscore_1h": pa.float64(), "A_dev_roll_abs_zscore_1h_missing": pa.bool_(),
            "A_dev_roll_abs_zscore_6h": pa.float64(), "A_dev_roll_abs_zscore_6h_missing": pa.bool_(),
            "B_curve_delta_balance_1h": pa.float64()}
    r = allowlist_rules.classify(pa.schema(list(cols.items())))
    assert r["features"] == ["A_dev_roll_abs_zscore_6h"] and r["missing_flags"] == ["A_dev_roll_abs_zscore_6h_missing"]
    assert "A_dev_roll_abs_zscore_1h_missing" in r["excluded"] and "B_curve_delta_balance_1h" in r["excluded"]


def test_real_decisions_reference_real_names():
    """Quyết định thật (allowlist_decisions) phải tự nhất quán: keep ⊂ cột của mục, không trùng."""
    from train_v2.common import allowlist_decisions as D

    assert set(D.RESOLUTIONS) == {"version:A_dev_signed", "version:A_dev_abs", "staleness"}
    for r in D.RESOLUTIONS.values():
        assert r["why"] and not set(r["keep"]) & set(r["drop"] if isinstance(r["drop"], list) else [])


def test_check_against_policy_catches_deviations():
    final = dict(features=["A_dev_abs", "B_x"])
    pol = dict(features_model_primary=["A_dev_abs", "A_dev_signed"], features_extended_optional=[],
               features_needs_scaling=[], features_excluded_model=["B_x"],
               cexdex_tiers=dict(primary=["A_cexdex_gap"], optional=[], diagnostics=["A_cexdex_age_h"], needs_timing_review=[]))
    bad = allowlist_rules.check_against_policy(final, pol)
    assert "features_model_primary: thiếu A_dev_signed" in bad
    assert "features_excluded_model: lại có B_x" in bad
    assert "cexdex primary: thiếu A_cexdex_gap" in bad
    assert allowlist_rules.check_against_policy(dict(features=["A_dev_abs", "A_dev_signed", "A_cexdex_gap"]), pol) == []


def test_builder_policy_file_is_consistent_with_decisions_module():
    """File chính sách chép từ builder phải đọc được và có 4 bậc + cexdex."""
    import pathlib

    p = pathlib.Path(paths.REPO) / "configs" / "builder_policy_v4_2.json"
    pol = json.loads(p.read_text(encoding="utf-8"))
    assert len(pol["features_model_primary"]) == 34 and len(pol["features_excluded_model"]) == 6
    assert set(allowlist_rules.POLICY_EXCLUDED) <= set(pol["features_excluded_model"])
