# -*- coding: utf-8 -*-
"""Test đường ống chạy: cổng giai đoạn, preflight chế độ thật, ghi/đọc kết quả, caching. Chỉ dữ liệu GIẢ; không bao giờ đọc XY thật."""
import json
import shutil
from pathlib import Path

import pytest

from train_v2.common import paths
from train_v2.pipeline import driver as D
from train_v2.pipeline import stages as S

QUICK = S.Profile.quick_profile()
ONE = [("R_n1_1pct_down", 24)]


def _run(tmp, stage, cells=ONE, days=420, all_cells=None):
    loader = D.synthetic_loader(days)
    ident = D.run_identity()
    D.ensure_run(tmp, "synthetic", ident, {})
    D.require_previous(tmp, stage)
    return D.run_stage(stage, tmp, cells, loader, QUICK, mode="synthetic", all_cells=all_cells or cells, log=lambda *_: None)


def test_stage_order_and_names_are_fixed():
    assert S.STAGES[0] == "S0_rule" and len(S.STAGES) == 8 and set(S.STAGE_FUNCS) == set(S.STAGES)
    assert S.MAIN_BASES == ("R_n1_1pct_down", "R_n1_1pct_up") and S.HORIZONS == (1, 6, 24)


def test_parse_cells_rejects_cells_outside_the_six_main_ones():
    assert len(D.parse_cells(None, S.MAIN_BASES, S.HORIZONS)) == 6
    with pytest.raises(D.RunError):
        D.parse_cells("R_n1_3pct_down:24", S.MAIN_BASES, S.HORIZONS)       # ô độ nhạy chưa được hỗ trợ/ghi trong SPEC §2
    with pytest.raises(D.RunError):
        D.parse_cells("R_n1_1pct_down:12", S.MAIN_BASES, S.HORIZONS)


def test_gating_blocks_skipping_and_rerun(tmp_path):
    D.ensure_run(tmp_path, "synthetic", D.run_identity(), {})
    with pytest.raises(D.RunError, match="S0_rule"):
        D.require_previous(tmp_path, "S1_baselines")
    r = _run(tmp_path, "S0_rule")
    assert r["complete"] and (tmp_path / "S0_rule" / "STAGE_DONE.json").is_file() and (tmp_path / "S0_rule" / "report.md").is_file()
    D.require_previous(tmp_path, "S1_baselines")                           # bây giờ được
    with pytest.raises(D.RunError, match="không chạy lại"):
        D.require_previous(tmp_path, "S0_rule")


def test_partial_cells_do_not_finish_stage_and_resume_skips_done_cells(tmp_path):
    both = [("R_n1_1pct_down", 24), ("R_n1_1pct_up", 24)]
    r = _run(tmp_path, "S0_rule", cells=ONE, all_cells=both)
    assert r["complete"] is False and not (tmp_path / "S0_rule" / "STAGE_DONE.json").exists()
    t = (tmp_path / "S0_rule" / "R_n1_1pct_down_24h" / "CELL_DONE.json").stat().st_mtime_ns
    r = _run(tmp_path, "S0_rule", cells=both, all_cells=both)               # tiếp tục: ô đầu không tính lại
    assert r["complete"] and (tmp_path / "S0_rule" / "R_n1_1pct_down_24h" / "CELL_DONE.json").stat().st_mtime_ns == t


def test_changed_profile_on_finished_cell_is_refused(tmp_path):
    _run(tmp_path, "S0_rule", cells=ONE, all_cells=[("R_n1_1pct_down", 24), ("R_n1_1pct_up", 24)])
    other = S.Profile(n_boot=QUICK.n_boot + 1, tree_cfg=QUICK.tree_cfg, nn_cfg=QUICK.nn_cfg, quick=True)
    with pytest.raises(D.RunError, match="fingerprint"):
        D.run_stage("S0_rule", tmp_path, ONE, D.synthetic_loader(420), other, mode="synthetic", all_cells=ONE, log=lambda *_: None)


def test_run_identity_change_between_stages_is_refused(tmp_path):
    D.ensure_run(tmp_path, "synthetic", D.run_identity(), {})
    f = tmp_path / "RUN.json"
    j = json.loads(f.read_text(encoding="utf-8")); j["code_tree_sha256"] = "0" * 64
    f.write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(D.RunError, match="code_tree_sha256"):
        D.ensure_run(tmp_path, "synthetic", D.run_identity(), {})
    with pytest.raises(D.RunError, match="chế độ"):
        D.ensure_run(tmp_path, "real", D.run_identity(), {})


def test_preflight_real_refuses_without_gold(tmp_path):
    (tmp_path / "configs").mkdir(); (tmp_path / "data").mkdir()
    shutil.copy(paths.REPO / "configs" / "train_v2_config.json", tmp_path / "configs")
    with pytest.raises(PermissionError, match="GOLD"):
        D.preflight_real(tmp_path)
    (tmp_path / "data" / "GOLD_V1_APPROVED.md").write_text("không chứa sha", encoding="utf-8")
    with pytest.raises(PermissionError, match="GOLD"):
        D.preflight_real(tmp_path)                                         # có file nhưng sai SHA XY


def test_preflight_real_requires_manifest_with_env(tmp_path):
    (tmp_path / "configs").mkdir(); (tmp_path / "data").mkdir()
    shutil.copy(paths.REPO / "configs" / "train_v2_config.json", tmp_path / "configs")
    (tmp_path / "data" / "GOLD_V1_APPROVED.md").write_text(f"XY {paths.XY_V4_10_SHA256}", encoding="utf-8")
    with pytest.raises(Exception):                                         # config.load_config kiểm tra mã/ cấu hình; manifest thiếu
        D.preflight_real(tmp_path)


def test_cli_real_mode_rejects_shortcuts_and_all():
    from scripts import run_train_v2 as R
    with pytest.raises(SystemExit):
        R.main(["--mode", "real", "--stage", "S0_rule", "--run-id", "x", "--quick"])
    with pytest.raises(SystemExit):
        R.main(["--mode", "real", "--stage", "all", "--run-id", "x"])


def test_s0_s1_end_to_end_synthetic_outputs_are_complete(tmp_path):
    _run(tmp_path, "S0_rule")
    r = _run(tmp_path, "S1_baselines")
    import pandas as pd
    sets = pd.read_csv(tmp_path / "S1_baselines" / "sets.csv")
    assert {"M0", "M1", "M2", "M2p"} <= {m.split("@")[0] for m in sets["set"].astype(str)}
    assert (tmp_path / "S1_baselines" / "R_n1_1pct_down_24h" / "oof").is_dir()
    info = json.loads((tmp_path / "S1_baselines" / "STAGE_DONE.json").read_text(encoding="utf-8"))
    assert info["mode"] == "synthetic" and info["csv_sha256"]
    assert "DỮ LIỆU GIẢ" in (tmp_path / "S1_baselines" / "report.md").read_text(encoding="utf-8")


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["S2_single_source", "S3_logo_ladder", "S4_fusion", "S5_sequence", "S6_graph", "S7_generalization"])
def test_heavy_stages_run_in_order_on_synthetic(tmp_path, stage):
    for st in S.STAGES[: S.STAGES.index(stage) + 1]:
        r = _run(tmp_path, st, days=380)
    assert r["complete"]
