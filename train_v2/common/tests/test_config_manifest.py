# -*- coding: utf-8 -*-
"""configs/train_v2_config.json (đóng băng) và train_v2_manifest: không lệch code, không đọc XY thật, phát hiện thay đổi."""
import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

from train_v2.classic import lgbm_model, logit_model, xgb_model
from train_v2.common import config as C
from train_v2.common import manifest as M
from train_v2.common import paths

REPO = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------ config
def test_committed_config_matches_code_exactly():
    cfg = C.load_config(verify=True)                      # ném lỗi nếu lệch
    assert cfg["schema"] == C.SCHEMA and cfg["seed"] == paths.SEED


def test_config_params_equal_model_defaults_no_hidden_tuning():
    cfg = C.build_config()
    assert cfg["models"]["M2"]["params"] == lgbm_model.DEFAULT_CFG
    assert cfg["models"]["M2p"]["params"] == xgb_model.DEFAULT_CFG
    assert cfg["models"]["M1"]["params"] == logit_model.DEFAULT_CFG
    assert C.model_params(cfg, "M2") == lgbm_model.DEFAULT_CFG and C.model_params(cfg, "M4a") == {}
    assert cfg["models"]["M2"]["early_stopping"] is False and cfg["models"]["M2p"]["early_stopping"] is False


def test_config_pins_data_and_design_constants():
    cfg = C.build_config()
    assert cfg["data"]["xy_sha256"] == "6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396"
    assert cfg["data"]["horizons_h"] == [1, 6, 24] and cfg["data"]["missing_policy"].startswith("NaN")
    f = cfg["folds"]["loeo"]
    assert (f["purge_h"], f["embargo_h"], f["test_pm_days"], f["min_pos_test_rows"]) == (24, 24, 7, 10)
    assert cfg["metrics"]["n_boot"] == 1000 and cfg["alerting"]["fpr_primary"] == 0.01
    assert cfg["allowlist"]["status"] == "FINAL" and cfg["allowlist"]["n_features"] == 164 and cfg["allowlist"]["n_missing_flags"] == 14
    assert cfg["groups"]["news_filter"]["column"] == "E_news_coverage_status"
    assert cfg["groups"]["ladder"][-1] == ["L6", ["A", "B", "C", "D", "E_macro", "E_news"]]
    assert cfg["models"]["M0"]["variants"] == {"M0": {"transform": "abs"}, "M0_dir_down": {"transform": "neg"}, "M0_dir_up": {"transform": "pos"}}
    assert cfg["models"]["M4b"]["inner_k"] == 4 and cfg["models"]["M4b"]["min_base_pos"] == 5


def test_config_is_json_serialisable_deterministic_and_hash_stable():
    a, b = C.build_config(), C.build_config()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert C.config_sha256(a) == C.config_sha256(b) and len(C.config_sha256(a)) == 64
    c = copy.deepcopy(a); c["seed"] += 1
    assert C.config_sha256(c) != C.config_sha256(a)
    assert C.config_sha256({"a": 1, "b": 2}) == C.config_sha256({"b": 2, "a": 1})   # không phụ thuộc thứ tự khóa


def test_open_decision_blocks_real_run_until_approved():
    cfg = C.build_config()
    assert cfg["decisions"]["D12"]["status"] == "APPROVED"            # Minh duyệt 2026-11-05
    assert cfg["open_decisions"] == []
    C.assert_ready_for_real_run(cfg)
    pending = copy.deepcopy(cfg); pending["decisions"]["D13"]["status"] = "PROPOSED_AWAITING_MINH"
    pending["open_decisions"] = ["D13"]
    with pytest.raises(PermissionError, match="D13"):
        C.assert_ready_for_real_run(pending)
    ok = dict(cfg, open_decisions=[])
    C.assert_ready_for_real_run(ok)
    with pytest.raises(PermissionError, match="PRE_GOLD_FROZEN"):
        C.assert_ready_for_real_run(dict(ok, status="DRAFT"))


def test_diff_and_load_detect_tampering(tmp_path):
    p = tmp_path / "cfg.json"
    cfg = C.write_config(p)
    assert C.load_config(p) == json.loads(json.dumps(cfg))
    bad = json.loads(p.read_text(encoding="utf-8"))
    bad["models"]["M2"]["params"]["n_estimators"] = 500            # "tuning" lén sau khi thấy kết quả
    bad["folds"]["loeo"]["purge_h"] = 12
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="lệch so với code"):
        C.load_config(p)
    d = C.diff_config(bad, json.loads(json.dumps(C.build_config())))
    assert any("n_estimators" in x for x in d) and any("purge_h" in x for x in d)
    assert C.load_config(p, verify=False)["folds"]["loeo"]["purge_h"] == 12        # chỉ đọc, không kiểm
    with pytest.raises(FileNotFoundError):
        C.load_config(tmp_path / "none.json")


def test_changing_a_code_constant_would_change_config(monkeypatch):
    base = C.build_config()
    monkeypatch.setitem(lgbm_model.DEFAULT_CFG, "n_estimators", 999)
    assert C.build_config()["models"]["M2"]["params"]["n_estimators"] == 999
    assert C.diff_config(base, C.build_config())                    # JSON đã commit sẽ FAIL test khớp ở trên


def test_script_make_config_check_and_write(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import make_train_v2_config as S

    assert S.main(["--check"]) == 0
    p = tmp_path / "c.json"
    assert S.main(["--check", "--path", str(p)]) == 1               # thiếu file
    assert S.main(["--write", "--path", str(p)]) == 0 and S.main(["--check", "--path", str(p)]) == 0
    d = json.loads(p.read_text(encoding="utf-8")); d["seed"] = 1; p.write_text(json.dumps(d), encoding="utf-8")
    assert S.main(["--check", "--path", str(p)]) == 1


# ------------------------------------------------------------------ manifest
def test_manifest_fixed_part_is_deterministic_and_has_no_environment():
    a, b = M.build_manifest(), M.build_manifest()
    assert a == b and "environment" not in a
    gold = (paths.REPO / "data" / "GOLD_V1_APPROVED.md").is_file()               # trên máy Minh sau khi ký GOLD thì khác
    assert a["synthetic_only"] is (not gold) and a["status"] == ("GOLD_READY" if gold else "PRE_GOLD_READY")
    assert a["inputs"]["xy"]["expected_sha256"] == paths.XY_V4_10_SHA256
    assert a["inputs"]["gold_marker_present"] is gold
    assert a["config"]["sha256"] == C.config_sha256(C.build_config())
    assert a["code"]["n_files"] > 30 and all(len(v) == 64 for v in a["code"]["files"].values())
    assert "train_v2/common/runner.py" in a["code"]["files"] and not any("__pycache__" in k for k in a["code"]["files"])


def test_manifest_environment_section_optional():
    m = M.build_manifest(include_environment=True)
    e = m["environment"]
    assert e["python"] and "lightgbm" in e["libs"] and "created_utc" in e and "git" in e


def test_manifest_does_not_read_real_xy(monkeypatch):
    # đặt đường dẫn XY thành file thật tồn tại: manifest vẫn không được mở nó (chỉ ghi SHA kỳ vọng)
    seen = []
    orig = paths.sha256_file
    monkeypatch.setattr(paths, "sha256_file", lambda p, *a, **k: (seen.append(Path(p).name), orig(p, *a, **k))[1])
    M.build_manifest()
    assert paths.XY_NAME not in seen and "feature_allowlist.json" in seen


def test_verify_manifest_detects_each_kind_of_change(tmp_path):
    root = tmp_path / "repo"
    for sub in ("train_v2", "scripts", "configs", "docs"):
        shutil.copytree(REPO / sub, root / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "outputs"))
    m = M.build_manifest(root=root)
    assert M.verify_manifest(m, root=root) == []
    (root / "train_v2" / "common" / "runner.py").write_text((root / "train_v2" / "common" / "runner.py").read_text(encoding="utf-8") + "\n# x\n", encoding="utf-8")
    bad = M.verify_manifest(m, root=root)
    assert any("code.tree_sha256" in b and "runner.py" in b for b in bad)
    m2 = copy.deepcopy(m); m2["config"]["sha256"] = "0" * 64
    assert any("config.sha256" in b for b in M.verify_manifest(m2, root=root))
    m3 = copy.deepcopy(m); m3["inputs"]["xy"]["expected_sha256"] = "0" * 64
    assert any("XY v4.10" in b for b in M.verify_manifest(m3, root=root))
    (root / "docs" / "SPEC_DECISIONS_2026-11-04.md").write_text("đổi quyết định", encoding="utf-8")
    assert any("inputs.docs" in b for b in M.verify_manifest(M.build_manifest(root=REPO) | {}, root=root))


def test_script_make_manifest_write_verify(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import make_train_v2_manifest as S

    p = tmp_path / "m.json"
    assert S.main(["--verify", "--path", str(p)]) == 1
    assert S.main(["--write", "--path", str(p)]) == 0 and S.main(["--verify", "--path", str(p)]) == 0
    m = json.loads(p.read_text(encoding="utf-8")); m["config"]["sha256"] = "1" * 64; p.write_text(json.dumps(m), encoding="utf-8")
    assert S.main(["--verify", "--path", str(p)]) == 1
    assert S.main(["--write", "--env", "--path", str(p)]) == 0 and "environment" in json.loads(p.read_text(encoding="utf-8"))


def test_nn_models_and_graph_frozen_in_config():
    cfg = C.build_config()
    nn = cfg["models_nn"]
    assert nn["M3a"]["params"]["window"] <= 24 and nn["M3a"]["early_stopping"] is False
    assert nn["M5a"]["params"]["epochs"] == nn["M5b"]["params"]["epochs"]
    assert nn["M3c"]["status"] == nn["M5c"]["status"] == "SKIPPED_INSUFFICIENT_POWER"
    ge = cfg["graph_edges"]
    assert ge["verified_against_real_xy"] is False and len(ge["edges"]) > 0 and all(e["source"] for e in ge["edges"])
    assert cfg["not_yet_implemented"] == ["SHAP/permutation"]
