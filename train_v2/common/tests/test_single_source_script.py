# -*- coding: utf-8 -*-
"""scripts/run_synth_single_source.py: chạy S1…S6 + S_FULL, hai cohort, ghi bảng; tập cột tách đúng nhóm."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[3]


def _load():
    spec = importlib.util.spec_from_file_location("run_synth_single_source", REPO / "scripts" / "run_synth_single_source.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_runs_both_cohorts_and_writes_tables(tmp_path, capsys):
    mod = _load()
    assert mod.main(["--models", "M1", "--days", "600", "--n-boot", "8", "--out", str(tmp_path)]) == 0
    assert "KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU" in capsys.readouterr().out
    t = pd.read_csv(tmp_path / "single_source_table.csv")
    assert set(t["cohort"]) == {"own", "common"} and set(t["model"]) == {"M1"}
    assert set(t["set"]) == {"S1", "S2", "S3", "S4", "S5", "S6", "S_FULL"}
    own = t[t["cohort"] == "own"].set_index("set")
    assert "UST" not in str(own.loc["S3", "coins"]) and "UST" in str(own.loc["S1", "coins"])      # S3 không chạy cho UST
    assert set(str(own.loc["S4", "coins"]).split(",")) <= {"USDC", "USDT"}                       # S4 chỉ USDC/USDT
    common = t[t["cohort"] == "common"]
    assert common["coins"].nunique() == 1                                                          # cohort chung: cùng tập coin
    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert man["synthetic"] is True
    md = (tmp_path / "single_source.md").read_text(encoding="utf-8")
    assert "cohort own" in md and "cohort common" in md and "E_news_coverage_status" in md


def test_bad_arguments_exit():
    mod = _load()
    with pytest.raises(SystemExit):
        mod.main(["--models", "M9"])
