# -*- coding: utf-8 -*-
"""scripts/run_synth_compare.py chạy trọn M0/M1/M2 -> bảng + JSON + manifest, và ghi rõ là dữ liệu giả."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _load():
    spec = importlib.util.spec_from_file_location("run_synth_compare", REPO / "scripts" / "run_synth_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_runs_end_to_end_and_writes_outputs(tmp_path, monkeypatch, capsys):
    mod = _load()
    monkeypatch.setattr(sys, "argv", ["x", "--days", "600", "--n-boot", "15", "--out", str(tmp_path)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU" in out
    md = (tmp_path / "table.md").read_text(encoding="utf-8")
    for tok in ("| M0 |", "| M0_dir_down |", "| M1 |", "| M2 |", "| M2p |", "M1_vs_M0", "M2_vs_M1", "M2p_vs_M2", "M0_dir_down_vs_M0", "NO_LIFT_OVER_RULE", "INSUFFICIENT_POS"):
        assert tok in md
    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert man["synthetic"] is True and man["n_boot"] == 15
    res = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert set(res["aggregate"]) == {"M0", "M0_dir_down", "M1", "M2", "M2p"} and "brier" not in res["aggregate"]["M0"]["metrics"]
    assert res["compare"]["M1_vs_M0"]["NO_LIFT_OVER_RULE"] in (True, False)
    for m in ("M0", "M0_dir_down", "M1", "M2", "M2p"):
        assert (tmp_path / f"oof_{m}.csv").is_file()
