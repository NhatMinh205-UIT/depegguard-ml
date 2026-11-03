"""Kiểm khung repo: vendor đóng băng không bị sửa, các gói import được, hợp đồng giao diện còn nguyên."""
import importlib
import inspect

import pytest

from train_v2.common import interfaces, paths

PACKAGES = ["common", "classic", "fusion", "metrics", "seq", "explain", "graph"]


def test_vendor_eval_scoring_sha():
    mod = paths.load_eval_scoring()  # raise nếu sha lệch
    for fn in ("cluster_events", "lead_time_hours", "pr_auc", "bootstrap_by_event", "purge_embargo_mask", "loeo_folds", "systemic_clusters"):
        assert hasattr(mod, fn), fn


def test_vendor_sha_detects_tamper(tmp_path, monkeypatch):
    """Ca tiêm lỗi: nếu file bị đổi thì load_eval_scoring phải FAIL."""
    bad = tmp_path / "vendor" / "eval_protocol_v1"
    bad.mkdir(parents=True)
    src = (paths.REPO / "vendor" / "eval_protocol_v1" / "eval_scoring.py").read_bytes()
    (bad / "eval_scoring.py").write_bytes(src + b"\n# tamper\n")
    monkeypatch.setattr(paths, "REPO", tmp_path)
    with pytest.raises(RuntimeError):
        paths.load_eval_scoring()


@pytest.mark.parametrize("name", PACKAGES)
def test_packages_import(name):
    importlib.import_module(f"train_v2.{name}")


def test_interface_contract_signatures():
    assert list(inspect.signature(interfaces.load_cell).parameters) == ["base", "horizon"]
    assert list(inspect.signature(interfaces.make_folds).parameters) == ["cell", "scheme"]
    assert list(inspect.signature(interfaces.Model.fit).parameters) == ["self", "X_train", "y_train", "X_val", "y_val", "cfg"]
    assert list(inspect.signature(interfaces.Model.predict_proba).parameters) == ["self", "X"]
    assert list(inspect.signature(interfaces.evaluate).parameters) == ["y_true", "score", "event_ts", "coin", "cluster_id", "theta"]


def test_model_is_abstract():
    with pytest.raises(TypeError):
        interfaces.Model()  # type: ignore[abstract]


def test_excluded_columns_declared():
    assert set(paths.EXCLUDED_FROM_MODEL) == {"A_cexdex_now_gap", "A_cexdex_now_dev_abs"}


def test_xy_missing_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("DEPEGGUARD_XY", str(tmp_path / "nope.parquet"))
    monkeypatch.setattr(paths, "REPO", tmp_path)
    with pytest.raises(FileNotFoundError):
        paths.xy_path()


def test_cluster_events_unit_safe():
    """eval_scoring.cluster_events giả định datetime ns. Với pandas >= 3 (µs) nó đếm sai => test này FAIL
    và báo cần pandas<3. Không sửa eval_scoring.py (đóng băng)."""
    import pandas as pd

    E = paths.load_eval_scoring()
    ts = list(pd.to_datetime(["2022-05-09 00:00", "2022-05-09 05:00", "2022-08-01 00:00"], utc=True))
    assert len(E.cluster_events(ts, gap_h=72)) == 2, f"pandas {pd.__version__}: cần pandas<3 (xem requirements.txt)"
