# -*- coding: utf-8 -*-
"""
manifest.py — train_v2_manifest.json: dấu vết tái lập của một lần chạy.

Phần cố định (không đổi giữa các máy): hash đầu vào (XY kỳ vọng, eval_scoring, allowlist, builder policy, config, tài liệu quyết định),
hash mã nguồn train_v2/ + scripts/. Phần môi trường (chỉ thêm khi include_environment=True): phiên bản Python/thư viện, git SHA, thời điểm.
KHÔNG đọc dữ liệu XY thật (chỉ ghi SHA kỳ vọng) — việc kiểm SHA thật do cell_loader thực hiện khi có GOLD.
`verify_manifest` so manifest với trạng thái hiện tại và liệt kê mọi chỗ lệch.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from train_v2.common import config as C
from train_v2.common import paths

SCHEMA = "train_v2_manifest/1"
MANIFEST_PATH = paths.REPO / "configs" / "train_v2_manifest.json"
DOCS = ("docs/SPEC_DECISIONS_2026-11-04.md", "docs/ALLOWLIST_DECISIONS_2026-11-04.md", "docs/SPEC_SOURCE.md")
LIBS = ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "pyarrow")


def _source_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for sub in ("train_v2", "scripts"):
        d = root / sub
        if d.is_dir():
            out += [p for p in d.rglob("*.py") if "__pycache__" not in p.parts]
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def code_hash(root: Path = paths.REPO) -> dict:
    """SHA256 của từng file .py (train_v2/, scripts/) và hash gộp (theo đường dẫn tương đối đã sắp xếp)."""
    # băm sau khi chuẩn hoá CRLF -> LF để git autocrlf trên Windows không làm lệch hash
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in _source_files(root)}
    agg = hashlib.sha256("\n".join(f"{k}  {v}" for k, v in sorted(files.items())).encode("utf-8")).hexdigest()
    return dict(n_files=len(files), tree_sha256=agg, files=files)


def environment() -> dict:
    import importlib

    libs = {}
    for name in LIBS:
        try:
            libs[name] = importlib.import_module(name).__version__
        except Exception:  # thư viện chưa cài: ghi rõ, không bịa
            libs[name] = None
    return dict(python=sys.version.split()[0], platform=platform.platform(), libs=libs)


def git_info(root: Path = paths.REPO) -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        except Exception:
            return None
    sha = run("rev-parse", "HEAD")
    return dict(sha=sha, dirty=(bool(run("status", "--porcelain")) if sha else None))


def build_manifest(*, root: Path = paths.REPO, include_environment: bool = False, extra: Optional[Mapping] = None) -> dict:
    cfg = C.build_config()
    docs = {d: (paths.sha256_file(root / d) if (root / d).is_file() else None) for d in DOCS}
    gold = (root / "data" / "GOLD_V1_APPROVED.md").is_file()
    m: dict[str, Any] = dict(
        schema=SCHEMA,
        status="PRE_GOLD_DRAFT" if cfg["open_decisions"] else ("GOLD_READY" if gold else "PRE_GOLD_READY"),
        synthetic_only=not gold,
        note=("Có GOLD_V1_APPROVED.md: manifest ghi hash đầu vào và mã tại thời điểm lập; cell_loader kiểm SHA XY khi đọc." if gold else
              "Chưa có GOLD: manifest này chỉ ghi hash đầu vào kỳ vọng. XY thật chưa được đọc."),
        config=dict(path="configs/train_v2_config.json", sha256=C.config_sha256(cfg), open_decisions=cfg["open_decisions"], seed=cfg["seed"]),
        inputs=dict(
            xy=dict(name=paths.XY_NAME, expected_sha256=paths.XY_V4_10_SHA256, verified_by="cell_loader khi đọc (cần GOLD)"),
            eval_scoring_expected_sha256=paths.EVAL_SCORING_SHA256,
            allowlist=cfg["allowlist"], builder_policy_sha256=cfg["builder_policy_sha256"], docs=docs,
            gold_marker_present=gold,
        ),
        code=code_hash(root),
    )
    if include_environment:
        m["environment"] = dict(**environment(), git=git_info(root), created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    if extra:
        m["extra"] = dict(extra)
    return m


def write_manifest(path: Path | str = MANIFEST_PATH, **kw) -> dict:
    m = build_manifest(**kw)
    Path(path).write_text(json.dumps(m, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return m


def verify_manifest(m: Mapping, *, root: Path = paths.REPO) -> list[str]:
    """Danh sách điểm lệch giữa manifest và trạng thái hiện tại (rỗng = khớp). Không sửa gì."""
    cur = build_manifest(root=root)
    bad: list[str] = []
    if m.get("schema") != SCHEMA:
        bad.append(f"schema {m.get('schema')!r} != {SCHEMA!r}")
    if m["config"]["sha256"] != cur["config"]["sha256"]:
        bad.append("config.sha256 lệch (code/config đã đổi sau khi lập manifest)")
    for k in ("allowlist", "builder_policy_sha256", "docs"):
        if m["inputs"].get(k) != cur["inputs"].get(k):
            bad.append(f"inputs.{k} lệch")
    if m["inputs"]["xy"]["expected_sha256"] != paths.XY_V4_10_SHA256:
        bad.append("inputs.xy.expected_sha256 không phải XY v4.10")
    if m["code"]["tree_sha256"] != cur["code"]["tree_sha256"]:
        a, b = m["code"]["files"], cur["code"]["files"]
        changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        bad.append(f"code.tree_sha256 lệch: {len(changed)} file ({', '.join(changed[:5])}{' …' if len(changed) > 5 else ''})")
    return bad
