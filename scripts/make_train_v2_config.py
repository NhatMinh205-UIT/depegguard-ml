# -*- coding: utf-8 -*-
"""Tạo / kiểm configs/train_v2_config.json.   --write: tạo lại từ code.   --check: so khớp (mã thoát 1 nếu lệch)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from train_v2.common import config as C  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--path", default=str(C.CONFIG_PATH))
    a = ap.parse_args(argv)
    if a.write:
        cfg = C.write_config(a.path)
        print(f"Ghi {a.path}  sha256(chuẩn)={C.config_sha256(cfg)}  open_decisions={cfg['open_decisions']}")
        return 0
    p = Path(a.path)
    if not p.is_file():
        print(f"THIẾU {p}"); return 1
    diff = C.diff_config(json.loads(p.read_text(encoding="utf-8")), json.loads(json.dumps(C.build_config())))
    if diff:
        print("LỆCH so với code:"); [print("  ", d) for d in diff[:20]]; return 1
    print(f"KHỚP {p}  sha256(chuẩn)={C.config_sha256(C.build_config())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
