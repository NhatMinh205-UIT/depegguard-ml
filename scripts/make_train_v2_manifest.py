# -*- coding: utf-8 -*-
"""Tạo / kiểm configs/train_v2_manifest.json (hash đầu vào + mã nguồn).
   --write [--env]: tạo (kèm môi trường/git nếu --env).   --verify: so với trạng thái hiện tại, mã thoát 1 nếu lệch.
KHÔNG đọc XY thật."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from train_v2.common import manifest as M  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--env", action="store_true")
    ap.add_argument("--path", default=str(M.MANIFEST_PATH))
    a = ap.parse_args(argv)
    if a.write:
        m = M.write_manifest(a.path, include_environment=a.env)
        print(f"Ghi {a.path}  status={m['status']}  code={m['code']['n_files']} file  tree={m['code']['tree_sha256'][:16]}…")
        return 0
    p = Path(a.path)
    if not p.is_file():
        print(f"THIẾU {p}"); return 1
    bad = M.verify_manifest(json.loads(p.read_text(encoding="utf-8")))
    if bad:
        print("LỆCH:"); [print("  ", b) for b in bad]; return 1
    print(f"KHỚP {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
