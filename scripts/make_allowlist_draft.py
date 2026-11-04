# -*- coding: utf-8 -*-
"""
make_allowlist_draft.py — sinh configs/feature_allowlist.DRAFT.json từ SCHEMA của XY (không đọc dữ liệu).

    python scripts/make_allowlist_draft.py
    python scripts/make_allowlist_draft.py --xy E:\\path\\to\\xy.parquet --out configs/feature_allowlist.DRAFT.json

Bản nháp có status DRAFT_*, nên load_cell từ chối dùng với dữ liệu thật cho tới khi Minh duyệt và đổi thành FINAL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from train_v2.common import allowlist_decisions, allowlist_rules, paths  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xy", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--final", action="store_true",
                    help="áp train_v2/common/allowlist_decisions.py -> configs/feature_allowlist.json (status FINAL)")
    a = ap.parse_args()
    xy = Path(a.xy) if a.xy else paths.xy_path()
    d = allowlist_rules.build_draft(xy)
    if a.final:
        d = allowlist_rules.apply_resolutions(d, allowlist_decisions.RESOLUTIONS)
        pol_path = REPO / "configs" / "builder_policy_v4_2.json"
        if pol_path.is_file():
            bad = allowlist_rules.check_against_policy(d, json.loads(pol_path.read_text(encoding="utf-8")))
            if bad:
                print("LỆCH CHÍNH SÁCH BUILDER:", *bad, sep="\n  ")
                return 1
            print("  đối chiếu chính sách builder (XY v4.2 + cexdex): KHỚP")
        d.update(status="FINAL", decided_by="Minh giao Claude quyết (2026-11-04)",
                 codex_check="WAIVED: Codex không khả dụng; Claude tự rà (không độc lập), đối chiếu chính sách builder",
                 note="FINAL về quyết định feature; vẫn bị khóa GOLD (data/GOLD_V1_APPROVED.md) khi đọc XY thật.")
    out = Path(a.out) if a.out else REPO / "configs" / ("feature_allowlist.json" if a.final else "feature_allowlist.DRAFT.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Ghi {out}")
    print(f"  ứng viên {d['n_candidate_columns']}: features {len(d['features'])}, missing_flags {len(d['missing_flags'])}, "
          f"loại {len(d['excluded'])}, cần quyết {len(d['needs_decision'])} điểm")
    for n in d["needs_decision"]:
        print(f"  - [{n['id']}] {len(n['columns'])} cột")
    print(f"  status: {d['status']}")
    if d.get('resolved'):
        for r in d['resolved']:
            print(f"  quyết {r['id']}: giữ {r['keep']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
