# -*- coding: utf-8 -*-
r"""
_common.py — tiện ích dùng chung cho research/post_freeze/ (HẬU KIỂM MỞ RỘNG SAU ĐÓNG BĂNG).
Quy tắc: chỉ ĐỌC XY v4.10 và run1; không ghi vào train_v2/, scripts/, data/evaluation/train_v2/run1; không đổi siêu tham số run1.
Mỗi script gọi assert_frozen() đầu tiên: dừng nếu code_tree_sha256 hoặc config_sha256 khác run1.
Đừng đặt tệp .py mới trong train_v2/ hoặc scripts/ (hai thư mục đó nằm trong phạm vi băm).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RUN1_CODE_HASH = "faa404cf234a0ab10f09bf5cd4697cbebc60becee621a164348d44f000d5f7d1"
RUN1 = REPO / "data" / "evaluation" / "train_v2" / "run1"
FREEZE_TAG = "freeze-ai-ml-2026-11-24"
LABEL = ("HẬU KIỂM MỞ RỘNG SAU ĐÓNG BĂNG (Post-freeze Exploratory / Sensitivity Check) — run1 giữ nguyên là kết quả chính; "
         "không dùng để chọn lại mô hình (SPEC §15)")
MAIN_CELLS = [("R_n1_1pct_down", 24), ("R_n1_1pct_down", 6), ("R_n1_1pct_up", 24), ("R_n1_1pct_up", 6)]
ALL_CELLS = [(b, h) for b in ("R_n1_1pct_down", "R_n1_1pct_up") for h in (1, 6, 24)]
SCOPES = {"all": (), "5coin": ("LUSD", "FRAX")}        # 5coin = DAI, USDC, USDT, USDe, UST (phạm vi chính)
MIN_POS_ROWS, MIN_POS_CLUSTERS = 30, 5                  # "đủ lực" như R1/R5


def lab(base: str, h: int) -> str:
    return f"{base}_{h}h"


def parse_cells(spec: str | None, universe):
    """'R_n1_1pct_down_24h,R_n1_1pct_up_6h' -> [(base, h), ...]; None -> universe."""
    if not spec:
        return list(universe)
    want = [s.strip() for s in spec.split(",") if s.strip()]
    out = [c for c in universe if lab(*c) in want]
    miss = sorted(set(want) - {lab(*c) for c in out})
    if miss:
        raise SystemExit(f"Ô không hợp lệ hoặc ngoài phạm vi script này: {miss}")
    return out


def assert_frozen() -> dict:
    """Dừng nếu mã train_v2/ hoặc cấu hình khác run1. Trả về định danh hiện tại."""
    from train_v2.pipeline import driver as D
    ident = D.run_identity()
    if ident["code_tree_sha256"] != RUN1_CODE_HASH:
        raise SystemExit(f"DỪNG: code_tree_sha256 đã đổi ({ident['code_tree_sha256']}) so với run1 ({RUN1_CODE_HASH}). "
                         "Hậu kiểm chỉ chạy trên mã đã đóng băng.")
    run = json.loads((RUN1 / "RUN.json").read_text(encoding="utf-8"))
    if ident["config_sha256"] != run["config_sha256"]:
        raise SystemExit(f"DỪNG: config_sha256 {ident['config_sha256']} khác run1 {run['config_sha256']}.")
    return ident


def write_meta(out_dir: Path, name: str, **kw) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ident = assert_frozen()
    meta = dict(label=LABEL, script=name, finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                freeze_tag=FREEZE_TAG, run1_code_tree_sha256=RUN1_CODE_HASH, code_hash_unchanged=True,
                config_sha256=ident["config_sha256"], argv=sys.argv[1:], **kw)
    (out_dir / f"META_{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
