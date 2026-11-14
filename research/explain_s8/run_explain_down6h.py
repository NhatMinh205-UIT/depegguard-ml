# -*- coding: utf-8 -*-
r"""
run_explain_down6h.py — R3: SHAP/permutation M2 cho RIÊNG ô down 6h (không chạy lại ô 24h). Bọc run_explain.run_cell, không sửa run_explain.py.
Chạy trên PC của run1: python research\explain_s8\run_explain_down6h.py [--with-m1]
Mặc định bỏ M1 (nhanh hơn nhiều; ô 24h ngày 08/11 chạy cả M1 mất ≈ 2,9 giờ). Kết quả: research/explain_s8/out_down6h/. Post-hoc, mô tả; có kiểm tái lập M2 (run_cell tự làm).
"""
from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_explain as RE  # noqa: E402
from train_v2.common import groups as G  # noqa: E402
from train_v2.common.cell_loader import load_cell, read_allowlist  # noqa: E402


def main():
    al = read_allowlist(); gm = G.group_map_from_allowlist(al)
    out_root = HERE / "out_down6h"; out_root.mkdir(parents=True, exist_ok=True)
    meta = RE.run_cell("R_n1_1pct_down", 6, lambda b, h: (load_cell(b, h, allowlist=al), gm), out_root,
                       synthetic=False, run_m1=("--with-m1" in sys.argv), n_perm=RE.N_PERM)
    print("XONG. Kết quả:", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
