# -*- coding: utf-8 -*-
"""
check_env.py — kiểm tra môi trường trước khi làm việc.

    python scripts/check_env.py            # Python, thư viện, GPU, vị trí dữ liệu
    python scripts/check_env.py --hash     # thêm: kiểm SHA256 file XY v4.10 (đọc ~112 MB)
    python scripts/check_env.py --freeze   # ghi requirements.lock.txt (Minh chạy sau khi môi trường ổn)

Chỉ báo cáo, không sửa gì. Thoát với mã 1 nếu thiếu thư viện lõi.
"""
from __future__ import annotations

import argparse
import importlib
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CORE = ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "lightgbm", "xgboost", "shap", "matplotlib", "tqdm", "pytest"]
OPTIONAL = ["torch", "torch_geometric"]


def ver(mod: str) -> str | None:
    try:
        m = importlib.import_module(mod)
        return str(getattr(m, "__version__", "?"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash", action="store_true", help="kiểm SHA256 file XY v4.10")
    ap.add_argument("--freeze", action="store_true", help="ghi requirements.lock.txt")
    a = ap.parse_args()

    print(f"Python  : {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
    if sys.version_info < (3, 10):
        print("  !! Cần Python >= 3.10")
    elif sys.version_info >= (3, 14):
        print("  ! Python 3.14: nhiều gói học sâu (torch, torch_geometric) có thể chưa có bản dựng sẵn. "
              "Nếu cài torch lỗi, tạo venv bằng Python 3.12 (README mục 2).")

    missing = []
    print("\nThư viện lõi:")
    for m in CORE:
        v = ver(m)
        print(f"  {m:<16}{v or 'THIẾU'}")
        if v is None:
            missing.append(m)

    pv = ver("pandas")
    if pv and int(pv.split(".")[0]) >= 3:
        print(f"\n!! pandas {pv}: eval_scoring.py (đóng băng) sai âm thầm với pandas >= 3. "
              "Chạy: pip install \"pandas>=2.1,<3\"")
        missing.append("pandas<3")

    print("\nHọc sâu (chỉ cần cho seq/ và graph/):")
    for m in OPTIONAL:
        print(f"  {m:<16}{ver(m) or 'chưa cài'}")
    t = ver("torch")
    if t:
        import torch  # type: ignore

        ok = torch.cuda.is_available()
        print(f"  CUDA available  {ok}")
        if ok:
            print(f"  GPU             {torch.cuda.get_device_name(0)}  (torch cuda {torch.version.cuda})")
        else:
            print("  ! Không thấy GPU. RTX dòng 50 cần torch build CUDA >= 12.8 (README mục 3).")

    print("\nDữ liệu:")
    from train_v2.common import paths

    p = paths.xy_path(must_exist=False)
    found = next((c for c in paths.xy_candidates() if c.is_file()), None)
    if found:
        print(f"  XY v4.10        {found}  ({found.stat().st_size:,} byte)")
        if a.hash:
            try:
                paths.verify_xy(found)
                print("  SHA256          KHỚP XY v4.10")
            except Exception as e:  # noqa: BLE001
                print(f"  SHA256          LỖI: {e}")
                return 1
    else:
        print(f"  XY v4.10        chưa có (bình thường nếu chưa GOLD). Sẽ tìm ở: {p}")

    try:
        paths.load_eval_scoring()
        print("  eval_scoring    SHA256 khớp bản đóng băng")
    except Exception as e:  # noqa: BLE001
        print(f"  eval_scoring    LỖI: {e}")
        return 1

    if a.freeze:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        (REPO / "requirements.lock.txt").write_text(out, encoding="utf-8")
        print(f"\nĐã ghi requirements.lock.txt ({len(out.splitlines())} gói). Commit file này.")

    if missing:
        print(f"\nThiếu: {', '.join(missing)}  ->  pip install -r requirements.txt")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
