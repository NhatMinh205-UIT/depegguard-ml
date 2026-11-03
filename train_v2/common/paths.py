# -*- coding: utf-8 -*-
"""
paths.py — vị trí dữ liệu/kết quả và các SHA256 cố định cho phần train DepegGuard (TRAIN_V2).

Quy tắc: không đổi các SHA ở đây. XY v4.10 / eval_scoring là artefact đóng băng; nếu hash không
khớp thì dừng và báo Minh, không "sửa cho khớp".
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]

XY_NAME = "xy_1h_candidate_v4_10_news_v1_2.parquet"

# SHA256 đầy đủ (nguồn: cfg.py của g_gates_v2, đã được G8 kiểm trên dữ liệu thật ngày 2026-11-03)
XY_V4_10_SHA256 = "6fb1e45fe4d17f7be55d6d9ce78cc90fe30a91b5f8dc6c63e68839b8c6f2a396"
EVAL_SCORING_SHA256 = "77a6c85f73ee52b89bcb12a915fa5a762592ba28ce9a961ca53eba7aaec9c2a8"

# Cột loại khỏi mô hình (SPEC r2 §1): bar DEX hiện tại, available_time rỗng ở 525 hàng.
EXCLUDED_FROM_MODEL = ("A_cexdex_now_gap", "A_cexdex_now_dev_abs")

SEED = 20261103


def _load_dotenv() -> None:
    """Đọc REPO/.env (KEY=VALUE) nếu có; không ghi đè biến môi trường đã đặt. Không cần thư viện ngoài."""
    f = REPO / ".env"
    if not f.is_file():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_dotenv()


def xy_candidates() -> list[Path]:
    """Các vị trí tìm file XY v4.10, theo thứ tự ưu tiên."""
    out: list[Path] = []
    env = os.environ.get("DEPEGGUARD_XY", "").strip()
    if env:
        out.append(Path(env).expanduser())
    out.append(REPO / "data" / XY_NAME)
    # Máy Minh: repo nằm cạnh data_v2
    out.append(REPO.parent / "data_v2" / "data" / "xy" / XY_NAME.replace(".parquet", "") / XY_NAME)
    return out


def xy_path(must_exist: bool = True) -> Path:
    for p in xy_candidates():
        if p.is_file():
            return p
    if must_exist:
        raise FileNotFoundError(
            "Không thấy file XY v4.10. Đã thử:\n  " + "\n  ".join(str(p) for p in xy_candidates())
            + "\nĐặt DEPEGGUARD_XY trong .env hoặc chép file vào ./data/ (xem docs/DATA_ACCESS.md). "
              "Lưu ý: dữ liệu thật chỉ được dùng sau khi có GOLD_V1_APPROVED.md."
        )
    return xy_candidates()[0]


def out_dir() -> Path:
    d = Path(os.environ.get("DEPEGGUARD_OUT", "").strip() or (REPO / "outputs")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify_xy(path: Path | None = None) -> str:
    """Trả về SHA256 nếu khớp XY v4.10, ngược lại raise. Gọi trước khi đọc dữ liệu thật."""
    p = path or xy_path()
    got = sha256_file(p)
    if got != XY_V4_10_SHA256:
        raise RuntimeError(f"SHA256 của {p} = {got}, khác XY v4.10 ({XY_V4_10_SHA256}). Dừng, báo Minh.")
    return got


def load_eval_scoring() -> ModuleType:
    """Nạp vendor/eval_protocol_v1/eval_scoring.py (bản sao đóng băng) sau khi kiểm SHA256."""
    f = REPO / "vendor" / "eval_protocol_v1" / "eval_scoring.py"
    got = sha256_file(f)
    if got != EVAL_SCORING_SHA256:
        raise RuntimeError(
            f"vendor/eval_protocol_v1/eval_scoring.py bị đổi (sha {got}). Không được sửa file này; "
            "khôi phục bằng git checkout."
        )
    spec = importlib.util.spec_from_file_location("eval_scoring", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod
