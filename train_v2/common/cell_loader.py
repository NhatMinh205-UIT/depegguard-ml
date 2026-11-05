# -*- coding: utf-8 -*-
"""
cell_loader.py — load_cell(base, horizon): đọc MỘT ô phân tích (base nhãn × horizon) từ XY v4.10.

Khóa an toàn (SPEC §15, README mục 0), thực thi bằng code chứ không bằng lời nhắc:
  * Đọc XY THẬT (SHA256 = XY v4.10) chỉ khi có `data/GOLD_V1_APPROVED.md` chứa SHA256 đầy đủ của XY.
    Không có flag nào bỏ qua được khóa này; truyền `path=` tới bản sao của XY thật cũng bị chặn như vậy.
  * Allowlist phải có status "FINAL" (bản DRAFT chỉ dùng với dữ liệu giả: allow_draft=True).
  * Cột loại khỏi mô hình (A_cexdex_now_*) không bao giờ được nạp, kể cả khi allowlist lỡ chứa.
  * Thiếu dữ liệu = NaN. Không bao giờ fillna(0).

Đầu ra: DataFrame đã lọc `elig_{base}_{h}h` gồm coin, event_ts, y, onset_ts, các cột feature (float32) và cột cờ thiếu.
attrs: horizon_h, base, events (mọi onset, chưa lọc elig), feature_cols, flag_cols, group_of, xy_sha256, allowlist_sha256.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import paths



def default_allowlist() -> Path:
    return paths.REPO / "configs" / "feature_allowlist.json"


def gold_marker() -> Path:
    return paths.REPO / "data" / "GOLD_V1_APPROVED.md"
_H = np.timedelta64(1, "h")


# ---------------------------------------------------------------- allowlist
def read_allowlist(path: Path | str | None = None, *, allow_draft: bool = False) -> dict:
    p = Path(path) if path else default_allowlist()
    if not p.is_file():
        raise FileNotFoundError(f"Chưa có allowlist: {p}. FINAL allowlist do Minh tạo sau khi Codex kiểm.")
    al = json.loads(p.read_text(encoding="utf-8"))
    al["_sha256"] = paths.sha256_file(p)
    if al.get("status") != "FINAL" and not allow_draft:
        raise PermissionError(
            f"Allowlist {p.name} có status={al.get('status')!r}, chưa phải FINAL (còn "
            f"{len(al.get('needs_decision', []))} điểm cần quyết). Chỉ dùng được với dữ liệu giả (allow_draft=True)."
        )
    feats, flags = list(al.get("features", [])), list(al.get("missing_flags", []))
    if len(set(feats + flags)) != len(feats) + len(flags):
        raise ValueError("Allowlist có cột trùng lặp giữa features và missing_flags.")
    bad = sorted(set(feats + flags) & set(paths.EXCLUDED_FROM_MODEL))
    if bad:
        raise ValueError(f"Allowlist chứa cột bị cấm (SPEC §1): {bad}")
    return al


# ---------------------------------------------------------------- khóa GOLD
def _guard(path: Path) -> str:
    """Trả về SHA256 của file. Nếu là XY thật thì bắt buộc có marker GOLD."""
    sha = paths.sha256_file(path)
    if sha == paths.XY_V4_10_SHA256:
        m = gold_marker()
        ok = m.is_file() and paths.XY_V4_10_SHA256 in m.read_text(encoding="utf-8", errors="ignore")
        if not ok:
            raise PermissionError(
                "Chưa được dùng XY thật để train: thiếu data/GOLD_V1_APPROVED.md (do Minh ký, chứa SHA256 "
                f"{paths.XY_V4_10_SHA256}). Trước đó chỉ dùng dữ liệu giả (make_synth_xy)."
            )
    return sha


# ---------------------------------------------------------------- load_cell
COVERAGE_COL = "E_news_coverage_status"
COVERAGE_OK = "OK"

def load_cell(
    base: str,
    horizon: int,
    *,
    allowlist: dict | Path | str | None = None,
    allow_draft: bool = False,
    path: Path | str | None = None,
    require_e_news_ok: bool = False,
) -> pd.DataFrame:
    if horizon not in (1, 6, 24):
        raise ValueError("horizon phải thuộc {1, 6, 24}")
    f = Path(path) if path else paths.xy_path()
    sha = _guard(f)
    if path is None and sha != paths.XY_V4_10_SHA256:
        raise RuntimeError(f"SHA256 của {f} khác XY v4.10 ({sha}). Dừng, báo Minh.")
    al = allowlist if isinstance(allowlist, dict) else read_allowlist(allowlist, allow_draft=allow_draft)
    feats, flags = list(al["features"]), list(al.get("missing_flags", []))

    schema = pq.ParquetFile(f).schema_arrow
    need = ["coin", "event_ts", f"ev_onset_{base}", f"ev_state_{base}", f"y_onset_{base}_{horizon}h", f"elig_{base}_{horizon}h"]
    # SPEC §5E: so sánh L6−L5 và chạy S6 phải lọc rows có E_news_coverage_status = "OK".
    has_cov = COVERAGE_COL in schema.names
    if require_e_news_ok and not has_cov:
        raise KeyError(f"XY thiếu cột {COVERAGE_COL!r}; không thể lọc theo SPEC §5E")
    if has_cov:
        need = need + [COVERAGE_COL]
    miss = [c for c in need + feats + flags if c not in schema.names]
    if miss:
        raise KeyError(f"XY thiếu cột: {miss[:8]}{' ...' if len(miss) > 8 else ''}")
    for c in feats + flags:
        t = schema.field(c).type
        if not (pa.types.is_floating(t) or pa.types.is_integer(t) or pa.types.is_boolean(t)):
            raise TypeError(f"Cột {c} có kiểu {t}, không phải số/bool")

    d = pd.read_parquet(f, columns=need + feats + flags)
    d["event_ts"] = pd.to_datetime(d["event_ts"], utc=True)
    ycol, ecol, ocol = f"y_onset_{base}_{horizon}h", f"elig_{base}_{horizon}h", f"ev_onset_{base}"

    # mọi onset (chưa lọc elig) để gom cụm hệ thống
    on = d.loc[d[ocol] == True, ["coin", "event_ts"]].rename(columns={"event_ts": "onset_ts"}).reset_index(drop=True)  # noqa: E712

    if require_e_news_ok:
        before = int((d[ecol] == True).sum())  # noqa: E712
        d = d.loc[d[COVERAGE_COL] == COVERAGE_OK]
        kept = int((d[ecol] == True).sum())  # noqa: E712
        if kept == 0:
            raise ValueError("Không còn hàng elig sau khi lọc E_news_coverage_status=OK")
    cell = d.loc[d[ecol] == True].reset_index(drop=True)  # noqa: E712
    if not cell[ycol].isin([0, 1]).all():
        raise ValueError("Hàng elig mà y không thuộc {0,1}: elig và nhãn không nhất quán")
    t = cell["event_ts"].dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    onset = np.full(len(cell), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    coin = cell["coin"].to_numpy()
    y1 = (cell[ycol] == 1).to_numpy()
    for c, g in on.groupby("coin"):
        ons = np.sort(g["onset_ts"].dt.tz_localize(None).to_numpy().astype("datetime64[ns]"))
        rows = np.flatnonzero(y1 & (coin == c))
        if len(rows) == 0:
            continue
        pos = np.searchsorted(ons, t[rows], side="right")
        ok = pos < len(ons)
        nxt = np.where(ok, ons[np.minimum(pos, len(ons) - 1)], np.datetime64("NaT", "ns"))
        onset[rows] = nxt
    bad = y1 & (np.isnat(onset) | ((onset - t) > horizon * _H))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} hàng y=1 không có onset trong (t, t+{horizon}h]: nhãn và ev_onset không khớp")
    no_onset_coin = set(coin[y1]) - set(on["coin"])
    if no_onset_coin:
        raise ValueError(f"y=1 nhưng coin không có onset nào: {sorted(no_onset_coin)}")

    out = pd.DataFrame(
        {
            "coin": cell["coin"].astype(str).to_numpy(),
            "event_ts": cell["event_ts"],
            "y": cell[ycol].astype("int8").to_numpy(),
            "onset_ts": pd.to_datetime(onset, utc=True),
        }
    )
    cols = {}
    for c in feats + flags:
        cols[c] = cell[c].astype("float32").to_numpy()  # NaN giữ nguyên; bool -> 0/1
    out = pd.concat([out, pd.DataFrame(cols)], axis=1)
    cov_col_values = cell[COVERAGE_COL].astype("string").to_numpy() if has_cov else None
    out.attrs.update(
        horizon_h=int(horizon),
        base=base,
        events=on,
        feature_cols=feats,
        flag_cols=flags,
        group_of=dict(al.get("group_of", {})),
        xy_sha256=sha,
        allowlist_sha256=al.get("_sha256"),
        allowlist_status=al.get("status"),
        e_news_coverage_status=cov_col_values,  # None nếu XY không có cột; numpy string array nếu có
        e_news_filtered=bool(require_e_news_ok),
    )
    return out
