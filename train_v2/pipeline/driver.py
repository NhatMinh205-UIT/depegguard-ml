# -*- coding: utf-8 -*-
"""
driver.py — điều phối lần chạy: kiểm điều kiện (chế độ thật), nạp ô, chạy giai đoạn, ghi kết quả, đánh dấu hoàn thành.

Ràng buộc thực thi bằng mã (SPEC §15 "không chạy bậc cao trước khi báo cáo bậc thấp", "không đổi sau khi thấy kết quả"):
  * Giai đoạn k chỉ chạy khi mọi giai đoạn trước có STAGE_DONE.json trong CÙNG run-id.
  * Giai đoạn đã hoàn thành không bị chạy lại/ghi đè (muốn chạy khác => run-id mới và ghi nhãn exploratory).
  * Mã/cấu hình đổi giữa các giai đoạn của một run => từ chối (so với RUN.json).
  * Chế độ thật: cần GOLD_V1_APPROVED.md, config khớp code và không còn quyết định mở, manifest (đã lập với --env sau GOLD) khớp mã hiện tại;
    không cho rút gọn (quick, n_boot, days). Ô riêng lẻ có CELL_DONE.json nên chạy lại sau khi bị ngắt không tính lại ô đã xong.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from train_v2.common import config as C
from train_v2.common import groups as G
from train_v2.common import manifest as M
from train_v2.common import paths

from . import stages as S

REPORT_TABLES = ("sets", "comparisons", "calibration", "generalization_delta", "per_type")
KEY_COLS = {
    "sets": ["base", "horizon", "model", "cohort", "scope", "kind", "scheme", "set", "status", "n_pos_rows", "n_clusters_pos", "prevalence", "pr_auc", "pr_auc_lo",
             "pr_auc_hi", "recall_fpr1", "recall_fpr5", "event_detection_fpr1", "lead_median_h", "power_status"],
    "comparisons": ["base", "horizon", "model", "cohort", "scope", "kind", "scheme", "comparison", "status", "d_pr_auc", "d_pr_lo", "d_pr_hi", "d_lead_h", "tri_a",
                    "tri_b", "tri_c", "mde", "n_clusters_pos", "verdict", "NO_LIFT_OVER_RULE", "note"],
    "calibration": ["base", "horizon", "cohort", "model", "set", "pr_auc", "brier", "ece"],
    "generalization_delta": ["base", "horizon", "model", "from_scheme", "to_scheme", "pr_auc_from", "pr_auc_loeo", "delta_pr_auc"],
    "per_type": ["base", "horizon", "cohort", "model", "set", "type", "coins", "n_pos_rows", "pr_auc", "lead_time_median_fpr1", "note", "error"],
}


class RunError(RuntimeError):
    pass


# ------------------------------------------------------------------ tiện ích
def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def cell_label(base: str, h: int) -> str:
    return f"{base}_{h}h"


def parse_cells(spec: Optional[str], bases: Sequence[str], horizons: Sequence[int]) -> list[tuple[str, int]]:
    if not spec:
        return [(b, h) for b in bases for h in horizons]
    out = []
    for part in spec.split(","):
        b, h = part.rsplit(":", 1)
        if b not in S.MAIN_BASES or int(h) not in S.HORIZONS:
            raise RunError(f"Ô {part!r} không thuộc 6 ô chính {S.MAIN_BASES} × {S.HORIZONS} (SPEC §2)")
        out.append((b, int(h)))
    return out


def _jdump(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def md_table(df: pd.DataFrame, cols: Sequence[str], max_rows: int = 400) -> str:
    cols = [c for c in cols if c in df.columns and df[c].notna().any()]
    if not cols or df.empty:
        return "_(rỗng)_"
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "—" if np.isnan(v) else f"{v:.3f}"
        return "—" if v is None else str(v)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(f(r[c]) for c in cols) + " |" for _, r in df.head(max_rows).iterrows()]
    if len(df) > max_rows:
        rows.append(f"\n_(còn {len(df) - max_rows} dòng trong file CSV)_")
    return "\n".join(rows)


# ------------------------------------------------------------------ điều kiện chế độ thật
def preflight_real(root: Path = paths.REPO) -> dict:
    gold = root / "data" / "GOLD_V1_APPROVED.md"
    if not (gold.is_file() and paths.XY_V4_10_SHA256 in gold.read_text(encoding="utf-8", errors="ignore")):
        raise PermissionError(f"Thiếu {gold} (Minh ký, chứa SHA256 XY v4.10). Không chạy dữ liệu thật.")
    cfg = C.load_config(root / "configs" / "train_v2_config.json")          # lệch code => ValueError
    C.assert_ready_for_real_run(cfg)                                          # còn quyết định mở => PermissionError
    mp = root / "configs" / "train_v2_manifest.json"
    if not mp.is_file():
        raise PermissionError("Thiếu configs/train_v2_manifest.json: chạy `python scripts/make_train_v2_manifest.py --write --env` SAU khi có GOLD.")
    m = _jload(mp)
    if "environment" not in m or not m["inputs"].get("gold_marker_present"):
        raise PermissionError("Manifest chưa lập sau GOLD với --env (thiếu environment hoặc gold_marker_present=False). Lập lại: --write --env.")
    if bad := M.verify_manifest(m, root=root):
        raise PermissionError("Manifest lệch trạng thái hiện tại:\n  " + "\n  ".join(bad))
    return dict(config_sha256=C.config_sha256(cfg), manifest_sha256=paths.sha256_file(mp), gold_marker_sha256=paths.sha256_file(gold),
                code_tree_sha256=m["code"]["tree_sha256"])


def run_identity(root: Path = paths.REPO) -> dict:
    return dict(config_sha256=C.config_sha256(C.build_config()), code_tree_sha256=M.code_hash(root)["tree_sha256"])


def ensure_run(run_dir: Path, mode: str, ident: dict, extra: dict) -> None:
    f = run_dir / "RUN.json"
    if f.is_file():
        old = _jload(f)
        if old["mode"] != mode:
            raise RunError(f"Run {run_dir.name} đã tạo ở chế độ {old['mode']!r}")
        for k in ("config_sha256", "code_tree_sha256"):
            if old[k] != ident[k]:
                raise RunError(f"{k} đã đổi giữa các giai đoạn của run {run_dir.name} (SPEC §15: không đổi sau khi thấy kết quả). Dùng run-id mới và ghi 'exploratory'.")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    _jdump(f, dict(run_id=run_dir.name, mode=mode, created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   environment=M.environment(), git=M.git_info(), **ident, **extra))


def require_previous(run_dir: Path, stage: str) -> None:
    for s in S.STAGES[:S.STAGES.index(stage)]:
        if not (run_dir / s / "STAGE_DONE.json").is_file():
            raise RunError(f"Chưa xong {s} trong run {run_dir.name}: chạy và đọc báo cáo {s} trước {stage} (SPEC §15).")
    if (run_dir / stage / "STAGE_DONE.json").is_file():
        raise RunError(f"{stage} đã hoàn thành trong run {run_dir.name}; không chạy lại/ghi đè. Muốn thử khác: run-id mới, nhãn exploratory.")


# ------------------------------------------------------------------ nạp ô
def synthetic_loader(days: int) -> Callable[[str, int], S.Ctx]:
    from train_v2.common.make_synth_xy import SYNTH_GROUP_MAP, make_synth_cell
    gm = {c: g for c, g in SYNTH_GROUP_MAP.items() if g != "N"}

    def load(base: str, h: int) -> tuple[pd.DataFrame, dict]:
        cell = make_synth_cell(n_days=days, horizon_h=h, base=base, seed=paths.SEED + (0 if base.endswith("_down") else 1))
        return cell, gm
    return load


def real_loader() -> Callable[[str, int], tuple]:
    from train_v2.common.cell_loader import load_cell, read_allowlist
    al = read_allowlist()
    gm = G.group_map_from_allowlist(al)

    def load(base: str, h: int):
        return load_cell(base, h, allowlist=al), gm
    return load


# ------------------------------------------------------------------ chạy một giai đoạn
def run_stage(stage: str, run_dir: Path, cells: Sequence[tuple[str, int]], loader: Callable, profile: S.Profile, *, mode: str,
              all_cells: Sequence[tuple[str, int]], log: Callable[[str], None] = print) -> dict:
    fn = S.STAGE_FUNCS[stage]
    sdir = run_dir / stage
    sdir.mkdir(parents=True, exist_ok=True)
    ident = run_identity()
    finger = dict(stage=stage, mode=mode, n_boot=profile.n_boot, quick=profile.quick, tree_cfg=dict(profile.tree_cfg), nn_cfg=dict(profile.nn_cfg), **ident)
    t_stage = time.time()
    for base, h in cells:
        cdir = sdir / cell_label(base, h)
        done = cdir / "CELL_DONE.json"
        if done.is_file():
            if _jload(done).get("fingerprint") != finger:
                raise RunError(f"{cdir} đã có kết quả với cấu hình khác (fingerprint lệch); dùng run-id mới.")
            log(f"[{stage}] {cell_label(base, h)}: đã xong, bỏ qua")
            continue
        t0 = time.time()
        cell, gm = loader(base, h)
        ctx = S.Ctx(base=base, horizon=h, cell=cell, group_map=gm, profile=profile)
        log(f"[{stage}] {cell_label(base, h)}: {len(cell):,} hàng, {int(cell['y'].sum())} dương, {len(cell.attrs['events'])} onset")
        out = fn(ctx)
        cdir.mkdir(parents=True, exist_ok=True)
        for name, df in out.tables.items():
            df.to_csv(cdir / f"{name}.csv", index=False)
        if out.oofs:
            (cdir / "oof").mkdir(exist_ok=True)
            for name, df in out.oofs.items():
                df.to_parquet(cdir / "oof" / f"{safe(name)}.parquet", index=False)
        (cdir / "notes.txt").write_text("\n".join(out.notes), encoding="utf-8")
        _jdump(done, dict(fingerprint=finger, seconds=round(time.time() - t0, 1), n_rows=int(len(cell)), n_pos=int(cell["y"].sum()),
                          tables=sorted(out.tables), n_oof=len(out.oofs)))
        log(f"[{stage}] {cell_label(base, h)}: xong {time.time() - t0:.0f}s")
    missing = [cell_label(b, h) for b, h in all_cells if not (sdir / cell_label(b, h) / "CELL_DONE.json").is_file()]
    if missing:
        log(f"[{stage}] CHƯA hoàn thành: còn {len(missing)} ô ({', '.join(missing)}). Chạy lại cùng lệnh để tiếp tục; chưa ghi STAGE_DONE.")
        return dict(complete=False, missing=missing)
    return finish_stage(stage, run_dir, all_cells, mode=mode, profile=profile, seconds=time.time() - t_stage)


def finish_stage(stage: str, run_dir: Path, all_cells: Sequence[tuple[str, int]], *, mode: str, profile: S.Profile, seconds: float) -> dict:
    sdir = run_dir / stage
    names: set[str] = set()
    for b, h in all_cells:
        names |= set(_jload(sdir / cell_label(b, h) / "CELL_DONE.json")["tables"])
    shas, tables = {}, {}
    for n in sorted(names):
        parts = []
        for b, h in all_cells:
            f = sdir / cell_label(b, h) / f"{n}.csv"
            if f.is_file():
                parts.append(pd.read_csv(f).assign(base=b, horizon=h))
        df = pd.concat(parts, ignore_index=True)
        df = df[["base", "horizon"] + [c for c in df.columns if c not in ("base", "horizon")]]
        df.to_csv(sdir / f"{n}.csv", index=False)
        tables[n] = df
        shas[f"{n}.csv"] = paths.sha256_file(sdir / f"{n}.csv")
    notes = sorted({ln for b, h in all_cells for ln in (sdir / cell_label(b, h) / "notes.txt").read_text(encoding="utf-8").splitlines() if ln})
    banner = "DỮ LIỆU GIẢ — KHÔNG PHẢI KẾT QUẢ NGHIÊN CỨU" if mode == "synthetic" else "KẾT QUẢ THẬT — đọc kỹ cờ INSUFFICIENT_POWER / BLOCKED trước khi diễn giải"
    md = [f"# {stage} — {banner}", "", f"run `{run_dir.name}` · chế độ {mode} · {len(all_cells)} ô · n_boot={profile.n_boot} · seed={paths.SEED}", "",
          "Đọc báo cáo này xong mới chạy giai đoạn kế (SPEC §15). Không đổi ô/ngưỡng/mô hình/fold sau khi thấy kết quả.", ""]
    for n in REPORT_TABLES:
        if n in tables:
            md += [f"## {n}", "", md_table(tables[n], KEY_COLS.get(n, list(tables[n].columns))), ""]
    other = sorted(set(tables) - set(REPORT_TABLES))
    if other:
        md += ["## Bảng khác (CSV)", "", ", ".join(f"`{n}.csv`" for n in other), ""]
    md += ["## Ghi chú", ""] + [f"- {n}" for n in notes] + [f"- {AG_SCALE}"]
    (sdir / "report.md").write_text("\n".join(md), encoding="utf-8")
    info = dict(stage=stage, mode=mode, cells=[cell_label(b, h) for b, h in all_cells], seconds=round(seconds, 1), csv_sha256=shas,
                n_boot=profile.n_boot, quick=profile.quick, finished_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **_nn_info(stage))
    _jdump(sdir / "STAGE_DONE.json", info)
    return dict(complete=True, **info)


def _nn_info(stage: str) -> dict:
    if stage not in ("S5_sequence", "S6_graph"):
        return {}
    try:
        import torch
        return dict(torch=torch.__version__, cuda=bool(torch.cuda.is_available()))
    except ImportError:
        return dict(torch=None)


from train_v2.metrics import aggregate as _AG  # noqa: E402

AG_SCALE = _AG.SCALE_NOTE


def status(run_dir: Path) -> list[dict]:
    rows = []
    for s in S.STAGES:
        d = run_dir / s
        n_cells = len(list(d.glob("*/CELL_DONE.json"))) if d.is_dir() else 0
        rows.append(dict(stage=s, cells_done=n_cells, complete=(d / "STAGE_DONE.json").is_file()))
    return rows
