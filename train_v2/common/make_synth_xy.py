# -*- coding: utf-8 -*-
"""
make_synth_xy.py — dữ liệu GIẢ cùng dạng với một "ô" của XY v4.10 (interfaces.load_cell) để viết và test
code trước khi có GOLD. Không phải dữ liệu thật, không dùng để rút kết luận nghiên cứu.

    from train_v2.common.make_synth_xy import make_synth_cell
    cell = make_synth_cell(n_days=400, horizon_h=24)

Cấu trúc bắt chước dữ liệu thật ở những chỗ có ảnh hưởng tới code:
  - 7 coin, mỗi coin một hàng mỗi giờ; UST dừng giữa 2022; USDe chỉ có từ 2024.
  - Sự kiện hiếm; có 3 "khủng hoảng hệ thống" (nhiều coin cùng onset trong ~48h) + sự kiện lẻ.
  - Hàng trong trạng thái sự kiện (12h sau onset) bị loại như `elig` của XY => hàng onset có thể vắng mặt
    trong cell, vì thế cần cột `onset_ts` (và attrs["events"]) để gom cụm.
  - Có tín hiệu thật: feature A_zscore tăng dần trong 24h trước onset, B_flow_net yếu hơn; còn lại là nhiễu.
  - Thiếu dữ liệu theo nhóm (D_reserve chỉ USDC/USDT, C_aave thiếu ở vài coin, E_news thưa) = NaN, không điền 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import paths

COINS = ["USDC", "USDT", "DAI", "UST", "LUSD", "FRAX", "USDe"]
START = pd.Timestamp("2021-01-01", tz="UTC")
STATE_H = 12  # số giờ sau onset bị coi là "trong trạng thái sự kiện" và bị loại khỏi cell
SIGNAL_H = 24

FEATURE_GROUPS = {
    "A": ["A_zscore", "A_gap_abs", "A_imb", "A_dev_signed"],
    "B": ["B_flow_net"],
    "C": ["C_aave_util", "C_maker_ratio"],
    "D": ["D_reserve_chg"],
    "E": ["E_fred_x", "E_news_tone", "E_news_count"],
    "N": ["N_noise_1", "N_noise_2", "N_noise_3", "N_noise_4"],  # nhiễu thuần
}
FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]
# nhóm theo SPEC §5A cho dữ liệu giả (E tách macro/news; "N" là nhiễu thuần, chỉ nằm trong FULL)
SYNTH_GROUP_MAP = {
    **{c: "A" for c in FEATURE_GROUPS["A"]}, **{c: "B" for c in FEATURE_GROUPS["B"]},
    **{c: "C" for c in FEATURE_GROUPS["C"]}, **{c: "D" for c in FEATURE_GROUPS["D"]},
    "E_fred_x": "E_macro", "E_news_tone": "E_news", "E_news_count": "E_news",
    **{c: "N" for c in FEATURE_GROUPS["N"]},
}


def _events(rng, n_hours: int, coins_avail: dict) -> list[tuple[str, int]]:
    """Danh sách (coin, chỉ số giờ onset). 3 khủng hoảng hệ thống + sự kiện lẻ cách nhau >= 10 ngày mỗi coin."""
    ev: list[tuple[str, int]] = []
    for frac, members in ((0.15, ["UST", "USDT", "DAI"]), (0.45, ["USDC", "DAI"]), (0.72, ["USDT", "FRAX", "LUSD"])):
        base = int(frac * n_hours)
        for i, c in enumerate(members):
            h = base + int(rng.integers(0, 48))
            if coins_avail[c][0] <= h < coins_avail[c][1]:
                ev.append((c, h))
    n_iso = max(6, n_hours // (24 * 45))
    tries = 0
    while n_iso > 0 and tries < 1000:
        tries += 1
        c = COINS[int(rng.integers(0, len(COINS)))]
        lo, hi = coins_avail[c]
        if hi - lo < 24 * 30:
            continue
        h = int(rng.integers(lo + 24 * 15, hi - 24 * 5))
        if all(not (cc == c and abs(h - hh) < 24 * 10) for cc, hh in ev) and all(abs(h - hh) > 24 * 8 for _, hh in ev):
            ev.append((c, h)); n_iso -= 1
    return sorted(ev, key=lambda x: x[1])


def make_synth_cell(
    n_days: int = 730,
    horizon_h: int = 24,
    seed: int = paths.SEED,
    base: str = "R_n1_1pct_down",
    signal_strength: float = 2.5,
    _full: bool = False,
) -> pd.DataFrame:
    """Trả về DataFrame như load_cell: coin, event_ts, y, onset_ts, các cột feature; attrs đã đặt.
    `_full=True` (nội bộ, cho make_synth_xy_parquet): giữ cả hàng trong trạng thái sự kiện và thêm ev_onset/ev_state."""
    rng = np.random.default_rng(seed)
    n_hours = n_days * 24
    idx = pd.date_range(START, periods=n_hours, freq="h")
    # khoảng giờ có mặt của từng coin
    avail = {c: (0, n_hours) for c in COINS}
    ust_end = int((pd.Timestamp("2022-05-15", tz="UTC") - START) / pd.Timedelta(hours=1))
    usde_start = int((pd.Timestamp("2024-02-01", tz="UTC") - START) / pd.Timedelta(hours=1))
    avail["UST"] = (0, min(n_hours, ust_end))
    avail["USDe"] = (min(n_hours, usde_start), n_hours)

    events = _events(rng, n_hours, avail)
    ev_by_coin = {c: np.array(sorted(h for cc, h in events if cc == c), dtype=np.int64) for c in COINS}

    frames = []
    for c in COINS:
        lo, hi = avail[c]
        if hi <= lo:
            continue
        h = np.arange(lo, hi, dtype=np.int64)
        n = len(h)
        ons = ev_by_coin[c]
        # onset đầu tiên của chính coin trong (t, t+horizon]
        if len(ons):
            pos = np.searchsorted(ons, h, side="right")
            has_next = pos < len(ons)
            nxt = np.where(has_next, ons[np.minimum(pos, len(ons) - 1)], -1)
            has = has_next & (nxt - h <= horizon_h)
        else:
            nxt = np.full(n, -1, dtype=np.int64)
            has = np.zeros(n, bool)
        y = has.astype(np.int8)
        # khoảng cách tới onset kế tiếp => tín hiệu tăng dần trong SIGNAL_H giờ trước onset
        gap = np.where(nxt >= 0, nxt - h, 10**9)
        ramp = np.clip(1.0 - gap / SIGNAL_H, 0, 1)
        # trạng thái sau onset => bị loại
        if len(ons):
            prev = np.searchsorted(ons, h, side="right") - 1
            since = np.where(prev >= 0, h - ons[np.maximum(prev, 0)], 10**9)
        else:
            since = np.full(n, 10**9)
        in_state = (since >= 0) & (since < STATE_H)

        df = pd.DataFrame({"coin": c, "event_ts": idx[lo:hi], "y": y})
        onset = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        if len(ons):
            onset[has] = idx.tz_localize(None).to_numpy().astype("datetime64[ns]")[nxt[has]]
        df["onset_ts"] = pd.to_datetime(onset, utc=True)
        A = rng.normal(0, 1, n) + signal_strength * ramp
        df["A_zscore"] = A
        df["A_gap_abs"] = np.abs(rng.normal(0, 1, n)) + 0.5 * signal_strength * ramp
        df["A_imb"] = rng.normal(0, 1, n)
        # A_dev_signed = P_t - 1 (tỷ lệ); chiều down => âm. RNG riêng để các cột khác giữ nguyên giá trị.
        rng_dev = np.random.default_rng([seed, 7, COINS.index(c)])
        dev = rng_dev.normal(0, 0.002, n) - 0.004 * signal_strength / 2.5 * ramp
        dev[rng_dev.random(n) < 0.03] = np.nan  # thiếu giá một số giờ: NaN, không điền 0
        df["A_dev_signed"] = dev
        flow_ok = c in ("DAI", "USDC", "USDT")
        df["B_flow_net"] = rng.normal(0, 1, n) + 0.8 * signal_strength * ramp if flow_ok else np.nan
        df["C_aave_util"] = rng.uniform(0.3, 0.9, n) if c not in ("UST", "FRAX", "LUSD") else np.nan
        df["C_maker_ratio"] = rng.normal(1.5, 0.1, n) if c == "DAI" else np.nan
        d = rng.normal(0, 1, n)
        d[rng.random(n) < 0.6] = np.nan
        df["D_reserve_chg"] = d if c in ("USDC", "USDT") else np.nan
        df["E_fred_x"] = rng.normal(0, 1, n)
        dense = c in ("USDC", "USDT")
        miss = rng.random(n) < (0.5 if dense else 0.85)
        tone = rng.normal(0, 1, n); tone[miss] = np.nan
        cnt = rng.poisson(3, n).astype(float); cnt[miss] = np.nan
        df["E_news_tone"], df["E_news_count"] = tone, cnt
        # E_news_coverage_status: SPEC §10. 2021+ => OK; trước 2021 => OUTSIDE_NEWS_COVERAGE.
        # USDe trước khi ra mắt => COIN_NOT_LAUNCHED. Một dải nhỏ giả lập SOURCE_UNVERIFIED_GAP.
        t_h = h  # chỉ số giờ từ START 2021-01-01 => luôn OK trong synth (bắt đầu từ 2021-01-01)
        status = np.where(c == "USDe", np.where(h < usde_start, "COIN_NOT_LAUNCHED", "OK"), "OK")
        # giả lập một đoạn 7 ngày bị SOURCE_UNVERIFIED_GAP quanh 60% chiều dài (như 15-30/06/2025 ở XY thật)
        gap_lo, gap_hi = int(0.6 * n_hours), int(0.6 * n_hours) + 7 * 24
        in_gap = (h >= gap_lo) & (h < gap_hi)
        status = np.where(in_gap, "SOURCE_UNVERIFIED_GAP", status)
        df["E_news_coverage_status"] = status
        for k in range(1, 5):
            df[f"N_noise_{k}"] = rng.normal(0, 1, n)
        df["ev_state"] = in_state
        df["ev_onset"] = in_state & (since == 0)
        frames.append(df if _full else df[~in_state].drop(columns=["ev_state", "ev_onset"]))

    cell = pd.concat(frames, ignore_index=True).sort_values(["event_ts", "coin"]).reset_index(drop=True)
    for col in FEATURES:
        cell[col] = cell[col].astype("float32")
    # E_news_coverage_status: mirror load_cell — lưu vào attrs, không giữ như cột feature.
    cov = cell["E_news_coverage_status"].astype("string").to_numpy() if "E_news_coverage_status" in cell.columns else None
    # Chỉ giữ cột trong bản `_full` (dùng cho make_synth_xy_parquet mirror XY); với bản cell dùng trực tiếp
    # bỏ cột để mirror load_cell (chỉ expose qua attrs).
    if not _full and "E_news_coverage_status" in cell.columns:
        cell = cell.drop(columns=["E_news_coverage_status"])
    cell.attrs.update(
        horizon_h=horizon_h,
        base=base,
        synthetic=True,
        events=pd.DataFrame(
            {"coin": [c for c, _ in events], "onset_ts": [idx[h] for _, h in events]}
        ),
        e_news_coverage_status=cov,
        e_news_filtered=False,
    )
    return cell


def make_synth_xy_parquet(path, n_days: int = 400, seed: int = paths.SEED, base: str = "R_n1_1pct_down") -> dict:
    """Ghi một parquet GIẢ có tên cột giống XY v4.10 (đủ để test load_cell và script allowlist):
    coin, event_ts, main_eligible, ev_onset_/ev_state_/y_onset_/elig_ cho `base` ở 1h/6h/24h,
    cột feature + cờ `_missing`, và một số cột "bẫy" (A_cexdex_now_gap, mốc thời gian, chuỗi, cờ chất lượng,
    cặp _v2, cột tuổi). Trả về dict mô tả (đường dẫn, danh sách cột)."""
    from pathlib import Path

    parts = {}
    for h in (1, 6, 24):
        parts[h] = make_synth_cell(n_days=n_days, horizon_h=h, seed=seed, base=base, _full=True)
    w = parts[24][["coin", "event_ts"]].copy()
    w.attrs.clear()
    rng = np.random.default_rng(seed + 1)
    # main_eligible: 48 giờ đầu của mỗi coin chưa đủ lịch sử
    first = w.groupby("coin")["event_ts"].transform("min")
    w["main_eligible"] = (w["event_ts"] - first) >= pd.Timedelta(hours=48)
    w[f"ev_onset_{base}"] = parts[24]["ev_onset"].to_numpy()
    w[f"ev_state_{base}"] = parts[24]["ev_state"].to_numpy()
    for h in (1, 6, 24):
        y = parts[h]["y"].to_numpy().astype("int8")
        y = np.where(parts[h]["ev_state"].to_numpy(), -1, y).astype("int8")
        w[f"y_onset_{base}_{h}h"] = y
        w[f"elig_{base}_{h}h"] = w["main_eligible"].to_numpy() & (y != -1) & ~w[f"ev_state_{base}"].to_numpy()
    for c in FEATURES:
        w[c] = parts[24][c].to_numpy()
    for c in ("A_zscore", "E_news_tone"):
        w[c + "_missing"] = w[c].isna().to_numpy()
    # cột "bẫy"
    w["A_cexdex_now_gap"] = rng.normal(0, 1, len(w)).astype("float32")      # bị cấm (SPEC §1)
    w["A_cexdex_now_dev_abs"] = np.abs(rng.normal(0, 1, len(w))).astype("float32")
    w["A_zscore_available_time"] = w["event_ts"]                              # mốc thời gian
    w["C_aave_status"] = "ok"                                                 # chuỗi
    w["B_flow_net_source_quality_flag"] = rng.random(len(w)) < 0.01           # cờ chất lượng
    w["A_gap_abs_v2"] = (w["A_gap_abs"] * 1.01).astype("float32")             # cặp phiên bản
    w["C_liq_events_complete"] = (rng.random(len(w)) < 0.9).astype("float64")  # cờ chất lượng dạng số
    w["A_gap_abs_missing"] = w["A_gap_abs"].isna().to_numpy()
    w["A_gap_abs_v2_missing"] = w["A_gap_abs_v2"].isna().to_numpy()
    w["E_fred_age_h"] = rng.integers(0, 24, len(w)).astype("float32")         # tuổi/độ cũ
    w["E_news_coverage_status"] = parts[24]["E_news_coverage_status"].astype("string").to_numpy()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w.to_parquet(path, index=False)
    return dict(path=path, base=base, features=list(FEATURES), n_rows=len(w))
