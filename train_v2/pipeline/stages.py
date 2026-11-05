# -*- coding: utf-8 -*-
"""
stages.py — các GIAI ĐOẠN của lần chạy TRAIN_V2 (SPEC §4A thứ tự M0 → M1 → M2 → M2′ → M3 → M4 → M5, §5–§7, §12, §13).

Mỗi giai đoạn nhận `Ctx` (một ô = base nhãn × horizon, đã nạp) và trả `StageOut` (bảng, OOF, ghi chú). Hàm ở đây KHÔNG đọc dữ liệu thật
và không ghi file: việc nạp ô (khóa GOLD), kiểm hash, thứ tự giai đoạn và ghi kết quả nằm ở scripts/run_train_v2.py. Nhờ vậy cùng một mã chạy
trên dữ liệu giả (kiểm đường ống) và dữ liệu thật.

Quy tắc cố định trong mã (SPEC §13, §15): cùng fold, cùng seed, cùng mô hình cho mọi tập cột; hai chiều down/up chạy riêng; phạm vi chính = từ 2021-01-01
(§5E, §14); hàng tin chỉ lọc OK cho S6/L6−L5/FULL vs FULL_MINUS_E_news; siêu tham số = hằng số trong code (đã đóng băng ở configs/train_v2_config.json).
`Profile` chỉ cho phép rút gọn (số cây/epoch/n_boot) khi dữ liệu GIẢ; ở chế độ thật bắt buộc Profile mặc định.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from train_v2.classic.lgbm_model import LGBMModel
from train_v2.classic.logit_model import LogisticModel
from train_v2.classic.rule_model import RuleModel, rule_factory
from train_v2.classic.xgb_model import XGBModel
from train_v2.common import ablation as AB
from train_v2.common import experiments as EX
from train_v2.common import groups as G
from train_v2.common import paths
from train_v2.common.folds import make_folds, summarize_folds, validate_folds
from train_v2.fusion import early_fusion_factory, late_fusion_factory
from train_v2.metrics import aggregate as AG

STAGES = ("S0_rule", "S1_baselines", "S2_single_source", "S3_logo_ladder", "S4_fusion", "S5_sequence", "S6_graph", "S7_generalization")
MAIN_BASES = ("R_n1_1pct_down", "R_n1_1pct_up")
HORIZONS = (1, 6, 24)
SCOPE_START = "2021-01-01"      # §5E/§14: phạm vi (b) = kết luận chính; (a) toàn kỳ chỉ cho ladder (S3)
SCOPES = {"from2021": SCOPE_START, "full": None}
# SPEC §5D
COIN_TYPE = {"USDC": "fiat_backed", "USDT": "fiat_backed", "DAI": "crypto_collateralized", "LUSD": "crypto_collateralized",
             "FRAX": "hybrid_algorithmic", "USDe": "synthetic", "UST": "failed_algorithmic"}


@dataclass(frozen=True)
class Profile:
    """Mặc định = cấu hình đóng băng. `quick` chỉ dùng được với dữ liệu giả (script từ chối ở chế độ thật)."""
    n_boot: int = AG.N_BOOT
    tree_cfg: Mapping[str, Any] = field(default_factory=dict)      # ghi đè cho LightGBM/XGBoost (vd. n_estimators)
    nn_cfg: Mapping[str, Any] = field(default_factory=dict)        # ghi đè cho M3/M5 (vd. epochs, device)
    quick: bool = False

    @staticmethod
    def quick_profile() -> "Profile":
        return Profile(n_boot=20, tree_cfg=dict(n_estimators=40), nn_cfg=dict(epochs=1, device="cpu", num_threads=2, batch_size=512), quick=True)


@dataclass
class Ctx:
    base: str
    horizon: int
    cell: pd.DataFrame
    group_map: Mapping[str, str]            # cột -> nhóm SPEC (đã bỏ nhóm nhiễu của dữ liệu giả)
    profile: Profile = field(default_factory=Profile)
    _folds: dict = field(default_factory=dict)

    @property
    def direction(self) -> str:
        return "down" if self.base.endswith("_down") else "up"

    @property
    def events(self) -> pd.DataFrame:
        return self.cell.attrs["events"]

    def folds(self, scheme: str = "loeo", scope: str = "from2021") -> list:
        key = (scheme, scope)
        if key not in self._folds:
            f = make_folds(self.cell, scheme, scope_start=SCOPES[scope])
            if errs := validate_folds(self.cell, f):
                raise ValueError(f"validate_folds lỗi ({scheme},{scope}): {errs[:3]}")
            self._folds[key] = f
        return self._folds[key]


@dataclass
class StageOut:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    oofs: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ mô hình
def _prob(factory) -> bool:
    return getattr(factory, "probabilistic", True)


def model_registry(ctx: Ctx) -> dict[str, tuple[Callable, dict]]:
    """Tên -> (factory, cfg). cfg = tham số ghi đè của Profile (rỗng ở chế độ thật => dùng DEFAULT_CFG đóng băng)."""
    from train_v2.graph import GATModel, GraphSAGEModel, PerCoinXGBModel
    from train_v2.seq import LSTMModel, TCNModel

    p, tree, nn = ctx.profile, dict(ctx.profile.tree_cfg), dict(ctx.profile.nn_cfg)
    dirv = f"M0_dir_{ctx.direction}"
    gm = dict(ctx.group_map)
    return {
        "M0": (RuleModel, {}), dirv: (rule_factory(dirv), {}),
        "M1": (LogisticModel, {}), "M2": (LGBMModel, tree), "M2p": (XGBModel, tree),
        "M4a": (early_fusion_factory(gm), tree), "M4b": (late_fusion_factory(gm), tree),
        "M3a": (TCNModel, nn), "M3b": (LSTMModel, nn),
        "M5x": (PerCoinXGBModel, tree), "M5a": (GraphSAGEModel, nn), "M5b": (GATModel, nn),
        "M5a_direct": (GraphSAGEModel, {**nn, "include_indirect": False}),
        "M5b_direct": (GATModel, {**nn, "include_indirect": False}),
    }


def full_cols(ctx: Ctx) -> list[str]:
    return G.logo_sets(ctx.group_map)["FULL"]


def _fs(ctx: Ctx, factory, cfg, cols, folds, *, coins=None, row_mask=None) -> dict:
    return EX.run_feature_set(ctx.cell, folds, factory, cols, events=ctx.events, horizon_h=ctx.horizon, n_boot=ctx.profile.n_boot,
                              cfg=(dict(cfg) if cfg else None), coins=coins, row_mask=row_mask)


def _cmp(ctx: Ctx, res: Mapping[str, dict], pairs: Sequence[tuple[str, str]], facs: Mapping[str, Callable], note: str = "") -> dict:
    out = {}
    for a, b in pairs:
        ba, bb = a.split("@")[0], b.split("@")[0]
        out[f"{a}_vs_{b}"] = AB._compare(res, a, b, ctx.events, ctx.horizon, ctx.profile.n_boot, prob_a=_prob(facs[ba]), prob_b=_prob(facs[bb]),
                                         reference_is_rule=(bb in ("M0", f"M0_dir_{ctx.direction}")), note=note)
    return out


def point_metrics(ctx: Ctx, oof: pd.DataFrame, *, probabilistic: bool = True) -> dict:
    """Số điểm (không bootstrap) trên một tập con OOF — dùng cho bảng theo coin / theo loại stablecoin."""
    P = AG._Prep(oof.reset_index(drop=True), ctx.events, horizon_h=ctx.horizon, probabilistic=probabilistic, exclude_lusd_only_clusters=False,
                 lookback_h=AG.LOOKBACK_H, event_region_days=AG.EVENT_REGION_DAYS)
    return {k: (float(v) if np.isscalar(v) else v) for k, v in P.stats(np.arange(P.U)).items()}


def breakdown(ctx: Ctx, name: str, oof: pd.DataFrame, *, probabilistic: bool = True) -> tuple[list[dict], list[dict]]:
    """Hàng cho per_coin_metrics và per_type_metrics (SPEC §5D, §16). Tập con không tính được => ghi `error`, không bỏ im lặng."""
    def one(sub: pd.DataFrame, **key) -> dict:
        row = dict(set=name, n_rows=int(len(sub)), n_pos_rows=int(sub["y"].sum()), **key)
        if row["n_pos_rows"] == 0:
            return {**row, "note": "không có hàng dương"}
        try:
            m = point_metrics(ctx, sub, probabilistic=probabilistic)
            return {**row, **{k: m.get(k) for k in ("pr_auc", "recall_rows_fpr1", "event_recall_fpr1", "lead_time_median_fpr1", "lead_time_p25_fpr1",
                                                    "lead_time_p75_fpr1", "fa_rows_per_month_coin_fpr1")}}
        except Exception as e:  # noqa: BLE001 — ghi lỗi vào bảng thay vì làm sập cả giai đoạn
            return {**row, "error": f"{type(e).__name__}: {e}"}
    coin_rows = [one(g, coin=c) for c, g in oof.groupby("coin")]
    typ = oof["coin"].map(COIN_TYPE).fillna("unknown")
    type_rows = [one(g, type=t, coins=",".join(sorted(g["coin"].unique()))) for t, g in oof.groupby(typ)]
    return coin_rows, type_rows


def _collect(ctx: Ctx, out: StageOut, res: Mapping[str, dict], facs: Mapping[str, Callable], *, tag: Optional[dict] = None,
             keep_oof: bool = True, do_breakdown: bool = False, prefix: str = "") -> None:
    """Gom bảng chuẩn từ một dict kết quả `run_feature_set`."""
    tag = tag or {}
    st = EX.results_table(res)
    st["set"] = prefix + st["set"]
    out.tables.setdefault("sets", []).append(st.assign(**tag))
    cal, rel, pf, op = [], [], [], []
    cor, typ = [], []
    for name, r in res.items():
        if r.get("status") != "OK":
            continue
        a, m = r["aggregate"], r["aggregate"]["metrics"]
        cal.append(dict(set=prefix + name, **{k: (m[k]["point"] if k in m else np.nan) for k in ("brier", "ece", "pr_auc")}))
        if a.get("reliability") is not None:
            rel.append(a["reliability"].assign(set=prefix + name))
        pf.append(a["per_fold"].assign(set=prefix + name))
        o = r["oof"]
        op.append(o.groupby("fold_id").agg(theta=("theta", "first"), theta5=("theta5", "first"), n_test=("row", "size"), n_pos=("y", "sum"),
                                           calibrated=("calibrated", "first")).reset_index().assign(set=prefix + name))
        if keep_oof:
            out.oofs[prefix + name] = o
        if do_breakdown:
            fac = facs.get(name.split("@")[0])
            c_rows, t_rows = breakdown(ctx, prefix + name, o, probabilistic=(_prob(fac) if fac is not None else True))
            cor += c_rows; typ += t_rows
    for key, parts in (("calibration", [pd.DataFrame(cal)]), ("reliability", rel), ("per_fold", pf), ("operating_points", op),
                       ("per_coin", [pd.DataFrame(cor)]), ("per_type", [pd.DataFrame(typ)])):
        parts = [p for p in parts if len(p)]
        if parts:
            out.tables.setdefault(key, []).append(pd.concat(parts, ignore_index=True).assign(**tag))


def _finish(out: StageOut) -> StageOut:
    out.tables = {k: (pd.concat(v, ignore_index=True) if isinstance(v, list) else v) for k, v in out.tables.items()}
    return out


def _add_cmp(out: StageOut, cmp: Mapping[str, dict], tag: Optional[dict] = None) -> None:
    out.tables.setdefault("comparisons", []).append(AB.comparison_table(cmp).assign(**(tag or {})))


# ------------------------------------------------------------------ S0
def s0_rule(ctx: Ctx) -> StageOut:
    """M0 (|A_dev_signed|, D7) và biến thể theo chiều; kèm cohort hàng có A_dev_signed (D8)."""
    reg = model_registry(ctx)
    dirv = f"M0_dir_{ctx.direction}"
    facs = {k: v[0] for k, v in reg.items()}
    f = ctx.folds()
    mask = G.rows_with_column_not_na(ctx.cell, "A_dev_signed")
    out = StageOut()
    out.tables["folds"] = summarize_folds(f).assign(scheme="loeo", scope="from2021")
    for tag, rm in (("", None), ("@dev", mask)):
        res = {n + tag: _fs(ctx, facs[n], reg[n][1], ["A_dev_signed"], f, row_mask=rm) for n in ("M0", dirv)}
        _collect(ctx, out, res, facs, tag=dict(cohort="dev_notna" if tag else "all"))
        _add_cmp(out, _cmp(ctx, res, [(dirv + tag, "M0" + tag)], facs), tag=dict(cohort="dev_notna" if tag else "all"))
    out.notes.append("M0 là baseline chính (D7); M0_dir_* là baseline phụ, không chọn bản tốt hơn. Cohort `dev_notna` theo D8.")
    return _finish(out)


# ------------------------------------------------------------------ S1
def s1_baselines(ctx: Ctx) -> StageOut:
    reg = model_registry(ctx)
    facs = {k: v[0] for k, v in reg.items()}
    f, cols = ctx.folds(), full_cols(ctx)
    mask = G.rows_with_column_not_na(ctx.cell, "A_dev_signed")
    out = StageOut()
    for tag, rm in (("", None), ("@dev", mask)):
        res = {}
        for n in ("M0", "M1", "M2", "M2p"):
            res[n + tag] = _fs(ctx, facs[n], reg[n][1], ["A_dev_signed"] if n == "M0" else cols, f, row_mask=rm)
        cohort = dict(cohort="dev_notna" if tag else "all")
        _collect(ctx, out, res, facs, tag=cohort, do_breakdown=not tag)
        pairs = [(a + tag, b + tag) for a, b in (("M1", "M0"), ("M2", "M0"), ("M2p", "M0"), ("M2", "M1"), ("M2p", "M2"))]
        _add_cmp(out, _cmp(ctx, res, pairs, facs), tag=cohort)
    out.notes.append("Cột `NO_LIFT_OVER_RULE` ở bảng so sánh với M0 (SPEC §4). Mọi mô hình dùng cùng fold LOEO, phạm vi từ 2021.")
    return _finish(out)


# ------------------------------------------------------------------ S2
def s2_single_source(ctx: Ctx) -> StageOut:
    reg = model_registry(ctx)
    facs = {k: v[0] for k, v in reg.items()}
    f = ctx.folds()
    sets = G.single_source_sets(ctx.group_map)
    common = G.common_coins(ctx.cell, ctx.group_map)
    news_ok = AB.news_ok_mask(ctx.cell)
    allc = sorted(ctx.cell["coin"].unique())
    out = StageOut()
    for mname in ("M1", "M2", "M2p"):
        fac, cfg = reg[mname]
        for ch in ("own", "common"):
            res = {}
            for sname, cols in sets.items():
                coins = (allc if sname == "S_FULL" else G.eligible_coins(ctx.cell, cols)) if ch == "own" else common
                rm = news_ok if sname == "S6" else None            # SPEC §5E: tin chỉ trên hàng OK
                res[sname] = _fs(ctx, fac, cfg, cols, f, coins=coins, row_mask=rm)
            coins = allc if ch == "own" else common
            res["S_FULL@OK"] = _fs(ctx, fac, cfg, sets["S_FULL"], f, coins=coins, row_mask=news_ok)   # tham chiếu cùng hàng với S6
            _collect(ctx, out, res, facs, tag=dict(model=mname, cohort=ch), keep_oof=False,
                     do_breakdown=(mname == "M2" and ch == "common"))
    out.notes += ["Kết luận nguồn rút từ cohort `common` (D10); `own` để xem độ nhạy.",
                  "S6 chạy trên hàng E_news_coverage_status=OK; so S6 với `S_FULL@OK` (cùng hàng), không so với S1…S5 trên mọi hàng.",
                  "Bảng per_type chỉ ghi cho M2/common (RQ1-E4); type có < 2 coin đủ nguồn => INSUFFICIENT_TYPE_COVERAGE khi diễn giải."]
    return _finish(out)


# ------------------------------------------------------------------ S3
def s3_logo_ladder(ctx: Ctx) -> StageOut:
    fac, cfg = model_registry(ctx)["M2"]
    common = G.common_coins(ctx.cell, ctx.group_map)
    out = StageOut()
    kw = dict(events=ctx.events, horizon_h=ctx.horizon, n_boot=ctx.profile.n_boot, cfg=(dict(cfg) if cfg else None))
    for scope, kind_list in (("from2021", ("logo", "ladder")), ("full", ("ladder",))):
        folds = ctx.folds("loeo", scope)
        for ch in ("all", "common"):
            coins = None if ch == "all" else common
            for kind in kind_list:
                run = (AB.run_logo(ctx.cell, folds, fac, ctx.group_map, coins=coins, **kw) if kind == "logo" else
                       AB.run_ladder(ctx.cell, folds, fac, ctx.group_map, coins=coins, rule_factory_l0=RuleModel, **kw))
                tag = dict(model="M2", scope=scope, cohort=ch, kind=kind)
                out.tables.setdefault("sets", []).append(AB.sets_table(run).assign(**tag))
                out.tables.setdefault("comparisons", []).append(AB.comparison_table(run["comparisons"]).assign(**tag))
    out.notes += ["Phạm vi chính = from2021; `full` chỉ cho ladder (SPEC §5E).", "Kết luận từ cohort `common`; L6−L5 và FULL vs FULL_MINUS_E_news chỉ trên hàng tin OK (@OK).",
                  "Chưa làm: test `L5(v4.10 bỏ E_news) == L5(v4.7)` và sensitivity available = +0/+3/+6h của tin (cần dữ liệu/builder riêng)."]
    return _finish(out)


# ------------------------------------------------------------------ S4–S6
def _model_stage(ctx: Ctx, names: Sequence[str], pairs: Sequence[tuple[str, str]], notes: Sequence[str], *, breakdown_all: bool = False) -> StageOut:
    reg = model_registry(ctx)
    facs = {k: v[0] for k, v in reg.items()}
    f, cols = ctx.folds(), full_cols(ctx)
    res = {}
    for n in names:
        fac, cfg = reg[n]
        res[n] = _fs(ctx, fac, cfg, ["A_dev_signed"] if n == "M0" else cols, f)
    out = StageOut()
    _collect(ctx, out, res, facs, do_breakdown=breakdown_all)
    _add_cmp(out, _cmp(ctx, res, pairs, facs))
    out.notes += list(notes)
    return _finish(out)


def s4_fusion(ctx: Ctx) -> StageOut:
    return _model_stage(ctx, ("M0", "M1", "M2", "M4a", "M4b"),
                        [("M4a", "M2"), ("M4b", "M2"), ("M4b", "M4a"), ("M4a", "M1"), ("M4b", "M1"), ("M4a", "M0"), ("M4b", "M0")],
                        ["Bảng calibration (Brier, ECE) và reliability theo từng mô hình; hàng 'best single-source' lấy từ S2 khi lập báo cáo tổng.",
                         "Late Fusion: thiếu modality theo D12 (NaN → trung bình train + __isna)."])


def s5_sequence(ctx: Ctx) -> StageOut:
    return _model_stage(ctx, ("M0", "M2", "M3a", "M3b"), [("M3a", "M2"), ("M3b", "M2"), ("M3b", "M3a"), ("M3a", "M0"), ("M3b", "M0")],
                        ["M3a TCN / M3b LSTM: cửa sổ 24h, epoch cố định, không early stopping (D13). M3c không làm: SKIPPED_INSUFFICIENT_POWER."])


def s6_graph(ctx: Ctx) -> StageOut:
    return _model_stage(ctx, ("M2", "M5x", "M5a", "M5b", "M5a_direct", "M5b_direct"),
                        [("M5a", "M5x"), ("M5b", "M5x"), ("M5b", "M5a"), ("M5a_direct", "M5x"), ("M5b_direct", "M5x"), ("M5a", "M5a_direct"),
                         ("M5b", "M5b_direct"), ("M5a", "M2"), ("M5b", "M2")],
                        ["M5x = XGBoost từng coin, không láng giềng (RQ3-E1). *_direct = đồ thị nhạy cảm chỉ cạnh trực tiếp (D14); báo cạnh đồ thị chính.",
                         "Bảng per_coin cho node thứ cấp; phân tích sự kiện Terra/SVB (RQ3-E3) và attention (RQ3-E5) làm sau từ OOF đã lưu.",
                         "M5c không làm: SKIPPED_INSUFFICIENT_POWER."], breakdown_all=True)


# ------------------------------------------------------------------ S7
def s7_generalization(ctx: Ctx) -> StageOut:
    reg = model_registry(ctx)
    facs = {k: v[0] for k, v in reg.items()}
    cols = full_cols(ctx)
    out = StageOut()
    pr = {}
    for scheme in ("loeo", "loso", "walkforward"):
        f = ctx.folds(scheme)
        res = {}
        for n in ("M0", "M2"):
            res[n] = _fs(ctx, facs[n], reg[n][1], ["A_dev_signed"] if n == "M0" else cols, f)
        _collect(ctx, out, res, facs, tag=dict(scheme=scheme), keep_oof=False)
        _add_cmp(out, _cmp(ctx, res, [("M2", "M0")], facs), tag=dict(scheme=scheme))
        if res["M2"]["status"] == "OK":
            pr[scheme] = res["M2"]["aggregate"]["metrics"]["pr_auc"]["point"]
    if "loeo" in pr:
        out.tables["generalization_delta"] = pd.DataFrame([dict(model="M2", from_scheme=a, to_scheme="loeo", pr_auc_from=pr[a], pr_auc_loeo=pr["loeo"],
                                                                delta_pr_auc=pr[a] - pr["loeo"]) for a in ("walkforward", "loso") if a in pr])
    out.notes += ["Walk-forward cho `cảnh báo giả/tháng` (D4). Cột `delta_pr_auc` = PR-AUC(walk-forward hoặc LOSO) − PR-AUC(LOEO), M2.",
                  "Chưa làm: random split theo hàng (chỉ corroboration leakage, §6E)."]
    return _finish(out)


STAGE_FUNCS = {"S0_rule": s0_rule, "S1_baselines": s1_baselines, "S2_single_source": s2_single_source, "S3_logo_ladder": s3_logo_ladder,
               "S4_fusion": s4_fusion, "S5_sequence": s5_sequence, "S6_graph": s6_graph, "S7_generalization": s7_generalization}
assert tuple(STAGE_FUNCS) == STAGES
