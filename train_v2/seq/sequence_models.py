# -*- coding: utf-8 -*-
"""
sequence_models.py — M3a TCN và M3b LSTM (SPEC §4A). Hiện thực `interfaces.Model`, chạy qua `runner.run_folds` như mọi mô hình.

Đầu vào mỗi mẫu = cửa sổ T=24 giờ gần nhất (≤ t) của CÙNG coin, tạo tại chỗ theo chỉ số từ ma trận đặc trưng đã chuẩn hoá (seq/windows.py).
Tiền xử lý = đúng M1 (D9): cắt đuôi phân vị [0.1, 99.9] của TRAIN, chuẩn hoá theo train, thiếu => trung bình train (z=0) + cột `__isna`;
thêm 1 kênh "giờ vắng" cho giờ không có hàng trong cell. Không điền 0 vào dữ liệu thô; thống kê chỉ từ hàng TRAIN của fold.
Huấn luyện (tiền đăng ký, KHÔNG tuning, KHÔNG early stopping trên validation — nhất quán D2; quyết định D13): số epoch cố định, AdamW,
BCEWithLogits với pos_weight = clip(sqrt(n_neg/n_pos), 1, cap) tính từ train; điểm xác suất được runner hiệu chỉnh Platt trên validation.
`needs_context=True`: runner truyền cfg["__context"] (đặc trưng tất cả hàng của cell, KHÔNG nhãn). Validation bị bỏ qua khi fit.
torch được import trễ để module import được khi chưa cài torch.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from train_v2.classic import logit_model
from train_v2.classic.logit_model import LogisticModel
from train_v2.common.interfaces import Model

from .windows import CellContext

DEFAULT_CFG: dict[str, Any] = dict(
    window=24,                # giờ; phải ≤ 24 để cửa sổ không chạm vùng test (embargo 24h)
    epochs=8,                 # CỐ ĐỊNH, không early stopping
    batch_size=512,
    lr=1e-3,
    weight_decay=1e-4,
    dropout=0.1,
    pos_weight_cap=30.0,
    tcn_channels=32,
    tcn_kernel=3,
    tcn_dilations=(1, 2, 4, 8),   # trường nhìn = 1 + 2*(1+2+4+8) = 31 ≥ 24
    lstm_hidden=32,
    device="auto",            # "auto" = cuda nếu có, ngược lại cpu (GPU không bảo đảm bit-exact)
    num_threads=2,
    grad_clip=1.0,
)


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError("Cần PyTorch cho M3/M5 (xem README mục 3). Không có trong requirements.txt.") from e
    return torch


def pick_device(torch, name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_net(kind: str, c_in: int, p: dict):
    torch = _torch()
    nn = torch.nn

    class _Chomp(nn.Module):
        def __init__(self, k): super().__init__(); self.k = k
        def forward(self, x): return x[:, :, :-self.k] if self.k else x

    class _Block(nn.Module):
        def __init__(self, cin, cout, k, d, drop):
            super().__init__()
            pad = (k - 1) * d                                  # nhân quả: chỉ nhìn quá khứ
            self.conv = nn.Conv1d(cin, cout, k, padding=pad, dilation=d)
            self.chomp, self.act, self.drop = _Chomp(pad), nn.ReLU(), nn.Dropout(drop)
            self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        def forward(self, x):
            return self.act(self.drop(self.act(self.chomp(self.conv(x)))) + self.res(x))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            ch, blocks, cin = p["tcn_channels"], [], c_in
            for d in p["tcn_dilations"]:
                blocks.append(_Block(cin, ch, p["tcn_kernel"], d, p["dropout"])); cin = ch
            self.net, self.head = nn.Sequential(*blocks), nn.Linear(ch, 1)
        def forward(self, x):                                  # x: (B, T, C)
            h = self.net(x.transpose(1, 2))                    # (B, ch, T)
            return self.head(h[:, :, -1]).squeeze(-1)          # bước cuối = thời điểm t

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(c_in, p["lstm_hidden"], batch_first=True)
            self.drop, self.head = nn.Dropout(p["dropout"]), nn.Linear(p["lstm_hidden"], 1)
        def forward(self, x):
            o, _ = self.rnn(x)
            return self.head(self.drop(o[:, -1, :])).squeeze(-1)

    return {"tcn": TCN, "lstm": LSTM}[kind]()


def fit_prep(X_train: pd.DataFrame) -> LogisticModel:
    """Tiền xử lý của M1 (D9) fit CHỈ trên train. Tái dùng đúng mã của M1 để hai mô hình nhất quán."""
    prep = LogisticModel(0)
    prep._fit_prep(X_train, dict(logit_model.DEFAULT_CFG))
    if not prep.feature_names_:
        raise ValueError("Mọi cột bị bỏ khi tiền xử lý (toàn NaN/hằng trong train)")
    return prep


def pos_weight(y: np.ndarray, cap: float) -> float:
    n_pos = max(int(y.sum()), 1)
    return float(np.clip(np.sqrt(max(len(y) - n_pos, 1) / n_pos), 1.0, cap))


class _SeqBase(Model):
    kind = "tcn"
    probabilistic = True
    needs_context = True

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.cfg: dict[str, Any] = dict(DEFAULT_CFG)
        self.columns: list[str] = []
        self.prep: Optional[LogisticModel] = None
        self.ctx: Optional[CellContext] = None
        self._Z: Optional[np.ndarray] = None       # (n_cell + 1, C) float32; hàng cuối = 0 (đệm cho giờ vắng)
        self.net = None
        self.device = None
        self.loss_history_: list[float] = []

    # ---- chuẩn bị đầu vào --------------------------------------------------------------------------------
    def _set_context(self, context: dict) -> None:
        Xall = context["X"]
        if list(Xall.columns) != self.columns:
            raise ValueError("Cột ngữ cảnh khác cột train")
        Z = self.prep._transform(Xall).astype(np.float32)
        self._Z = np.vstack([Z, np.zeros((1, Z.shape[1]), np.float32)])
        self.ctx = CellContext(context["coin"], context["event_ts"])

    def _batch(self, pos: np.ndarray):
        torch = _torch()
        w = self.ctx.window_pos(pos, self.cfg["window"])                    # (B, T), -1 = vắng
        absent = (w < 0)
        idx = np.where(absent, self._Z.shape[0] - 1, w)
        x = self._Z[idx]                                                    # (B, T, C)
        x = np.concatenate([x, absent[..., None].astype(np.float32)], axis=2)
        return torch.from_numpy(x).to(self.device)

    # ---- Model API ---------------------------------------------------------------------------------------
    def fit(self, X_train, y_train, X_val, y_val, cfg):
        torch = _torch()
        cfg = dict(cfg or {})
        context = cfg.pop("__context", None)
        if context is None:
            raise ValueError(f"{self.name} cần cfg['__context'] (dùng run_folds)")
        self.cfg = {**DEFAULT_CFG, **{k: v for k, v in cfg.items() if not k.startswith("__")}}
        if self.cfg["window"] > 24:
            raise ValueError("window > 24h có thể chạm vùng test (embargo 24h)")
        y = np.asarray(y_train, dtype=np.float32)
        if len(np.unique(y)) < 2:
            raise ValueError("Train chỉ có một lớp")
        self.columns = list(X_train.columns)
        self.prep = fit_prep(X_train)                                       # thống kê chỉ từ train
        self._set_context(context)
        torch.manual_seed(self.seed)
        torch.set_num_threads(int(self.cfg["num_threads"]))
        self.device = pick_device(torch, self.cfg["device"])
        c_in = self._Z.shape[1] + 1
        self.net = make_net(self.kind, c_in, self.cfg).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(y, self.cfg["pos_weight_cap"]), device=self.device))
        pos = X_train.index.to_numpy(dtype=np.int64)                        # vị trí hàng của train trong cell
        rng = np.random.default_rng(self.seed)
        bs = int(self.cfg["batch_size"])
        self.net.train()
        for _ in range(int(self.cfg["epochs"])):
            order, tot = rng.permutation(len(pos)), 0.0
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                xb, yb = self._batch(pos[b]), torch.from_numpy(y[b]).to(self.device)
                opt.zero_grad()
                loss = lossf(self.net(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg["grad_clip"])
                opt.step()
                tot += float(loss.detach()) * len(b)
            self.loss_history_.append(tot / len(pos))
        self.net.eval()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        torch = _torch()
        if self.net is None:
            raise RuntimeError("Gọi fit() trước")
        if list(X.columns) != self.columns:
            raise ValueError("Thứ tự/tên cột khi dự đoán khác lúc fit")
        pos = X.index.to_numpy(dtype=np.int64)
        out = np.empty(len(pos), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(pos), 2048):
                out[s:s + 2048] = torch.sigmoid(self.net(self._batch(pos[s:s + 2048]))).cpu().numpy()
        return out


class TCNModel(_SeqBase):
    name = "M3a_tcn"
    kind = "tcn"


class LSTMModel(_SeqBase):
    name = "M3b_lstm"
    kind = "lstm"
