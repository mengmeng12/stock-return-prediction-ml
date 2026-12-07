"""Offline, causal AAPL next-day simple-return forecasting.

Only AAPL is used; the other supplied tickers may retain pre-listing NaNs.
Weights are loaded relative to this file, never relative to the caller's cwd.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

LOOKBACK = 20
RAW_LOOKBACK = 40
BASE_FEATURES = [
    "total_return_pct", "intraday_return_pct", "range_pct",
    "overnight_gap_pct", "split_corrected_log_volume_change", "missing_bar",
]
REGIME_FEATURES = BASE_FEATURES + ["trailing_20d_vol_pct", "trailing_20d_mean_pct"]


def simple_returns(frame: pd.DataFrame) -> pd.Series:
    """The assignment's exact total simple return; never fill missing labels."""
    return (frame["Close"] * frame["Factor"] + frame["Div"]) / frame["Close"].shift(1) - 1


def make_features(frame: pd.DataFrame, mode: str = "base") -> pd.DataFrame:
    """Features for close-of-day d, to be used only for predictions after d.

    Fixed percentage units avoid fitted full-history scalers. No backward fill,
    price levels, adjusted close, dates, or future-dependent statistics are used.
    Missing input values become neutral zero plus an explicit missing indicator.
    """
    if mode not in ("base", "regime"):
        raise ValueError("mode must be base or regime")
    required = ["Close", "Open", "High", "Low", "Volume", "Factor", "Div"]
    d = frame[required].astype(float).copy()
    for col in ["Close", "Open", "High", "Low", "Volume", "Factor"]:
        d[col] = d[col].where(d[col] > 0)
    previous = d["Close"].shift(1)
    returns = simple_returns(d)
    missing = d.isna().any(axis=1) | previous.isna() | d["Volume"].shift(1).isna()
    out = pd.DataFrame({
        "total_return_pct": 100 * returns,
        "intraday_return_pct": 100 * (d["Close"] / d["Open"] - 1),
        "range_pct": 100 * (d["High"] - d["Low"]) / d["Close"],
        "overnight_gap_pct": 100 * (d["Open"] * d["Factor"] / previous - 1),
        "split_corrected_log_volume_change": np.log(
            d["Volume"] / d["Factor"] / d["Volume"].shift(1)
        ).clip(-5, 5),
        "missing_bar": missing.astype(float),
    }, index=frame.index)
    if mode == "regime":
        out["trailing_20d_vol_pct"] = 100 * returns.rolling(20, min_periods=20).std(ddof=0)
        out["trailing_20d_mean_pct"] = 100 * returns.rolling(20, min_periods=20).mean()
    return out.replace([np.inf, -np.inf], np.nan).fillna(0).clip(-20, 20).astype(np.float32)


class ReturnNet(nn.Module):
    """Small unidirectional GRU/LSTM or left-padded causal convolution.

    Input: (batch, time=20, feature=6 or 8). Output: percentage-point return.
    The causal CNN's final step sees the last 15 days (dilations 1, 2, 4).
    """

    def __init__(self, kind: str, n_features: int, hidden: int = 12) -> None:
        super().__init__()
        self.kind = kind
        if kind in ("GRU", "LSTM"):
            layer = nn.GRU if kind == "GRU" else nn.LSTM
            self.sequence = layer(n_features, hidden, batch_first=True)
        elif kind == "CNN":
            self.convs = nn.ModuleList([
                nn.Conv1d(n_features, hidden, 3, dilation=1),
                nn.Conv1d(hidden, hidden, 3, dilation=2),
                nn.Conv1d(hidden, hidden, 3, dilation=4),
            ])
        else:
            raise ValueError("Unknown architecture")
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "CNN":
            z = x.transpose(1, 2)
            for conv in self.convs:
                z = torch.tanh(conv(F.pad(z, (2 * conv.dilation[0], 0))))
            z = z[:, :, -1]
        else:
            z, _ = self.sequence(x)
            z = z[:, -1, :]
        return self.head(self.dropout(z)).squeeze(-1)


def save_model(model: ReturnNet, mode: str, path: Path) -> None:
    """Save numeric state arrays and scalar configuration; no pickled objects."""
    arrays = {f"state__{k}": v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(
        path, kind=np.array(model.kind), mode=np.array(mode),
        hidden=np.array(model.head.in_features), **arrays,
    )
    _load_model.cache_clear()


@lru_cache(maxsize=1)
def _load_model() -> tuple:
    """Load once per process; safe numeric-only NPZ portable across devices."""
    torch.set_num_threads(1)
    path = Path(__file__).resolve().with_name("final_model.npz")
    with np.load(path, allow_pickle=False) as data:
        mode = str(data["mode"].item())
        names = BASE_FEATURES if mode == "base" else REGIME_FEATURES
        model = ReturnNet(str(data["kind"].item()), len(names), int(data["hidden"].item()))
        state = {k[7:]: torch.from_numpy(data[k].copy()) for k in data.files if k.startswith("state__")}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, mode


def predict_next(history: dict[str, pd.DataFrame]) -> float:
    """Predict day t using only supplied rows through t-1; return simple units."""
    if "AAPL" not in history or len(history["AAPL"]) < RAW_LOOKBACK:
        raise ValueError("At least 40 historical AAPL rows are required")
    model, mode = _load_model()
    recent = history["AAPL"].iloc[-RAW_LOOKBACK:]
    x = make_features(recent, mode).iloc[-LOOKBACK:].to_numpy(copy=True)
    with torch.no_grad():
        prediction = model(torch.from_numpy(x).unsqueeze(0)).item() / 100
    if not np.isfinite(prediction):
        raise ValueError("Nonfinite model prediction")
    return float(prediction)
