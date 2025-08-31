"""Data loader for OHLC (Open-High-Low-Close) bars.

This module provides a class to load minute-level OHLCV data,
compute additional technical and realized-volatility features, align
with LOB timestamps, and yield sliding windows for model training.

The loader expects a CSV or Parquet file containing at least the
following columns:

    timestamp: integer or ISO formatted time (UTC assumed unless timezone specified)
    open: float
    high: float
    low: float
    close: float
    volume: float

Feature engineering adds log returns, range, realized volatility and
additional indicators such as RSI and MACD if configured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd
import pytz
import torch
from torch.utils.data import Dataset


@dataclass
class OhlcConfig:
    """Configuration for OHLC loading and feature engineering."""

    ohlc_path: Optional[str] = None
    timezone: str = "UTC"
    window_length: int = 16
    features: Dict[str, bool] = None
    train_start: str = ""
    train_end: str = ""
    val_end: str = ""
    test_end: str = ""


def _compute_technical_indicators(df: pd.DataFrame, config: OhlcConfig) -> pd.DataFrame:
    """Compute log returns and optional indicators on a minute-level OHLC dataframe.

    Parameters
    ----------
    df: pd.DataFrame
        Dataframe indexed by timestamp (datetime64) with open, high, low, close, volume.
    config: OhlcConfig
        Configuration containing flags for indicator computation.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional columns appended.
    """
    # Ensure ascending order
    df = df.sort_index()

    # Log return
    df["log_return"] = np.log(df["close"]).diff().fillna(0.0)
    # Range (high - low)
    df["range"] = df["high"] - df["low"]
    # Realized volatility (window of 5 minutes) as sqrt of sum of squared returns
    rv_window = 5
    df["rv"] = np.sqrt((df["log_return"] ** 2).rolling(rv_window).sum()).fillna(0.0)
    # Bipower variation (two consecutive absolute returns product)
    df["bipower"] = (abs(df["log_return"]) * abs(df["log_return"].shift(1))).rolling(rv_window).mean().fillna(0.0)
    # Exponential moving average of returns
    df["ema_return"] = df["log_return"].ewm(span=10, adjust=False).mean()

    if config.features:
        if config.features.get("use_rsi", False):
            df["rsi"] = _compute_rsi(df["close"], period=14)
        if config.features.get("use_macd", False):
            macd, macd_signal, macd_hist = _compute_macd(df["close"])
            df["macd"] = macd
            df["macd_signal"] = macd_signal
        if config.features.get("use_bipower", False):
            # bipower already computed
            pass
    return df


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute the Relative Strength Index (RSI)."""
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(0.0)


def _compute_macd(series: pd.Series, span_short: int = 12, span_long: int = 26, span_signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram."""
    ema_short = series.ewm(span=span_short, adjust=False).mean()
    ema_long = series.ewm(span=span_long, adjust=False).mean()
    macd_line = ema_short - ema_long
    signal = macd_line.ewm(span=span_signal, adjust=False).mean()
    hist = macd_line - signal
    return macd_line.fillna(0.0), signal.fillna(0.0), hist.fillna(0.0)


class OhlcDataset(Dataset):
    """PyTorch dataset that yields sliding windows of OHLC features and labels.

    Each item corresponds to a window of length `window_length` (e.g. 16 minutes)
    ending at time `t`, and produces a label for the minute immediately after the window.

    If `use_labels` is False, labels will be None (useful for inference).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        config: OhlcConfig,
        use_labels: bool = True,
    ) -> None:
        self.config = config
        # Compute features
        df_feat = _compute_technical_indicators(df.copy(), config)
        # Align index to timezone
        tz = pytz.timezone(config.timezone)
        df_feat.index = pd.to_datetime(df_feat.index).tz_localize("UTC").tz_convert(tz)
        # Keep only needed columns
        self.feature_cols = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "log_return",
            "range",
            "rv",
            "bipower",
            "ema_return",
        ]
        if config.features:
            if config.features.get("use_rsi", False):
                self.feature_cols.append("rsi")
            if config.features.get("use_macd", False):
                self.feature_cols.extend(["macd", "macd_signal"])
        # Fill missing values
        df_feat[self.feature_cols] = df_feat[self.feature_cols].fillna(0.0)
        # Slice time range
        df_feat = df_feat[config.train_start : config.test_end]
        # Convert to numpy arrays
        self.data = df_feat[self.feature_cols].values.astype(np.float32)
        # Compute targets (future log_return and risk as volatility)
        self.use_labels = use_labels
        if use_labels:
            # Target return: log_return at t+1
            log_returns = df_feat["log_return"].values.astype(np.float32)
            # Risk: realized volatility over next 5 minutes
            rv_future = df_feat["rv"].values.astype(np.float32)
            # Direction labels: -1/0/1 based on sign of future log_return
            direction = np.sign(log_returns).astype(np.int64)
            direction[direction < 0] = 0  # map -1 -> 0 for class 0
            direction[direction > 0] = 2  # map +1 -> 2 for class 2
            direction[np.isclose(log_returns, 0.0)] = 1  # neutral
            # Shift by one to align with windows
            self.targets_return = np.roll(log_returns, -1)
            self.targets_risk = np.roll(rv_future, -1)
            self.targets_direction = np.roll(direction, -1)
        # Determine valid indices (exclude last label)
        self.window = config.window_length
        self.length = len(df_feat) - self.window - 1

    def __len__(self) -> int:
        return max(self.length, 0)

    def __getitem__(self, idx: int):
        # Extract window of features
        window_data = self.data[idx : idx + self.window]  # shape (window, features)
        window_tensor = torch.from_numpy(window_data)
        if self.use_labels:
            target_return = torch.tensor(self.targets_return[idx + self.window], dtype=torch.float32)
            target_risk = torch.tensor(self.targets_risk[idx + self.window], dtype=torch.float32)
            target_direction = torch.tensor(self.targets_direction[idx + self.window], dtype=torch.long)
            return window_tensor, (target_direction, target_return, target_risk)
        return window_tensor, None