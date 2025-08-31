"""Synthetic data generator for OHLC and LOB data.

This module provides functions to create synthetic minute-level OHLC
data and corresponding limit order book snapshots. The synthetic data
is used to ensure that the pipeline runs end-to-end without access to
proprietary datasets. While the generated data does not reflect real
market dynamics, it preserves basic structure and dimensionality.
"""

from __future__ import annotations

import numpy as np


def generate_synthetic_ohlc(minutes: int) -> np.ndarray:
    """Generate synthetic OHLCV data for a given number of minutes.

    Each row corresponds to a minute with columns: open, high, low, close, volume.
    The prices follow a random walk with small random fluctuations.

    Parameters
    ----------
    minutes: int
        Number of minutes to simulate.

    Returns
    -------
    np.ndarray
        Array of shape (minutes, 5).
    """
    # Initialize prices
    prices = np.zeros((minutes, 4), dtype=np.float32)
    volume = np.random.lognormal(mean=2.0, sigma=0.3, size=minutes).astype(np.float32)
    base = 100.0
    for t in range(minutes):
        if t == 0:
            open_price = base
        else:
            open_price = prices[t - 1, 3]  # previous close
        # Simulate random walk with volatility
        change = np.random.normal(scale=0.01)
        close_price = open_price * (1 + change)
        high = max(open_price, close_price) * (1 + np.random.rand() * 0.01)
        low = min(open_price, close_price) * (1 - np.random.rand() * 0.01)
        prices[t] = [open_price, high, low, close_price]
    return np.column_stack((prices, volume))


def generate_synthetic_lob(minutes: int, snapshots_per_minute: int, depth: int) -> np.ndarray:
    """Generate synthetic LOB snapshots.

    The LOB is represented as a tensor of shape (minutes, snapshots_per_minute, depth * 2),
    where the last dimension concatenates bid and ask levels. We simulate a simple
    supply/demand pattern with random noise.

    Parameters
    ----------
    minutes: int
        Number of minutes to simulate.
    snapshots_per_minute: int
        Number of snapshots per minute.
    depth: int
        Number of price levels on each side (bid/ask).

    Returns
    -------
    np.ndarray
        Array of shape (minutes, snapshots_per_minute, depth * 2).
    """
    lob = np.zeros((minutes, snapshots_per_minute, depth * 2), dtype=np.float32)
    for m in range(minutes):
        # Random base price for this minute
        base_price = 100 + np.random.normal(scale=0.5)
        for s in range(snapshots_per_minute):
            # Bid prices decrease away from base; ask prices increase
            bid_prices = base_price - np.arange(depth) * 0.01
            ask_prices = base_price + np.arange(depth) * 0.01
            # Random sizes from lognormal
            bid_sizes = np.random.lognormal(mean=1.0, sigma=0.5, size=depth)
            ask_sizes = np.random.lognormal(mean=1.0, sigma=0.5, size=depth)
            # Interleave price and size pairs if needed; here we just stack sizes
            snapshot = np.concatenate([bid_sizes, ask_sizes]).astype(np.float32)
            lob[m, s] = snapshot
    return lob