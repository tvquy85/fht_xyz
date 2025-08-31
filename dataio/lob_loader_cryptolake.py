"""Loader for proprietary Crypto Lake LOB data.

This module defines a dataset class that reads Level‑2 or Level‑3 order book
data purchased from Crypto Lake. The data is aligned into minute buckets,
each containing a fixed number of snapshots (e.g. 60 per minute). Each
snapshot includes price and size for multiple depth levels on the bid and ask
sides. If the specified files are not available, a synthetic generator
provides fallback data.
"""

from __future__ import annotations

import os
import glob
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .synthetic_generator import generate_synthetic_lob


@dataclass
class LOBConfig:
    """Configuration for LOB loading."""

    lob_path: Optional[str] = None
    snapshots_per_minute: int = 60
    depth: int = 20
    window_length: int = 16
    train_start: str = ""
    train_end: str = ""
    val_end: str = ""
    test_end: str = ""


class CryptoLakeLOBDataset(Dataset):
    """Dataset reading Crypto Lake order book snapshots.

    Each sample corresponds to one minute: a tensor of shape
    (snapshots_per_minute, depth * 2) representing bid and ask levels,
    optionally accompanied by masks indicating missing snapshots. The dataset
    yields sliding windows of length `window_length` across minutes.
    """

    def __init__(self, config: LOBConfig, synthetic: bool = False) -> None:
        self.config = config
        self.synthetic = synthetic
        if not synthetic and config.lob_path and os.path.exists(config.lob_path):
            # Attempt to read binary files from directory
            self.lob_data = self._load_lob_files(config.lob_path)
        else:
            # Fallback to synthetic generator
            num_minutes = 1000  # generate manageable amount
            self.lob_data = generate_synthetic_lob(
                minutes=num_minutes,
                snapshots_per_minute=config.snapshots_per_minute,
                depth=config.depth,
            )
        self.window = config.window_length
        # Determine number of samples
        self.length = len(self.lob_data) - self.window

    def _load_lob_files(self, path: str) -> np.ndarray:
        """Load LOB data from a directory.

        This implementation expects files named `date.npy` where each file
        contains an array of shape (minutes, snapshots_per_minute, depth*2).
        Arrays across files are concatenated chronologically.
        """
        files = sorted(glob.glob(os.path.join(path, "*.npy")))
        arrays = []
        for f in files:
            arr = np.load(f)
            # Validate shape
            if arr.ndim != 3 or arr.shape[1] != self.config.snapshots_per_minute:
                raise ValueError(f"Invalid shape in {f}: {arr.shape}")
            arrays.append(arr)
        if not arrays:
            raise FileNotFoundError(f"No .npy files found in {path}")
        return np.concatenate(arrays, axis=0)

    def __len__(self) -> int:
        return max(self.length, 0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Get window of LOB snapshots for minutes [idx, idx+window-1]
        window = self.lob_data[idx : idx + self.window]  # shape (window, T, D)
        # Flatten snapshot dimension into (window * snapshots_per_minute, D)
        # but we keep minute grouping by stacking along first two dims
        window_tensor = torch.from_numpy(window.astype(np.float32))
        # For simplicity, return window tensor; mask is None here
        return window_tensor, None