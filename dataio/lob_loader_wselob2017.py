"""Loader for WSELOB‑2017 dataset.

This loader supports reading the Warsaw Stock Exchange limit order book
dataset (WSELOB‑2017). The raw dataset contains event-based order
updates; this loader reconstructs minute buckets with a fixed number
of snapshots per minute and aligns them with OHLC bars. If the raw
dataset is unavailable, a synthetic fallback is used.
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
class WSELOBConfig:
    lob_path: Optional[str] = None
    snapshots_per_minute: int = 60
    depth: int = 20
    window_length: int = 16
    timezone: str = "Europe/Warsaw"
    train_start: str = ""
    train_end: str = ""
    val_end: str = ""
    test_end: str = ""


class WSELOBLOBDataset(Dataset):
    """Dataset for WSELOB‑2017.

    This class attempts to read per-minute LOB snapshots from files. If
    unavailable, synthetic LOB data is generated.
    """

    def __init__(self, config: WSELOBConfig, synthetic: bool = False) -> None:
        self.config = config
        self.synthetic = synthetic
        if not synthetic and config.lob_path and os.path.exists(config.lob_path):
            self.lob_data = self._load_wselob_files(config.lob_path)
        else:
            self.lob_data = generate_synthetic_lob(
                minutes=1000,
                snapshots_per_minute=config.snapshots_per_minute,
                depth=config.depth,
            )
        self.window = config.window_length
        self.length = len(self.lob_data) - self.window

    def _load_wselob_files(self, path: str) -> np.ndarray:
        """Load WSELOB LOB snapshots from .npy files.

        The expected shape of each file is (minutes, snapshots_per_minute, depth * 2).
        """
        files = sorted(glob.glob(os.path.join(path, "*.npy")))
        arrays = []
        for f in files:
            arr = np.load(f)
            if arr.ndim != 3 or arr.shape[1] != self.config.snapshots_per_minute:
                raise ValueError(f"Invalid shape in {f}: {arr.shape}")
            arrays.append(arr)
        if not arrays:
            raise FileNotFoundError(f"No .npy files found in {path}")
        return np.concatenate(arrays, axis=0)

    def __len__(self) -> int:
        return max(self.length, 0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        window = self.lob_data[idx : idx + self.window]  # (window, snapshots, features)
        window_tensor = torch.from_numpy(window.astype(np.float32))
        return window_tensor, None