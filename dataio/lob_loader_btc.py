"""LOB loader cho dataset BTC từ Binance theo logic HMT."""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, Dict, Any
from datetime import datetime, timedelta


class BTCLOBConfig:
    """Cấu hình cho BTC LOB dataset."""
    
    def __init__(
        self,
        lob_path: str,
        snapshots_per_minute: int = 60,
        depth: int = 20,
        window_length: int = 16,
        train_start: str = "2022-10-01",
        train_end: str = "2022-10-02",
        val_end: str = "2022-10-02",
        test_end: str = "2022-10-02",
    ):
        self.lob_path = lob_path
        self.snapshots_per_minute = snapshots_per_minute
        self.depth = depth
        self.window_length = window_length
        self.train_start = train_start
        self.train_end = train_end
        self.val_end = val_end
        self.test_end = test_end


class BTCLOBDataset(Dataset):
    """Dataset cho BTC LOB data theo logic HMT."""
    
    def __init__(
        self,
        config: BTCLOBConfig,
        split: str = "train",
        use_labels: bool = False,
    ):
        self.config = config
        self.split = split
        self.use_labels = use_labels
        
        # Load LOB data
        self.lob_df = self._load_lob_data()
        
        # Load OHLC data để align
        self.ohlc_df = self._load_ohlc_data()
        
        # Tính toán length dựa trên OHLC data
        self.length = max(0, len(self.ohlc_df) - self.config.window_length + 1)
    
    def _load_lob_data(self) -> pd.DataFrame:
        """Load LOB data."""
        df = pd.read_csv(self.config.lob_path)
        # Cột đầu tiên là timestamp
        df['lob_time'] = pd.to_datetime(df.iloc[:, 0])
        df = df.sort_values('lob_time').reset_index(drop=True)
        return df
    
    def _load_ohlc_data(self) -> pd.DataFrame:
        """Load OHLC data để align."""
        ohlc_path = "data/BTC/preprocessed/CANDLES_BINANCE_BTC-USDT_2022-10-01_OHLC.csv"
        df = pd.read_csv(ohlc_path)
        df['origin_time'] = pd.to_datetime(df['origin_time'])
        df = df.sort_values('origin_time').reset_index(drop=True)
        
        # Filter theo split
        if self.split == "train":
            mask = (df['origin_time'] >= self.config.train_start) & (df['origin_time'] < self.config.train_end)
        elif self.split == "val":
            mask = (df['origin_time'] >= self.config.train_end) & (df['origin_time'] < self.config.val_end)
        else:  # test
            mask = (df['origin_time'] >= self.config.val_end) & (df['origin_time'] < self.config.test_end)
        
        return df[mask].reset_index(drop=True)
    
    def __len__(self) -> int:
        return self.length
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get một window của LOB data theo logic HMT."""
        if idx >= self.length:
            raise IndexError(f"Index {idx} out of range {self.length}")
        
        # Tạo window với window_length phút
        window_data = []
        
        for i in range(self.config.window_length):
            # Lấy OHLC time cho phút này
            ohlc_idx = idx + i
            if ohlc_idx >= len(self.ohlc_df):
                ohlc_idx = len(self.ohlc_df) - 1
            
            ohlc_time = self.ohlc_df.iloc[ohlc_idx]['origin_time']
            
            # Lấy 60 LOB snapshot cho phút này
            start_time = ohlc_time
            end_time = ohlc_time + pd.Timedelta(seconds=59)
            
            lob_rows = self.lob_df[
                (self.lob_df['lob_time'] >= start_time) & 
                (self.lob_df['lob_time'] <= end_time)
            ]
            
            # Extract features (bỏ cột timestamp)
            if len(lob_rows) > 0:
                obs = lob_rows.iloc[:, 1:-1].values.astype(np.float32)  # Bỏ cột đầu (timestamp) và cuối (lob_time)
            else:
                # Nếu không có LOB data, tạo zeros
                obs = np.zeros((1, 40), dtype=np.float32)
            
            # Pad hoặc truncate để có đúng 60 snapshot
            if obs.shape[0] < self.config.snapshots_per_minute:
                # Pad với snapshot cuối cùng
                if obs.shape[0] > 0:
                    last_snapshot = obs[-1:]
                    padding = np.repeat(last_snapshot, self.config.snapshots_per_minute - obs.shape[0], axis=0)
                    obs = np.vstack([obs, padding])
                else:
                    obs = np.zeros((self.config.snapshots_per_minute, 40), dtype=np.float32)
            elif obs.shape[0] > self.config.snapshots_per_minute:
                # Truncate
                obs = obs[:self.config.snapshots_per_minute]
            
            window_data.append(obs)
        
        # Stack thành window: (window_length, snapshots_per_minute, features)
        window_tensor = torch.from_numpy(np.stack(window_data)).float()
        
        return window_tensor, None  # LOB không có labels riêng

