"""OHLC loader cho dataset BTC từ Binance theo logic HMT."""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, Dict, Any
from datetime import datetime, timedelta


class BTCOhlcConfig:
    """Cấu hình cho BTC OHLC dataset."""
    
    def __init__(
        self,
        ohlc_path: str,
        window_length: int = 16,
        features: Optional[Dict[str, bool]] = None,
        train_start: str = "2022-10-01",
        train_end: str = "2022-10-02",
        val_end: str = "2022-10-02",
        test_end: str = "2022-10-02",
    ):
        self.ohlc_path = ohlc_path
        self.window_length = window_length
        self.features = features or {
            "use_rsi": True,
            "use_macd": True,
            "use_ema": True,
            "use_volume": True,
        }
        self.train_start = train_start
        self.train_end = train_end
        self.val_end = val_end
        self.test_end = test_end


class BTCOhlcDataset(Dataset):
    """Dataset cho BTC OHLC data với labels theo logic HMT."""
    
    def __init__(
        self,
        config: BTCOhlcConfig,
        split: str = "train",
        use_labels: bool = True,
    ):
        self.config = config
        self.split = split
        self.use_labels = use_labels
        
        # Load và preprocess data
        self.data, self.labels = self._load_data()
        
        # Tính toán length
        self.length = max(0, len(self.data) - self.config.window_length + 1)
    
    def _load_data(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Load và preprocess OHLC data."""
        # Load CSV
        df = pd.read_csv(self.config.ohlc_path)
        
        # Convert timestamp
        df['origin_time'] = pd.to_datetime(df['origin_time'])
        df = df.sort_values('origin_time').reset_index(drop=True)
        
        # Filter theo split
        if self.split == "train":
            mask = (df['origin_time'] >= self.config.train_start) & (df['origin_time'] < self.config.train_end)
        elif self.split == "val":
            mask = (df['origin_time'] >= self.config.train_end) & (df['origin_time'] < self.config.val_end)
        else:  # test
            mask = (df['origin_time'] >= self.config.val_end) & (df['origin_time'] < self.config.test_end)
        
        df = df[mask].reset_index(drop=True)
        
        # Chuẩn bị features
        feature_cols = ['open', 'high', 'low', 'close']
        
        if self.config.features.get("use_volume", True):
            feature_cols.append('volume')
        
        if self.config.features.get("use_ema", True):
            feature_cols.append('EMA_10')
            
        if self.config.features.get("use_rsi", True):
            feature_cols.append('RSI_10')
            
        if self.config.features.get("use_macd", True):
            feature_cols.append('MACD_1_10')
        
        # Extract features
        features = df[feature_cols].values.astype(np.float32)
        
        # Kiểm tra và xử lý dữ liệu không hợp lệ
        print(f"Feature columns: {feature_cols}")
        print(f"Features shape: {features.shape}")
        print(f"Features range before processing: [{features.min():.6f}, {features.max():.6f}]")
        print(f"Features has NaN before: {np.isnan(features).any()}")
        print(f"Features has inf before: {np.isinf(features).any()}")
        
        # Thay thế inf bằng NaN
        features = np.where(np.isinf(features), np.nan, features)
        
        # Thay thế NaN bằng giá trị trung bình của cột
        for col_idx in range(features.shape[1]):
            col_data = features[:, col_idx]
            if np.isnan(col_data).any():
                col_mean = np.nanmean(col_data)
                if np.isnan(col_mean):
                    col_mean = 0.0
                features[:, col_idx] = np.where(np.isnan(col_data), col_mean, col_data)
                print(f"  Column {col_idx} ({feature_cols[col_idx]}): replaced NaN with {col_mean:.6f}")
        
        # Normalize features sử dụng Z-score như HMT (không dùng log)
        price_cols = ['open', 'high', 'low', 'close']
        price_indices = [feature_cols.index(col) for col in price_cols if col in feature_cols]
        
        for idx in price_indices:
            if idx < len(features):
                # Z-score normalization như HMT
                col_data = features[:, idx]
                col_mean = np.mean(col_data)
                col_std = np.std(col_data)
                
                # Tránh division by zero
                if col_std < 1e-8:
                    col_std = 1e-8
                
                # Z-score normalization
                features[:, idx] = (col_data - col_mean) / col_std
                
                print(f"  Column {idx} ({feature_cols[idx]}): mean={col_mean:.6f}, std={col_std:.6f}")
        
        # Volume và technical indicators không cần normalize thêm
        # Chúng đã được tính toán từ dữ liệu gốc
        
        # Prepare labels nếu cần
        labels = None
        if self.use_labels and 'target_dir' in df.columns and 'target_ret' in df.columns:
            dir_labels = df['target_dir'].values.astype(np.int64)
            ret_labels = df['target_ret'].values.astype(np.float32)
            
            # Tạo risk labels (độ lệch chuẩn của returns)
            risk_labels = np.zeros_like(ret_labels)
            for i in range(len(ret_labels)):
                start_idx = max(0, i - 5)  # 5 phút trước
                end_idx = min(len(ret_labels), i + 6)  # 5 phút sau
                risk_labels[i] = np.std(ret_labels[start_idx:end_idx]) if end_idx > start_idx else 0.0
            
            labels = (dir_labels, ret_labels, risk_labels)
        
        # Kiểm tra cuối cùng
        print(f"Features range after processing: [{features.min():.6f}, {features.max():.6f}]")
        print(f"Features has NaN after: {np.isnan(features).any()}")
        print(f"Features has inf after: {np.isinf(features).any()}")
        
        return features, labels
    
    def __len__(self) -> int:
        return self.length
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, Optional[Tuple]]:
        """Get một window của OHLC data."""
        if idx >= self.length:
            raise IndexError(f"Index {idx} out of range {self.length}")
        
        # Extract window
        window = self.data[idx:idx + self.config.window_length]
        
        # Convert to tensor
        window_tensor = torch.from_numpy(window).float()
        
        # Get labels nếu có
        if self.labels is not None:
            dir_labels, ret_labels, risk_labels = self.labels
            # Lấy label của phút cuối cùng trong window
            label_idx = idx + self.config.window_length - 1
            if label_idx < len(dir_labels):
                labels = (
                    torch.tensor(dir_labels[label_idx], dtype=torch.long),
                    torch.tensor(ret_labels[label_idx], dtype=torch.float32),
                    torch.tensor(risk_labels[label_idx], dtype=torch.float32),
                )
            else:
                # Fallback nếu index vượt quá
                labels = (
                    torch.tensor(0, dtype=torch.long),
                    torch.tensor(0.0, dtype=torch.float32),
                    torch.tensor(0.0, dtype=torch.float32),
                )
        else:
            labels = None
        
        return window_tensor, labels
