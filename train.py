"""Train a multi‑scale OHLC↔LOB fusion model.

This script loads configuration from YAML files, constructs the dataset and
model components, runs a training loop with mixed precision, evaluates
on a validation set after each epoch, and saves the best checkpoint.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

from utils import load_config, set_seed, check_cuda, merge_dict
from dataio.ohlc_loader import OhlcDataset, OhlcConfig
from dataio.ohlc_loader_btc import BTCOhlcDataset, BTCOhlcConfig
from dataio.lob_loader_cryptolake import CryptoLakeLOBDataset, LOBConfig
from dataio.lob_loader_wselob2017 import WSELOBLOBDataset, WSELOBConfig
from dataio.lob_loader_btc import BTCLOBDataset, BTCLOBConfig
from dataio.synthetic_generator import generate_synthetic_ohlc, generate_synthetic_lob
from models.ohlc_encoder import OHLLEncoder, OHLLEncoderConfig
from models.lob_encoder import LOBEncoder, LOBEncoderConfig
from models.fusion_xattn import FusionCrossAttention
from models.heads import MultiTaskHeads
from models.losses import CombinedLoss, LossWeights
from metrics import information_coefficient


# ==================== DEBUG CONFIGURATION ====================
class DebugConfig:
    """Centralized debug configuration for training."""
    
    def __init__(self):
        # Main debug flags
        self.DEBUG_DATASET = True      # Dataset loading and sample info
        self.DEBUG_TRAINING = True     # Training loop debug info
        self.DEBUG_EVALUATION = True   # Evaluation debug info
        self.DEBUG_MODEL = True        # Model forward pass debug info
        
        # Detailed debug flags
        self.DEBUG_SHAPES = True       # Print tensor shapes
        self.DEBUG_RANGES = True       # Print value ranges
        self.DEBUG_NAN_INF = True     # Check for NaN/Inf values
        self.DEBUG_LOSS_BREAKDOWN = True  # Print loss components
        
        # Batch debug flags
        self.DEBUG_FIRST_BATCH_ONLY = True  # Only debug first batch of each epoch
        self.DEBUG_BATCH_INTERVAL = 1       # Debug every N batches (if not first batch only)
        
        # Verbose flags
        self.VERBOSE_DATASET = False   # Very detailed dataset info
        self.VERBOSE_MODEL = False     # Very detailed model info
    
    def debug_print(self, flag: str, *args, **kwargs):
        """Conditional debug printing based on flag."""
        if hasattr(self, flag) and getattr(self, flag):
            print(*args, **kwargs)
    
    def debug_dataset(self, *args, **kwargs):
        """Debug print for dataset operations."""
        self.debug_print("DEBUG_DATASET", *args, **kwargs)
    
    def debug_training(self, *args, **kwargs):
        """Debug print for training operations."""
        self.debug_print("DEBUG_TRAINING", *args, **kwargs)
    
    def debug_evaluation(self, *args, **kwargs):
        """Debug print for evaluation operations."""
        self.debug_print("DEBUG_EVALUATION", *args, **kwargs)
    
    def debug_model(self, *args, **kwargs):
        """Debug print for model operations."""
        self.debug_print("DEBUG_MODEL", *args, **kwargs)
    
    def debug_shapes(self, *args, **kwargs):
        """Debug print for tensor shapes."""
        self.debug_print("DEBUG_SHAPES", *args, **kwargs)
    
    def debug_ranges(self, *args, **kwargs):
        """Debug print for value ranges."""
        self.debug_print("DEBUG_RANGES", *args, **kwargs)
    
    def debug_nan_inf(self, *args, **kwargs):
        """Debug print for NaN/Inf checks."""
        self.debug_print("DEBUG_NAN_INF", *args, **kwargs)
    
    def debug_loss_breakdown(self, *args, **kwargs):
        """Debug print for loss breakdown."""
        self.debug_print("DEBUG_LOSS_BREAKDOWN", *args, **kwargs)


# Global debug configuration instance
DEBUG = DebugConfig()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OHLC↔LOB fusion model")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--ablation", type=str, default=None, help="Ablation key from configs/ablations.yaml")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data regardless of config paths")
    
    # Debug arguments
    parser.add_argument("--debug", action="store_true", help="Enable all debug output")
    parser.add_argument("--no-debug", action="store_true", help="Disable all debug output")
    parser.add_argument("--debug-dataset", action="store_true", help="Enable dataset debug output")
    parser.add_argument("--debug-training", action="store_true", help="Enable training debug output")
    parser.add_argument("--debug-evaluation", action="store_true", help="Enable evaluation debug output")
    parser.add_argument("--debug-model", action="store_true", help="Enable model debug output")
    parser.add_argument("--debug-shapes", action="store_true", help="Enable shape debug output")
    parser.add_argument("--debug-ranges", action="store_true", help="Enable range debug output")
    parser.add_argument("--debug-nan-inf", action="store_true", help="Enable NaN/Inf debug output")
    parser.add_argument("--debug-loss", action="store_true", help="Enable loss debug output")
    parser.add_argument("--debug-all-batches", action="store_true", help="Debug all batches instead of just first")
    parser.add_argument("--debug-batch-interval", type=int, default=1, help="Debug every N batches")
    parser.add_argument("--final-test", action="store_true", help="Run final test evaluation after training")
    
    return parser.parse_args()


class CombinedDataset(Dataset):
    """Combine OHLC and LOB datasets into a single dataset for training."""

    def __init__(
        self,
        ohlc_dataset: OhlcDataset,
        lob_dataset: Dataset,
    ) -> None:
        assert len(ohlc_dataset) == len(lob_dataset), (
            f"OHLC ({len(ohlc_dataset)}) and LOB ({len(lob_dataset)}) datasets must have equal length"
        )
        self.ohlc_dataset = ohlc_dataset
        self.lob_dataset = lob_dataset

    def __len__(self) -> int:
        return len(self.ohlc_dataset)

    def __getitem__(self, idx: int):
        ohlc_window, labels = self.ohlc_dataset[idx]
        lob_window, _ = self.lob_dataset[idx]
        return (ohlc_window, lob_window), labels


def build_datasets(cfg: Dict[str, Any], use_synthetic: bool = False) -> Tuple[Dataset, Dataset, Dataset]:
    """Create train/val/test datasets based on configuration.

    When `use_synthetic` is True, synthetic data is generated regardless
    of dataset paths. Otherwise, the function attempts to load Crypto Lake
    or WSELOB datasets and falls back to synthetic if files are missing.
    """
    dataset_cfg = cfg["dataset"]
    name = dataset_cfg.get("name", "cryptolake")
    snapshots = dataset_cfg.get("snapshots_per_minute", 60)
    depth = dataset_cfg.get("lob_depth", 20)
    window_length = dataset_cfg.get("window_length", 16)
    # Determine synthetic flag
    synthetic_flag = use_synthetic or dataset_cfg.get("synthetic", False)
    # Load OHLC data
    if not synthetic_flag:
        if name == "btc_binance" and dataset_cfg.get("ohlc_path") and os.path.exists(dataset_cfg["ohlc_path"]):
            # Load BTC OHLC data
            ohlc_cfg = BTCOhlcConfig(
                ohlc_path=dataset_cfg["ohlc_path"],
                window_length=window_length,
                features=dataset_cfg.get("features", {}),
                train_start=dataset_cfg.get("train_start", ""),
                train_end=dataset_cfg.get("train_end", ""),
                val_end=dataset_cfg.get("val_end", ""),
                test_end=dataset_cfg.get("test_end", ""),
            )
            train_ohlc = BTCOhlcDataset(ohlc_cfg, split="train", use_labels=True)
            val_ohlc = BTCOhlcDataset(ohlc_cfg, split="val", use_labels=True)
            test_ohlc = BTCOhlcDataset(ohlc_cfg, split="test", use_labels=True)
            
            # Load BTC LOB data
            lob_cfg = BTCLOBConfig(
                lob_path=dataset_cfg["lob_path"],
                snapshots_per_minute=snapshots,
                depth=depth,
                window_length=window_length,
                train_start=dataset_cfg.get("train_start", ""),
                train_end=dataset_cfg.get("train_end", ""),
                val_end=dataset_cfg.get("val_end", ""),
                test_end=dataset_cfg.get("test_end", ""),
            )
            train_lob = BTCLOBDataset(lob_cfg, split="train", use_labels=False)
            val_lob = BTCLOBDataset(lob_cfg, split="val", use_labels=False)
            test_lob = BTCLOBDataset(lob_cfg, split="test", use_labels=False)
            
            # Combine datasets
            train_ds = CombinedDataset(train_ohlc, train_lob)
            val_ds = CombinedDataset(val_ohlc, val_lob)
            test_ds = CombinedDataset(test_ohlc, test_lob)
            
            return train_ds, val_ds, test_ds
            
        elif name == "cryptolake" and dataset_cfg.get("ohlc_path") and os.path.exists(dataset_cfg["ohlc_path"]):
            # For demonstration, create random OHLC array; in practice, read CSV
            minutes = 1000
            ohlc_data = generate_synthetic_ohlc(minutes)
        elif name == "wselob2017" and dataset_cfg.get("ohlc_path") and os.path.exists(dataset_cfg["ohlc_path"]):
            minutes = 1000
            ohlc_data = generate_synthetic_ohlc(minutes)
        else:
            synthetic_flag = True
    if synthetic_flag:
        minutes = 1000
        ohlc_data = generate_synthetic_ohlc(minutes)
    # Build pandas DataFrame for OHLC
    import pandas as pd
    index = pd.date_range(start="2020-01-01", periods=ohlc_data.shape[0], freq="T")
    df_ohlc = pd.DataFrame(
        ohlc_data, index=index, columns=["open", "high", "low", "close", "volume"]
    )
    ohlc_cfg = OhlcConfig(
        ohlc_path=None,
        timezone=dataset_cfg.get("timezone", "UTC"),
        window_length=window_length,
        features=dataset_cfg.get("features", {}),
        train_start=dataset_cfg.get("train_start", ""),
        train_end=dataset_cfg.get("train_end", ""),
        val_end=dataset_cfg.get("val_end", ""),
        test_end=dataset_cfg.get("test_end", ""),
    )
    full_ohlc_dataset = OhlcDataset(df_ohlc, ohlc_cfg, use_labels=True)
    # Load LOB data
    if not synthetic_flag:
        if name == "btc_binance":
            # BTC dataset đã được xử lý ở trên
            pass
        elif name == "cryptolake":
            lob_cfg = LOBConfig(
                lob_path=dataset_cfg.get("lob_path"),
                snapshots_per_minute=snapshots,
                depth=depth,
                window_length=window_length,
                train_start=dataset_cfg.get("train_start", ""),
                train_end=dataset_cfg.get("train_end", ""),
                val_end=dataset_cfg.get("val_end", ""),
                test_end=dataset_cfg.get("test_end", ""),
            )
            lob_dataset = CryptoLakeLOBDataset(lob_cfg, synthetic=False)
        elif name == "wselob2017":
            lob_cfg = WSELOBConfig(
                lob_path=dataset_cfg.get("lob_path"),
                snapshots_per_minute=snapshots,
                depth=depth,
                window_length=window_length,
                timezone=dataset_cfg.get("timezone", "Europe/Warsaw"),
                train_start=dataset_cfg.get("train_start", ""),
                train_end=dataset_cfg.get("train_end", ""),
                val_end=dataset_cfg.get("val_end", ""),
                test_end=dataset_cfg.get("test_end", ""),
            )
            lob_dataset = WSELOBLOBDataset(lob_cfg, synthetic=False)
        else:
            synthetic_flag = True
    if synthetic_flag:
        lob_data = generate_synthetic_lob(
            minutes=ohlc_data.shape[0],
            snapshots_per_minute=snapshots,
            depth=depth,
        )
        # Create dataset from synthetic lob
        class SyntheticDataset(Dataset):
            def __init__(self, lob_array: np.ndarray, window_length: int):
                self.lob_array = lob_array
                self.window = window_length
                self.length = len(lob_array) - self.window

            def __len__(self) -> int:
                return max(self.length, 0)

            def __getitem__(self, idx: int):
                window = self.lob_array[idx : idx + self.window]
                return torch.from_numpy(window.astype(np.float32)), None
        lob_dataset = SyntheticDataset(lob_data, window_length)
    # Ensure lengths match
    min_len = min(len(full_ohlc_dataset), len(lob_dataset))
    full_ohlc_dataset.length = min_len
    lob_dataset.length = min_len
    combined = CombinedDataset(full_ohlc_dataset, lob_dataset)
    # Split sequentially: 70% train, 15% val, remainder test
    n = len(combined)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    indices = list(range(n))
    train_ds = torch.utils.data.Subset(combined, indices[:n_train])
    val_ds = torch.utils.data.Subset(combined, indices[n_train : n_train + n_val])
    test_ds = torch.utils.data.Subset(combined, indices[n_train + n_val :])
    return train_ds, val_ds, test_ds


def build_model(cfg: Dict[str, Any], feature_dim: int, snapshots: int, depth: int) -> Tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """Construct model components based on configuration."""
    model_cfg = cfg["model"]
    embed_dim = model_cfg.get("embed_dim", 64)
    num_heads = model_cfg.get("num_heads", 4)
    # OHLC encoder config
    ohlc_encoder_cfg = OHLLEncoderConfig(
        input_dim=feature_dim,
        embed_dim=embed_dim,
        num_layers=model_cfg.get("ohlc_encoder_layers", 2),
        num_heads=num_heads,
        dropout=model_cfg.get("dropout", 0.1),
        max_len=cfg["dataset"].get("window_length", 16),
    )
    ohlc_encoder = OHLLEncoder(ohlc_encoder_cfg)
    # LOB encoder
    lob_encoder_cfg = LOBEncoderConfig(
        input_dim=depth * 2,
        embed_dim=embed_dim,
        num_layers=model_cfg.get("lob_encoder_layers", 2),
        num_heads=num_heads,
        dropout=model_cfg.get("dropout", 0.1),
        max_snapshots=cfg["dataset"].get("snapshots_per_minute", 60),
    )
    lob_encoder = LOBEncoder(lob_encoder_cfg)
    # Fusion module
    fusion_disabled = model_cfg.get("fusion_disabled", False)
    fusion = FusionCrossAttention(
        embed_dim=embed_dim,
        n_heads=num_heads,
        fusion_dim=embed_dim * 2,
        fusion_disabled=fusion_disabled,
    )
    # Heads
    heads = MultiTaskHeads(fusion.output_dim, hidden_dim=embed_dim * 2)
    return ohlc_encoder, lob_encoder, fusion, heads


def evaluate_model(
    model_components: Tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate on a dataset and return (IC, loss)."""
    ohlc_encoder, lob_encoder, fusion, heads = model_components
    total_loss = 0.0
    preds = []
    targets = []
    loss_fn = CombinedLoss(LossWeights(mse=1.0, ce=1.0, risk=0.5, rank=0.1, contrastive=0.0))
    
    DEBUG.debug_evaluation(f"\n=== EVALUATION DEBUG ===")
    DEBUG.debug_evaluation(f"Dataset size: {len(loader.dataset)}")
    DEBUG.debug_evaluation(f"Batch size: {loader.batch_size}")
    DEBUG.debug_evaluation(f"Number of batches: {len(loader)}")
    
    with torch.no_grad():
        for batch_idx, ((ohlc_win, lob_win), labels) in enumerate(loader):
            dir_target, ret_target, risk_target = labels
            ohlc_win = ohlc_win.to(device)
            lob_win = lob_win.to(device)
            dir_target = dir_target.to(device)
            ret_target = ret_target.to(device)
            risk_target = risk_target.to(device)
            
            # Debug first batch
            if batch_idx == 0:
                DEBUG.debug_evaluation(f"Eval batch {batch_idx}:")
                DEBUG.debug_shapes(f"  OHLC: {ohlc_win.shape}, LOB: {lob_win.shape}")
                DEBUG.debug_shapes(f"  Labels: dir={dir_target.shape}, ret={ret_target.shape}, risk={risk_target.shape}")
                DEBUG.debug_ranges(f"  OHLC range: [{ohlc_win.min():.6f}, {ohlc_win.max():.6f}]")
                DEBUG.debug_ranges(f"  LOB range: [{ohlc_win.min():.6f}, {lob_win.max():.6f}]")
                DEBUG.debug_nan_inf(f"  OHLC has NaN: {torch.isnan(ohlc_win).any()}")
                DEBUG.debug_nan_inf(f"  LOB has NaN: {torch.isnan(lob_win).any()}")
            
            # Forward pass
            # Encode OHLC sequence (batch, window, feat)
            oh_seq = ohlc_encoder.encode_sequence(ohlc_win)
            # Encode LOB to minute embeddings (batch, window, embed)
            lob_embs = lob_encoder(lob_win)
            # Use last minute embedding as query
            lob_last = lob_embs[:, -1, :]
            # Fuse
            fused = fusion(oh_seq, lob_last)
            logits, ret_pred, risk_pred = heads(fused)
            
            # Debug first batch
            if batch_idx == 0:
                DEBUG.debug_model(f"  Encoded: OHLC={oh_seq.shape}, LOB={lob_embs.shape}")
                DEBUG.debug_model(f"  Fused: {fused.shape}, Logits: {logits.shape}")
                DEBUG.debug_model(f"  Predictions: ret={ret_pred.shape}, risk={risk_pred.shape}")
                DEBUG.debug_nan_inf(f"  Fused has NaN: {torch.isnan(fused).any()}")
                DEBUG.debug_nan_inf(f"  Logits has NaN: {torch.isnan(logits).any()}")
            
            # Loss (no contrastive)
            loss, _ = loss_fn(logits, ret_pred, risk_pred, (dir_target, ret_target, risk_target))
            
            if batch_idx == 0:
                DEBUG.debug_loss_breakdown(f"  Loss: {loss:.6f}, has NaN: {torch.isnan(loss)}")
            
            total_loss += float(loss) * len(dir_target)
            preds.append(ret_pred.detach().cpu().numpy())
            targets.append(ret_target.detach().cpu().numpy())
    
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    
    DEBUG.debug_evaluation(f"Final predictions shape: {preds.shape}")
    DEBUG.debug_evaluation(f"Final targets shape: {targets.shape}")
    DEBUG.debug_ranges(f"Predictions range: [{preds.min():.6f}, {preds.max():.6f}]")
    DEBUG.debug_ranges(f"Targets range: [{targets.min():.6f}, {targets.max():.6f}]")
    DEBUG.debug_nan_inf(f"Predictions has NaN: {np.isnan(preds).any()}")
    DEBUG.debug_nan_inf(f"Targets has NaN: {np.isnan(targets).any()}")
    
    ic = information_coefficient(preds, targets)
    avg_loss = total_loss / len(loader.dataset)
    
    DEBUG.debug_evaluation(f"Final IC: {ic:.6f}, Loss: {avg_loss:.6f}")
    DEBUG.debug_evaluation("=== END EVALUATION DEBUG ===\n")
    
    return ic, avg_loss


def main() -> None:
    args = parse_args()
    
    # Update debug configuration based on command line arguments
    if args.debug:
        DEBUG.DEBUG_DATASET = True
        DEBUG.DEBUG_TRAINING = True
        DEBUG.DEBUG_EVALUATION = True
        DEBUG.DEBUG_MODEL = True
        DEBUG.DEBUG_SHAPES = True
        DEBUG.DEBUG_RANGES = True
        DEBUG.DEBUG_NAN_INF = True
        DEBUG.DEBUG_LOSS_BREAKDOWN = True
    
    if args.no_debug:
        DEBUG.DEBUG_DATASET = False
        DEBUG.DEBUG_TRAINING = False
        DEBUG.DEBUG_EVALUATION = False
        DEBUG.DEBUG_MODEL = False
        DEBUG.DEBUG_SHAPES = False
        DEBUG.DEBUG_RANGES = False
        DEBUG.DEBUG_NAN_INF = False
        DEBUG.DEBUG_LOSS_BREAKDOWN = False
    
    # Individual debug flags
    if args.debug_dataset:
        DEBUG.DEBUG_DATASET = True
    if args.debug_training:
        DEBUG.DEBUG_TRAINING = True
    if args.debug_evaluation:
        DEBUG.DEBUG_EVALUATION = True
    if args.debug_model:
        DEBUG.DEBUG_MODEL = True
    if args.debug_shapes:
        DEBUG.DEBUG_SHAPES = True
    if args.debug_ranges:
        DEBUG.DEBUG_RANGES = True
    if args.debug_nan_inf:
        DEBUG.DEBUG_NAN_INF = True
    if args.debug_loss:
        DEBUG.DEBUG_LOSS_BREAKDOWN = True
    
    # Batch debug configuration
    if args.debug_all_batches:
        DEBUG.DEBUG_FIRST_BATCH_ONLY = False
    if args.debug_batch_interval:
        DEBUG.DEBUG_BATCH_INTERVAL = args.debug_batch_interval
    
    # Load base config
    cfg = load_config(args.config)
    # Apply ablation overrides
    if args.ablation:
        abl_cfg = load_config("configs/ablations.yaml")
        if args.ablation in abl_cfg.get("ablations", {}):
            overrides = abl_cfg["ablations"][args.ablation]
            cfg = merge_dict(cfg, overrides)
        else:
            raise ValueError(f"Ablation {args.ablation} not found")
    # Set seed and check device
    seed = cfg.get("general", {}).get("seed", 42)
    set_seed(seed)
    device_str = cfg.get("general", {}).get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    check_cuda()
    
    # Print debug configuration
    print(f"\n🔧 DEBUG CONFIGURATION:")
    print(f"  Dataset: {DEBUG.DEBUG_DATASET}")
    print(f"  Training: {DEBUG.DEBUG_TRAINING}")
    print(f"  Evaluation: {DEBUG.DEBUG_EVALUATION}")
    print(f"  Model: {DEBUG.DEBUG_MODEL}")
    print(f"  Shapes: {DEBUG.DEBUG_SHAPES}")
    print(f"  Ranges: {DEBUG.DEBUG_RANGES}")
    print(f"  NaN/Inf: {DEBUG.DEBUG_NAN_INF}")
    print(f"  Loss: {DEBUG.DEBUG_LOSS_BREAKDOWN}")
    print(f"  First batch only: {DEBUG.DEBUG_FIRST_BATCH_ONLY}")
    print(f"  Batch interval: {DEBUG.DEBUG_BATCH_INTERVAL}")
    print()
    # Build datasets
    train_ds, val_ds, test_ds = build_datasets(cfg, use_synthetic=args.synthetic)
    
    # Debug dataset info
    DEBUG.debug_dataset(f"\n=== DATASET DEBUG ===")
    DEBUG.debug_dataset(f"Train dataset size: {len(train_ds)}")
    DEBUG.debug_dataset(f"Val dataset size: {len(val_ds)}")
    DEBUG.debug_dataset(f"Test dataset size: {len(test_ds)}")
    
    # Test first sample
    if len(train_ds) > 0:
        train_sample = train_ds[0]
        DEBUG.debug_dataset(f"Train sample type: {type(train_sample)}")
        DEBUG.debug_dataset(f"Train sample length: {len(train_sample)}")
        if len(train_sample) == 2:
            (ohlc_sample, lob_sample), labels_sample = train_sample
            DEBUG.debug_shapes(f"OHLC sample shape: {ohlc_sample.shape}")
            DEBUG.debug_shapes(f"LOB sample shape: {lob_sample.shape}")
            DEBUG.debug_dataset(f"Labels: {labels_sample}")
            DEBUG.debug_ranges(f"OHLC range: [{ohlc_sample.min():.6f}, {ohlc_sample.max():.6f}]")
            DEBUG.debug_ranges(f"LOB range: [{lob_sample.min():.6f}, {lob_sample.max():.6f}]")
            DEBUG.debug_nan_inf(f"OHLC has NaN: {torch.isnan(ohlc_sample).any()}")
            DEBUG.debug_nan_inf(f"LOB has NaN: {torch.isnan(lob_sample).any()}")
    
    batch_size = cfg.get("general", {}).get("batch_size", 32)
    num_workers = cfg.get("general", {}).get("num_workers", 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    DEBUG.debug_dataset(f"Batch size: {batch_size}, Num workers: {num_workers}")
    DEBUG.debug_dataset(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    DEBUG.debug_dataset("=== END DATASET DEBUG ===\n")
    # Determine feature dimension from first sample
    sample = train_ds[0]
    ohlc_win, lob_win = sample[0]
    feature_dim = ohlc_win.shape[-1]
    snapshots = lob_win.shape[-2]
    depth = lob_win.shape[-1] // 2
    # Build model components
    ohlc_encoder, lob_encoder, fusion, heads = build_model(cfg, feature_dim, snapshots, depth)
    ohlc_encoder.to(device)
    lob_encoder.to(device)
    fusion.to(device)
    heads.to(device)
    # Loss and optimizer
    weights_cfg = cfg.get("model", {})
    loss_weights = LossWeights(
        mse=weights_cfg.get("mse_loss_weight", 1.0),
        ce=weights_cfg.get("ce_loss_weight", 1.0),
        risk=weights_cfg.get("risk_loss_weight", 0.5),
        rank=weights_cfg.get("rank_loss_weight", 0.1),
        contrastive=weights_cfg.get("contrastive_loss_weight", 0.1),
    )
    loss_fn = CombinedLoss(loss_weights)
    params = list(ohlc_encoder.parameters()) + list(lob_encoder.parameters()) + list(fusion.parameters()) + list(heads.parameters())
    optimizer = Adam(params, lr=cfg.get("optim", {}).get("lr", 0.001), weight_decay=cfg.get("optim", {}).get("weight_decay", 1e-4))
    total_steps = len(train_loader) * cfg.get("general", {}).get("num_epochs", 10)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = GradScaler() if cfg.get("general", {}).get("amp", True) else None
    # Training loop with early stopping
    best_ic = -float("inf")
    patience = cfg.get("general", {}).get("patience", 3)
    no_improve = 0
    num_epochs = cfg.get("general", {}).get("num_epochs", 10)
    checkpoint_dir = cfg.get("general", {}).get("save_dir", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    for epoch in range(1, num_epochs + 1):
        ohlc_encoder.train()
        lob_encoder.train()
        fusion.train()
        heads.train()
        epoch_loss = 0.0
        for batch_idx, ((ohlc_win, lob_win), labels) in enumerate(train_loader):
            dir_target, ret_target, risk_target = labels
            ohlc_win = ohlc_win.to(device)
            lob_win = lob_win.to(device)
            dir_target = dir_target.to(device)
            ret_target = ret_target.to(device)
            risk_target = risk_target.to(device)
            
            # Debug: In ra shape và giá trị
            should_debug = (batch_idx == 0 and DEBUG.DEBUG_FIRST_BATCH_ONLY) or (batch_idx % DEBUG.DEBUG_BATCH_INTERVAL == 0 and not DEBUG.DEBUG_FIRST_BATCH_ONLY)
            
            if should_debug:
                DEBUG.debug_training(f"\n=== DEBUG BATCH {batch_idx} ===")
                DEBUG.debug_shapes(f"OHLC shape: {ohlc_win.shape}, dtype: {ohlc_win.dtype}")
                DEBUG.debug_shapes(f"LOB shape: {lob_win.shape}, dtype: {lob_win.dtype}")
                DEBUG.debug_ranges(f"OHLC range: [{ohlc_win.min():.6f}, {ohlc_win.max():.6f}]")
                DEBUG.debug_ranges(f"LOB range: [{lob_win.min():.6f}, {lob_win.max():.6f}]")
                DEBUG.debug_nan_inf(f"OHLC has NaN: {torch.isnan(ohlc_win).any()}")
                DEBUG.debug_nan_inf(f"LOB has NaN: {torch.isnan(lob_win).any()}")
                DEBUG.debug_shapes(f"Labels - dir: {dir_target.shape}, ret: {ret_target.shape}, risk: {risk_target.shape}")
                DEBUG.debug_ranges(f"Labels range - ret: [{ret_target.min():.6f}, {ret_target.max():.6f}]")
                DEBUG.debug_ranges(f"Labels range - risk: [{risk_target.min():.6f}, {risk_target.max():.6f}]")
            
            optimizer.zero_grad()
            with autocast(enabled=scaler is not None):
                # Encode
                oh_seq = ohlc_encoder.encode_sequence(ohlc_win)
                if should_debug:
                    DEBUG.debug_model(f"OHLC encoded shape: {oh_seq.shape}")
                    DEBUG.debug_ranges(f"OHLC encoded range: [{oh_seq.min():.6f}, {oh_seq.max():.6f}]")
                    DEBUG.debug_nan_inf(f"OHLC encoded has NaN: {torch.isnan(oh_seq).any()}")
                
                lob_embs = lob_encoder(lob_win)
                if should_debug:
                    DEBUG.debug_model(f"LOB encoded shape: {lob_embs.shape}")
                    DEBUG.debug_ranges(f"LOB encoded range: [{lob_embs.min():.6f}, {lob_embs.max():.6f}]")
                    DEBUG.debug_nan_inf(f"LOB encoded has NaN: {torch.isnan(lob_embs).any()}")
                
                lob_last = lob_embs[:, -1, :]
                if should_debug:
                    DEBUG.debug_model(f"LOB last shape: {lob_last.shape}")
                    DEBUG.debug_ranges(f"LOB last range: [{lob_last.min():.6f}, {lob_last.max():.6f}]")
                
                fused = fusion(oh_seq, lob_last)
                if should_debug:
                    DEBUG.debug_model(f"Fused shape: {fused.shape}")
                    DEBUG.debug_ranges(f"Fused range: [{fused.min():.6f}, {fused.max():.6f}]")
                    DEBUG.debug_nan_inf(f"Fused has NaN: {torch.isnan(fused).any()}")
                
                logits, ret_pred, risk_pred = heads(fused)
                if should_debug:
                    DEBUG.debug_model(f"Logits shape: {logits.shape}, range: [{logits.min():.6f}, {logits.max():.6f}]")
                    DEBUG.debug_model(f"Ret pred shape: {ret_pred.shape}, range: [{ret_pred.min():.6f}, {ret_pred.max():.6f}]")
                    DEBUG.debug_model(f"Risk pred shape: {risk_pred.shape}, range: [{risk_pred.min():.6f}, {risk_pred.max():.6f}]")
                
                # For contrastive, we use mean of oh_seq as OH embedding
                oh_emb_avg = oh_seq.mean(dim=1)
                loss, loss_dict = loss_fn(
                    logits,
                    ret_pred,
                    risk_pred,
                    (dir_target, ret_target, risk_target),
                    oh_emb=oh_emb_avg,
                    lob_emb=lob_last,
                    temperature=cfg["model"].get("temperature", 0.07),
                )
                
                if should_debug:
                    DEBUG.debug_loss_breakdown(f"Loss: {loss:.6f}")
                    DEBUG.debug_loss_breakdown(f"Loss dict: {loss_dict}")
                    DEBUG.debug_nan_inf(f"Loss has NaN: {torch.isnan(loss)}")
                    DEBUG.debug_training("=== END DEBUG ===\n")
            if scaler is not None:
                scaler.scale(loss).backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(params, cfg.get("optim", {}).get("clip_norm", 1.0))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.get("optim", {}).get("clip_norm", 1.0))
                optimizer.step()
            scheduler.step()
            epoch_loss += float(loss) * len(dir_target)
        avg_train_loss = epoch_loss / len(train_loader.dataset)
        # Evaluate on validation set
        ohlc_encoder.eval()
        lob_encoder.eval()
        fusion.eval()
        heads.eval()
        val_ic, val_loss = evaluate_model((ohlc_encoder, lob_encoder, fusion, heads), val_loader, device)
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}, val_IC={val_ic:.4f}")
        
        # Debug validation loss
        if torch.isnan(torch.tensor(val_loss)) or torch.isnan(torch.tensor(val_ic)):
            print(f"⚠️ WARNING: Epoch {epoch} has NaN values!")
            print(f"   val_loss: {val_loss}")
            print(f"   val_IC: {val_ic}")
        # Early stopping on IC
        if val_ic > best_ic:
            best_ic = val_ic
            no_improve = 0
            # Save checkpoint
            ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save(
                {
                    "ohlc_encoder": ohlc_encoder.state_dict(),
                    "lob_encoder": lob_encoder.state_dict(),
                    "fusion": fusion.state_dict(),
                    "heads": heads.state_dict(),
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered.")
                break

    print(f"Training complete. Best validation IC: {best_ic:.4f}")
    
    # Final evaluation on test set (optional)
    if args.final_test:
        print(f"\n🔍 FINAL TEST EVALUATION")
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_ic, test_loss = evaluate_model((ohlc_encoder, lob_encoder, fusion, heads), test_loader, device)
        print(f"Final Test Results:")
        print(f"  Test Loss: {test_loss:.6f}")
        print(f"  Test IC: {test_ic:.6f}")
        print(f"  Best Val IC: {best_ic:.6f}")
        print(f"  IC Difference (Test - Val): {test_ic - best_ic:.6f}")
        
        # Save final test results
        results = {
            "best_val_ic": best_ic,
            "final_test_ic": test_ic,
            "final_test_loss": test_loss,
            "ic_difference": test_ic - best_ic,
            "epochs_trained": epoch,
            "early_stopping": no_improve >= patience
        }
        
        results_path = os.path.join(checkpoint_dir, "training_results.json")
        import json
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {results_path}")
    else:
        print(f"\n💡 Tip: Use --final-test to run test evaluation after training")
        print(f"   Example: python train.py --config configs/dataset_btc.yaml --final-test")


if __name__ == "__main__":
    main()