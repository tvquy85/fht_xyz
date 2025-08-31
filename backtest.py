"""Backtesting simulator for the OHLC↔LOB fusion model.

This script loads a trained model and executes a simple trading
strategy based on the model's predictions. It uses the specified
dataset split to simulate sequential trading with transaction costs,
slippage and position constraints. The resulting returns are summarised
with financial performance metrics.

The trading strategy implemented here is intentionally simple: at each
time step, the model predicts the future return and chooses a long
position if the prediction is positive, a short position if negative,
and no position if the prediction is approximately zero. Transaction
costs are applied whenever the position changes. Users can adjust the
transaction cost rate and other parameters via command line arguments.

Example::

    python backtest.py --config configs/default.yaml \
      --checkpoint checkpoints/best_model.pt --dataset test \
      --cost 0.0005

"""

from __future__ import annotations

import argparse
import os
from typing import Tuple, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import load_config, set_seed, merge_dict, check_cuda
from train import build_datasets, build_model
from metrics import compute_trading_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest the OHLC↔LOB fusion model")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to configuration YAML"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best_model.pt", help="Path to model checkpoint"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["train", "val", "test"],
        default="test",
        help="Which split to run the backtest on",
    )
    parser.add_argument(
        "--ablation", type=str, default=None, help="Optional ablation key overriding config values"
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="Force use of synthetic data regardless of dataset paths"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for inference during backtest"
    )
    parser.add_argument(
        "--cost", type=float, default=0.0005, help="Transaction cost rate per unit position change (e.g. 5 bps)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.0, help="Threshold for deciding long/short/flat positions"
    )
    return parser.parse_args()


@torch.no_grad()
def generate_predictions(
    model_components: Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module, torch.nn.Module],
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return arrays of predicted returns and true returns for backtesting.

    Parameters
    ----------
    model_components : tuple
        Tuple of model parts (ohlc_encoder, lob_encoder, fusion, heads).
    loader : DataLoader
        Loader over a dataset split yielding ((ohlc_window, lob_window), labels).
    device : torch.device
        Device on which to perform inference.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Arrays of predicted returns and true returns.
    """
    ohlc_encoder, lob_encoder, fusion, heads = model_components
    pred_returns: list[np.ndarray] = []
    true_returns: list[np.ndarray] = []
    for (ohlc_win, lob_win), labels in loader:
        _, ret_target, _ = labels
        ohlc_win = ohlc_win.to(device)
        lob_win = lob_win.to(device)
        # Forward
        oh_seq = ohlc_encoder.encode_sequence(ohlc_win)
        lob_embs = lob_encoder(lob_win)
        lob_last = lob_embs[:, -1, :]
        fused = fusion(oh_seq, lob_last)
        _, ret_pred, _ = heads(fused)
        pred_returns.append(ret_pred.cpu().numpy())
        true_returns.append(ret_target.cpu().numpy())
    return np.concatenate(pred_returns), np.concatenate(true_returns)


def simple_backtest(
    pred_returns: np.ndarray,
    true_returns: np.ndarray,
    cost: float = 0.0005,
    threshold: float = 0.0,
) -> Dict[str, float]:
    """Simulate a simple long/short/flat trading strategy and compute metrics.

    The strategy goes long one unit when the predicted return exceeds the
    threshold, short one unit when the predicted return is below the negative
    threshold, and holds no position otherwise. Positions are updated at each
    time step. Transaction costs are incurred whenever the position changes and
    are proportional to the absolute change in position.

    Parameters
    ----------
    pred_returns : np.ndarray
        Predicted returns per period.
    true_returns : np.ndarray
        Actual returns per period.
    cost : float
        Transaction cost rate (e.g. 0.0005 for 5 bps).
    threshold : float
        Threshold around zero to decide positions; values within
        [−threshold, +threshold] result in a flat position.

    Returns
    -------
    dict
        Dictionary of trading performance metrics (sharpe, sortino, calmar, mdd).
    """
    n = len(pred_returns)
    if n == 0:
        return {"sharpe": 0.0, "sortino": 0.0, "calmar": 0.0, "mdd": 0.0, "mean_return": 0.0, "std_return": 0.0, "total_return": 0.0}
    position = 0  # current position: -1, 0, or +1
    pnl_list = []
    for t in range(n):
        pred = pred_returns[t]
        # Determine desired position based on threshold
        if pred > threshold:
            desired = 1
        elif pred < -threshold:
            desired = -1
        else:
            desired = 0
        # Transaction cost for changing position
        trade_size = desired - position
        cost_paid = cost * abs(trade_size)
        # Profit/loss from holding the previous position
        pnl = position * true_returns[t] - cost_paid
        pnl_list.append(pnl)
        position = desired
    pnl_arr = np.array(pnl_list, dtype=float)
    metrics = compute_trading_metrics(pnl_arr)
    metrics["mean_return"] = float(np.mean(pnl_arr))
    metrics["std_return"] = float(np.std(pnl_arr))
    metrics["total_return"] = float(np.sum(pnl_arr))
    return metrics


def main() -> None:
    args = parse_args()
    # Load configuration
    cfg = load_config(args.config)
    # Apply ablation
    if args.ablation:
        abl_cfg = load_config("configs/ablations.yaml")
        if args.ablation in abl_cfg.get("ablations", {}):
            cfg = merge_dict(cfg, abl_cfg["ablations"][args.ablation])
        else:
            raise ValueError(f"Ablation {args.ablation} not found")
    # Seed and device
    seed = cfg.get("general", {}).get("seed", 42)
    set_seed(seed)
    device_str = cfg.get("general", {}).get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    check_cuda()
    # Build datasets
    train_ds, val_ds, test_ds = build_datasets(cfg, use_synthetic=args.synthetic)
    if args.dataset == "train":
        eval_ds = train_ds
    elif args.dataset == "val":
        eval_ds = val_ds
    else:
        eval_ds = test_ds
    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=cfg.get("general", {}).get("num_workers", 0),
    )
    # Determine shapes from a sample
    sample = eval_ds[0]
    ohlc_win, lob_win = sample[0]
    feat_dim = ohlc_win.shape[-1]
    snapshots = lob_win.shape[-2]
    depth = lob_win.shape[-1] // 2
    # Build model
    ohlc_encoder, lob_encoder, fusion, heads = build_model(cfg, feat_dim, snapshots, depth)
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    ohlc_encoder.load_state_dict(ckpt["ohlc_encoder"])
    lob_encoder.load_state_dict(ckpt["lob_encoder"])
    fusion.load_state_dict(ckpt["fusion"])
    heads.load_state_dict(ckpt["heads"])
    # Move model to device and set eval mode
    ohlc_encoder.to(device).eval()
    lob_encoder.to(device).eval()
    fusion.to(device).eval()
    heads.to(device).eval()
    # Generate predictions and true returns
    pred_returns, true_returns = generate_predictions((ohlc_encoder, lob_encoder, fusion, heads), loader, device)
    # Run backtest
    metrics = simple_backtest(pred_returns, true_returns, cost=args.cost, threshold=args.threshold)
    # Print results
    print(f"Backtest results on {args.dataset} set (cost={args.cost}, threshold={args.threshold}):")
    for k_, v_ in metrics.items():
        print(f"  {k_}: {v_:.6f}")


if __name__ == "__main__":
    main()