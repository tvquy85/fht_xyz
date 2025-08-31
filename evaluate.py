"""Evaluate a trained multi‑scale OHLC↔LOB fusion model.

This script loads a checkpoint trained with ``train.py`` and evaluates the
model on a chosen dataset split. It computes a variety of predictive metrics
such as Spearman rank correlation (IC and RIC), precision@k, average
precision@k and classification accuracy. The evaluation is fully reproducible
via configuration files and deterministic seeds.

Example usage::

    python evaluate.py --config configs/default.yaml --checkpoint checkpoints/best_model.pt --dataset test

The script supports evaluating synthetic fallback data when proprietary
datasets are unavailable by passing ``--synthetic``. To run ablation
configurations defined in ``configs/ablations.yaml``, supply
``--ablation <key>``.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import load_config, set_seed, merge_dict, check_cuda
from train import build_datasets, build_model
from models.losses import CombinedLoss, LossWeights
from metrics import (
    information_coefficient,
    rank_ic,
    precision_at_k,
    average_precision_at_k,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the OHLC↔LOB fusion model")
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
        help="Which split to evaluate on",
    )
    parser.add_argument(
        "--ablation", type=str, default=None, help="Optional ablation key overriding config values"
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="Force use of synthetic data regardless of dataset paths"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--k", type=int, default=10, help="Rank cutoff for precision@k and average precision@k"
    )
    return parser.parse_args()


@torch.no_grad()
def run_evaluation(
    model_components: Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module, torch.nn.Module],
    loader: DataLoader,
    device: torch.device,
    k: int = 10,
) -> Dict[str, float]:
    """Run model on a dataset and compute evaluation metrics.

    Parameters
    ----------
    model_components : tuple
        Tuple containing (ohlc_encoder, lob_encoder, fusion_module, heads).
    loader : DataLoader
        Loader yielding batches of ((ohlc_window, lob_window), labels).
    device : torch.device
        Device on which to perform computation.
    k : int
        Cutoff for precision@k and average precision@k metrics.

    Returns
    -------
    dict
        Dictionary of computed metrics.
    """
    ohlc_encoder, lob_encoder, fusion, heads = model_components
    all_dir_targets: list[int] = []
    all_dir_preds: list[int] = []
    all_ret_targets: list[float] = []
    all_ret_preds: list[float] = []
    all_risk_targets: list[float] = []
    all_risk_preds: list[float] = []
    loss_fn = CombinedLoss(LossWeights(mse=1.0, ce=1.0, risk=0.5, rank=0.0, contrastive=0.0))
    total_loss = 0.0
    total_samples = 0
    for (ohlc_win, lob_win), labels in loader:
        dir_target, ret_target, risk_target = labels
        ohlc_win = ohlc_win.to(device)
        lob_win = lob_win.to(device)
        dir_target = dir_target.to(device)
        ret_target = ret_target.to(device)
        risk_target = risk_target.to(device)
        # Forward pass
        oh_seq = ohlc_encoder.encode_sequence(ohlc_win)
        lob_embs = lob_encoder(lob_win)
        lob_last = lob_embs[:, -1, :]
        fused = fusion(oh_seq, lob_last)
        logits, ret_pred, risk_pred = heads(fused)
        # Compute loss for reference
        loss, _ = loss_fn(logits, ret_pred, risk_pred, (dir_target, ret_target, risk_target))
        total_loss += float(loss) * len(dir_target)
        total_samples += len(dir_target)
        # Detach and accumulate targets and predictions
        all_dir_targets.append(dir_target.cpu().numpy())
        all_dir_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
        all_ret_targets.append(ret_target.cpu().numpy())
        all_ret_preds.append(ret_pred.cpu().numpy())
        all_risk_targets.append(risk_target.cpu().numpy())
        all_risk_preds.append(risk_pred.cpu().numpy())
    # Concatenate results
    dir_targets = np.concatenate(all_dir_targets)
    dir_preds = np.concatenate(all_dir_preds)
    ret_targets = np.concatenate(all_ret_targets)
    ret_preds = np.concatenate(all_ret_preds)
    risk_targets = np.concatenate(all_risk_targets)
    risk_preds = np.concatenate(all_risk_preds)
    # Compute metrics
    results: Dict[str, float] = {}
    # Classification accuracy
    acc = float((dir_targets == dir_preds).mean()) if len(dir_targets) > 0 else 0.0
    results["accuracy"] = acc
    # Spearman rank correlation (IC) on returns
    ic = information_coefficient(ret_preds, ret_targets)
    results["ic"] = ic
    # Rank IC is alias for IC
    ric = rank_ic(ret_preds, ret_targets)
    results["ric"] = ric
    # Precision@k and Average Precision@k based on return predictions
    results["precision@k"] = precision_at_k(ret_preds, ret_targets, k)
    results["ap@k"] = average_precision_at_k(ret_preds, ret_targets, k)
    # Regression losses (MSE) for return and risk
    return_mse = float(np.mean((ret_preds - ret_targets) ** 2)) if len(ret_targets) > 0 else 0.0
    risk_mse = float(np.mean((risk_preds - risk_targets) ** 2)) if len(risk_targets) > 0 else 0.0
    results["return_mse"] = return_mse
    results["risk_mse"] = risk_mse
    # Average loss
    results["loss"] = total_loss / max(total_samples, 1)
    return results


def main() -> None:
    args = parse_args()
    # Load configuration
    cfg = load_config(args.config)
    # Apply ablation overrides
    if args.ablation:
        abl_cfg = load_config("configs/ablations.yaml")
        if args.ablation in abl_cfg.get("ablations", {}):
            overrides = abl_cfg["ablations"][args.ablation]
            cfg = merge_dict(cfg, overrides)
        else:
            raise ValueError(f"Ablation {args.ablation} not found in ablations.yaml")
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
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=cfg.get("general", {}).get("num_workers", 0),
    )
    # Inspect a sample to determine feature dimensions
    sample = eval_ds[0]
    ohlc_win, lob_win = sample[0]
    feature_dim = ohlc_win.shape[-1]
    snapshots = lob_win.shape[-2]
    depth = lob_win.shape[-1] // 2
    # Build model components
    ohlc_encoder, lob_encoder, fusion, heads = build_model(cfg, feature_dim, snapshots, depth)
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    ohlc_encoder.load_state_dict(ckpt["ohlc_encoder"])
    lob_encoder.load_state_dict(ckpt["lob_encoder"])
    fusion.load_state_dict(ckpt["fusion"])
    heads.load_state_dict(ckpt["heads"])
    # Send to device
    ohlc_encoder.to(device)
    lob_encoder.to(device)
    fusion.to(device)
    heads.to(device)
    # Set to eval mode
    ohlc_encoder.eval()
    lob_encoder.eval()
    fusion.eval()
    heads.eval()
    # Run evaluation
    metrics = run_evaluation((ohlc_encoder, lob_encoder, fusion, heads), eval_loader, device, k=args.k)
    # Print results
    print(f"Evaluation results on {args.dataset} set:")
    for k_, v_ in metrics.items():
        print(f"  {k_}: {v_:.6f}")


if __name__ == "__main__":
    main()