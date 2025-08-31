"""Utility functions for setting seeds, loading configurations and checking GPU."""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np
import torch
import yaml


def check_cuda() -> None:
    """Print information about the available CUDA device."""
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        print(
            f"Using CUDA device {device}: {props.name}, capability {props.major}.{props.minor}, memory {props.total_memory/1e9:.1f} GB"
        )
        torch.backends.cudnn.benchmark = True
    else:
        print("CUDA not available; using CPU.")


def set_seed(seed: int) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_dict(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries, with values from b overriding a."""
    result = dict(a)
    for k, v in b.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = merge_dict(result[k], v)
        else:
            result[k] = v
    return result


def load_config(default_path: str, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load a configuration file and merge with overrides.

    Parameters
    ----------
    default_path: str
        Path to the YAML file containing default configuration.
    overrides: dict
        Optional dictionary of overrides.

    Returns
    -------
    dict
        Merged configuration dictionary.
    """
    cfg = load_yaml(default_path)
    if overrides:
        cfg = merge_dict(cfg, overrides)
    return cfg