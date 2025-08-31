"""Tests for metric functions.

These tests cover the behaviour of evaluation metrics used in the project.
They ensure that rank correlations, precision calculations, trading metrics
and statistical tests behave as expected on small synthetic examples.
"""

import os
import sys
import numpy as np

# Ensure project root is on sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from metrics import (
    information_coefficient,
    precision_at_k,
    average_precision_at_k,
    compute_trading_metrics,
    diebold_mariano,
    bootstrap_ci,
)


def test_information_coefficient() -> None:
    # Perfect positive correlation
    pred = np.array([1.0, 2.0, 3.0])
    target = np.array([0.1, 0.2, 0.3])
    rho = information_coefficient(pred, target)
    assert abs(rho - 1.0) < 1e-6
    # Perfect negative correlation
    pred2 = np.array([3.0, 2.0, 1.0])
    rho2 = information_coefficient(pred2, target)
    assert rho2 < -0.9


def test_precision_metrics() -> None:
    pred = np.array([0.9, 0.2, -0.1, 0.5])
    target = np.array([1.0, -1.0, 0.5, -0.2])
    # Top 2 predictions: indices [0,3], true returns [1.0, -0.2] -> 50% positive
    p_at_2 = precision_at_k(pred, target, k=2)
    assert abs(p_at_2 - 0.5) < 1e-6
    ap_at_2 = average_precision_at_k(pred, target, k=2)
    # precision@1 = 1.0, precision@2 = 0.5 -> average = 0.75
    assert abs(ap_at_2 - 0.75) < 1e-6


def test_trading_metrics() -> None:
    # Simple returns: positive then negative
    returns = np.array([0.1, -0.05, 0.02, -0.03])
    metrics = compute_trading_metrics(returns)
    # Sharpe should be finite and not NaN
    assert "sharpe" in metrics and isinstance(metrics["sharpe"], float)
    # Max drawdown should be non-negative
    assert metrics["mdd"] >= 0.0


def test_diebold_mariano() -> None:
    # Two identical loss series -> no difference
    loss1 = np.array([0.1, 0.2, 0.15])
    loss2 = np.array([0.1, 0.2, 0.15])
    stat, pval = diebold_mariano(loss1, loss2)
    assert abs(stat) < 1e-6
    assert pval > 0.9


def test_bootstrap_ci() -> None:
    data = np.arange(10)
    mean_fn = np.mean
    lower, upper = bootstrap_ci(data, mean_fn, num_bootstrap=100, alpha=0.1)
    # Mean of 0..9 is 4.5; CI should include this value
    assert lower <= 4.5 <= upper