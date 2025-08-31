"""Utility functions to compute various evaluation metrics for prediction and trading."""

from __future__ import annotations

from typing import Tuple, Callable, List, Dict

import numpy as np
import scipy.stats as stats


def information_coefficient(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Spearman rank correlation between predictions and target.

    Parameters
    ----------
    pred: np.ndarray
        Predicted scores (shape N).
    target: np.ndarray
        True returns (shape N).

    Returns
    -------
    float
        Spearman correlation coefficient.
    """
    if len(pred) < 2:
        return 0.0
    rho, _ = stats.spearmanr(pred, target)
    return float(rho if not np.isnan(rho) else 0.0)


def rank_ic(pred: np.ndarray, target: np.ndarray) -> float:
    """Alias for information_coefficient (rank IC)."""
    return information_coefficient(pred, target)


def precision_at_k(pred: np.ndarray, target: np.ndarray, k: int) -> float:
    """Compute precision@k for directional predictions.

    Select the top `k` predictions and compute the proportion of positive
    true returns (> 0) among them.
    """
    if k <= 0:
        return 0.0
    k = min(k, len(pred))
    idx = np.argsort(pred)[-k:][::-1]
    top_targets = target[idx]
    # Count positives (returns > 0)
    return float(np.mean(top_targets > 0))


def average_precision_at_k(pred: np.ndarray, target: np.ndarray, k: int) -> float:
    """Compute average precision@k.

    Average precision is the mean of precision@1, precision@2, ..., precision@k.
    """
    k = min(k, len(pred))
    precisions = [precision_at_k(pred, target, i + 1) for i in range(k)]
    return float(np.mean(precisions))


def compute_trading_metrics(returns: np.ndarray) -> Dict[str, float]:
    """Compute Sharpe, Sortino, Calmar and Max Drawdown on a sequence of returns.

    The returns are assumed to be per period (e.g. per minute). Sharpe ratio is
    computed as mean/standard deviation; Sortino uses downside deviation; Calmar
    is mean divided by maximum drawdown.
    """
    if len(returns) == 0:
        return {"sharpe": 0.0, "sortino": 0.0, "calmar": 0.0, "mdd": 0.0}
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    sharpe = mean_ret / (std_ret + 1e-8)
    downside = returns[returns < 0]
    sortino = mean_ret / (np.std(downside) + 1e-8) if len(downside) > 0 else 0.0
    # Compute cumulative returns
    cum = np.cumsum(returns)
    running_max = np.maximum.accumulate(cum)
    drawdown = running_max - cum
    mdd = np.max(drawdown) if len(drawdown) > 0 else 0.0
    calmar = mean_ret / (mdd + 1e-8)
    return {"sharpe": float(sharpe), "sortino": float(sortino), "calmar": float(calmar), "mdd": float(mdd)}


def diebold_mariano(loss1: np.ndarray, loss2: np.ndarray) -> Tuple[float, float]:
    """Perform Diebold–Mariano test for equal predictive accuracy.

    This simplified implementation computes the DM statistic using the sample
    mean of loss differences and an estimate of its variance. It returns
    (statistic, p_value).
    """
    diff = loss1 - loss2
    T = len(diff)
    if T < 2:
        return 0.0, 1.0
    mean_diff = np.mean(diff)
    var_diff = np.var(diff, ddof=1)
    # If variance is zero, return no difference
    if var_diff <= 0:
        return 0.0, 1.0
    stat = mean_diff / np.sqrt(var_diff / T)
    p_value = 2 * (1 - stats.t.cdf(abs(stat), df=T - 1))
    return float(stat), float(p_value)


def bootstrap_ci(
    data: np.ndarray,
    metric_fn: Callable[[np.ndarray], float],
    num_bootstrap: int = 1000,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Compute bootstrap confidence interval for a metric.

    Parameters
    ----------
    data: np.ndarray
        Sample data on which the metric is evaluated.
    metric_fn: callable
        Function that takes an array and returns a scalar.
    num_bootstrap: int
        Number of bootstrap resamples.
    alpha: float
        Significance level; returns (lower, upper) interval at 1-alpha.

    Returns
    -------
    Tuple[float, float]
        Lower and upper bounds of confidence interval.
    """
    n = len(data)
    if n == 0:
        return 0.0, 0.0
    metrics = []
    for _ in range(num_bootstrap):
        indices = np.random.randint(0, n, size=n)
        sample = data[indices]
        metrics.append(metric_fn(sample))
    metrics = np.sort(metrics)
    lower = np.percentile(metrics, 100 * (alpha / 2))
    upper = np.percentile(metrics, 100 * (1 - alpha / 2))
    return float(lower), float(upper)