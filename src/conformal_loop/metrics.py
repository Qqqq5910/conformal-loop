"""Evaluation metrics and bootstrap confidence intervals for closed-loop CP experiments."""

from __future__ import annotations

import math

import numpy as np


def worst_window_coverage(covered: np.ndarray, window: int = 100) -> float:
    """Minimum rolling coverage over all contiguous windows of length ``window``."""
    arr = np.asarray(covered, dtype=np.float64)
    n = arr.size
    if n == 0:
        return math.nan
    w = min(int(window), n)
    if w <= 0:
        raise ValueError(f"window must be positive, got {window}")
    csum = np.concatenate(([0.0], np.cumsum(arr)))
    rolling = (csum[w:] - csum[:-w]) / float(w)
    return float(np.min(rolling))


def vacuous_rate(
    widths: np.ndarray,
    max_width: float = 35.0,
    tol: float = 1e-6,
) -> float:
    """Fraction of steps where the deployed interval hit ``max_width`` (or non-finite)."""
    arr = np.asarray(widths, dtype=np.float64)
    if arr.size == 0:
        return math.nan
    if math.isfinite(max_width):
        hits = (~np.isfinite(arr)) | (arr >= max_width - tol)
    else:
        hits = ~np.isfinite(arr)
    return float(np.mean(hits))


def empty_rate(widths: np.ndarray, tol: float = 1e-9) -> float:
    """Fraction of steps where the deployed interval collapsed to width ``<= tol``."""
    arr = np.asarray(widths, dtype=np.float64)
    if arr.size == 0:
        return math.nan
    return float(np.mean(arr <= tol))


def q_total_variation(q_series: np.ndarray, normalize: bool = False) -> float:
    """Total variation ``sum_t |q_t - q_{t-1}|`` (optionally averaged per step)."""
    arr = np.asarray(q_series, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    tv = float(np.sum(np.abs(np.diff(arr))))
    if normalize:
        return tv / float(arr.size - 1)
    return tv


def alarm_detection_delay(
    alarm: np.ndarray,
    true_beta: np.ndarray,
    threshold: float = 1.0,
) -> float:
    """Steps from first ``true_beta >= threshold`` to first alarm at/after onset.

    Returns ``math.nan`` if no onset occurs or if the alarm never fires after onset.
    """
    a = np.asarray(alarm, dtype=bool)
    b = np.asarray(true_beta, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return math.nan
    onset_idx = np.flatnonzero(b >= threshold)
    if onset_idx.size == 0:
        return math.nan
    t0 = int(onset_idx[0])
    fired_after = np.flatnonzero(a[t0:])
    if fired_after.size == 0:
        return math.nan
    return float(fired_after[0])


def false_alarm_rate(
    alarm: np.ndarray,
    true_beta: np.ndarray,
    threshold: float = 1.0,
) -> float:
    """Binary indicator (0.0 or 1.0) of whether any alarm fired while ``true_beta < threshold``."""
    a = np.asarray(alarm, dtype=bool)
    b = np.asarray(true_beta, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return math.nan
    safe_mask = b < threshold
    if not np.any(safe_mask):
        return math.nan
    return 1.0 if bool(np.any(a[safe_mask])) else 0.0


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` via nonparametric percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n == 0:
        return math.nan, math.nan, math.nan
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha_tail = (1.0 - float(ci)) / 2.0
    low, high = np.quantile(boot_means, [alpha_tail, 1.0 - alpha_tail])
    return mean_val, float(low), float(high)


def compute_run_metrics(
    covered: np.ndarray,
    groups: np.ndarray,
    q_deployed: np.ndarray,
    true_beta: np.ndarray,
    alarm: np.ndarray | None = None,
    max_width: float = 35.0,
    window: int = 100,
    alarm_threshold: float = 1.0,
) -> dict[str, float | bool | int]:
    """Compute all summary metrics matching the ``results/runs.parquet`` schema."""
    cov = np.asarray(covered, dtype=np.float64)
    grp = np.asarray(groups, dtype=np.int64)
    widths = np.asarray(q_deployed, dtype=np.float64)
    tb = np.asarray(true_beta, dtype=np.float64)

    g0_mask = grp == 0
    g1_mask = grp == 1
    g0_cov = float(np.mean(cov[g0_mask])) if np.any(g0_mask) else math.nan
    g1_cov = float(np.mean(cov[g1_mask])) if np.any(g1_mask) else math.nan

    alm = np.zeros(cov.size, dtype=bool) if alarm is None else np.asarray(alarm, dtype=bool)

    onset_idx = np.flatnonzero(tb >= alarm_threshold)
    if onset_idx.size > 0:
        t0 = int(onset_idx[0])
        fired_after = np.flatnonzero(alm[t0:])
        alarm_triggered = bool(fired_after.size > 0)
        alarm_step = int(t0 + fired_after[0]) if alarm_triggered else -1
        delay = float(fired_after[0]) if alarm_triggered else math.nan
    else:
        fired_any = np.flatnonzero(alm)
        alarm_triggered = bool(fired_any.size > 0)
        alarm_step = int(fired_any[0]) if alarm_triggered else -1
        delay = math.nan

    far = false_alarm_rate(alm, tb, threshold=alarm_threshold)

    return {
        "marginal_coverage": float(np.mean(cov)) if cov.size > 0 else math.nan,
        "worst_window_coverage": worst_window_coverage(cov, window=window),
        "group0_coverage": g0_cov,
        "group1_coverage": g1_cov,
        "mean_width": float(np.mean(widths)) if widths.size > 0 else math.nan,
        "median_width": float(np.median(widths)) if widths.size > 0 else math.nan,
        "p95_width": float(np.quantile(widths, 0.95)) if widths.size > 0 else math.nan,
        "vacuous_rate": vacuous_rate(widths, max_width=max_width),
        "empty_rate": empty_rate(widths),
        "q_total_variation": q_total_variation(widths),
        "alarm_triggered": alarm_triggered,
        "alarm_step": alarm_step,
        "alarm_detection_delay": delay,
        "false_alarm_rate": far,
    }
