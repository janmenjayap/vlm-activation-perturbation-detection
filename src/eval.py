"""AUROC and Expected Calibration Error from a list of (score, label) records."""
from __future__ import annotations
from typing import Iterable, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(scores: Iterable[float], labels: Iterable[int]) -> float:
    s = np.asarray(list(scores), dtype=float)
    y = np.asarray(list(labels), dtype=int)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def ece(probs: Iterable[float], labels: Iterable[int], n_bins: int = 10) -> float:
    p = np.asarray(list(probs), dtype=float)
    y = np.asarray(list(labels), dtype=int)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if mask.sum() == 0:
            continue
        acc = y[mask].mean()
        conf = p[mask].mean()
        e += (mask.mean()) * abs(acc - conf)
    return float(e)


def reliability_bins(probs, labels, n_bins=10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = np.asarray(probs); y = np.asarray(labels)
    bins = np.linspace(0, 1, n_bins + 1)
    centers, accs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.sum() == 0: continue
        centers.append((lo + hi) / 2)
        accs.append(y[m].mean())
        counts.append(m.sum())
    return np.array(centers), np.array(accs), np.array(counts)


def bootstrap_auroc_ci(
    scores, labels, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point_auroc, lo, hi) at the (1-alpha) confidence level via the
    standard paired bootstrap on (score, label) pairs.
    """
    s = np.asarray(list(scores), dtype=float)
    y = np.asarray(list(labels), dtype=int)
    if y.min() == y.max():
        return (float("nan"), float("nan"), float("nan"))
    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(s)
    aurocs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys, ss = y[idx], s[idx]
        if ys.min() == ys.max():
            aurocs[i] = np.nan
        else:
            aurocs[i] = roc_auc_score(ys, ss)
    valid = aurocs[~np.isnan(aurocs)]
    lo = float(np.quantile(valid, alpha / 2))
    hi = float(np.quantile(valid, 1 - alpha / 2))
    return (point, lo, hi)
