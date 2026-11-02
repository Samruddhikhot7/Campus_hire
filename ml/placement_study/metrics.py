"""Study metrics in numpy (fast enough for 2,000 paired bootstrap resamples per cell).

PR-AUC is average precision (step-wise, as sklearn's average_precision_score); ROC-AUC is the
Mann-Whitney statistic with ties counted half. Accuracy is always reported beside the accuracy
of predicting everyone "not placed" (CLAUDE.md rule 9). Tests compare these with sklearn.
"""

import itertools
from typing import Any

import numpy as np

THRESHOLD_METRICS = (
    "f1",
    "precision",
    "recall",
    "balanced_accuracy",
    "mcc",
    "accuracy",
    "accuracy_all_not_placed",
)
RANKING_METRICS = ("pr_auc", "roc_auc", "brier")
ALL_METRICS = RANKING_METRICS + THRESHOLD_METRICS


def average_precision(y: np.ndarray, s: np.ndarray) -> float | None:
    positives = int(y.sum())
    if positives == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_s, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def at_threshold(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = p >= threshold
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    tn = float(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    n = len(y)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": float((tp * tn - fp * fn) / denom) if denom else 0.0,
        "accuracy": (tp + tn) / n if n else 0.0,
        "accuracy_all_not_placed": float(np.sum(y == 0)) / n if n else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out: dict[str, Any] = {
        "n": len(y),
        "n_positives": int(y.sum()),
        "placed_rate": float(y.mean()) if len(y) else None,
        "pr_auc": average_precision(y, p),
        "roc_auc": roc_auc(y, p),
        "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
        "threshold": threshold,
    }
    out.update(at_threshold(y, p, threshold))
    return out


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The threshold maximising F1 on these (validation) scores; ties go to the lowest."""
    best, best_f1 = 0.5, -1.0
    for t in np.unique(p):
        f1 = at_threshold(y, p, float(t))["f1"]
        if f1 > best_f1 + 1e-12:
            best, best_f1 = float(t), f1
    return best


def bootstrap_indices(n: int, samples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(samples, n))


def bootstrap(
    y: np.ndarray, p: np.ndarray, threshold: float, indices: np.ndarray
) -> dict[str, np.ndarray]:
    """Metric values over the given resamples (same indices for every cell: paired)."""
    out: dict[str, list[float]] = {m: [] for m in ALL_METRICS}
    for idx in indices:
        yb, pb = y[idx], p[idx]
        values = {
            "pr_auc": average_precision(yb, pb),
            "roc_auc": roc_auc(yb, pb),
            "brier": float(np.mean((pb - yb) ** 2)),
            **at_threshold(yb, pb, threshold),
        }
        for m in ALL_METRICS:
            v = values[m]
            out[m].append(np.nan if v is None else float(v))
    return {m: np.array(v) for m, v in out.items()}


def interval(values: np.ndarray) -> list[float | None]:
    finite = values[np.isfinite(values)]
    if len(finite) < len(values) // 2:
        return [None, None]
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return [float(lo), float(hi)]


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    """Reliability curve: quantile bins of p, each with its mean prediction and observed rate."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bins = []
    for lo, hi in itertools.pairwise(edges):
        inside = (p >= lo) & (p <= hi) if hi == edges[-1] else (p >= lo) & (p < hi)
        if inside.any():
            bins.append(
                {
                    "lower": float(lo),
                    "upper": float(hi),
                    "n": int(inside.sum()),
                    "n_positives": int(y[inside].sum()),
                    "mean_predicted": float(p[inside].mean()),
                    "observed_rate": float(y[inside].mean()),
                }
            )
    return bins
