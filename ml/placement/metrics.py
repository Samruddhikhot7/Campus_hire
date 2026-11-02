"""Placement metrics: PR-AUC against prevalence, ROC-AUC, Brier, calibration slope and
intercept, and F1 / precision / recall at the chosen threshold. Accuracy is not computed."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-6
POINT_METRICS = (
    "pr_auc",
    "roc_auc",
    "brier",
    "calibration_slope",
    "calibration_intercept",
    "f1",
    "precision",
    "recall",
)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    """Slope: logistic regression of y on logit(p). Intercept: calibration-in-the-large, the
    intercept of that regression with the slope fixed at 1 (offset logit(p)). Newton steps."""
    if len(np.unique(y)) < 2:
        return None, None
    x = _logit(p)
    beta = np.zeros(2)
    design = np.column_stack([np.ones_like(x), x])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(design @ beta)))
        w = mu * (1 - mu) + 1e-12
        step = np.linalg.solve(
            design.T @ (design * w[:, None]) + 1e-9 * np.eye(2), design.T @ (y - mu)
        )
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + x)))
        step = (y - mu).sum() / ((mu * (1 - mu)).sum() + 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return float(beta[1]), float(a)


def compute(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    both = len(np.unique(y)) == 2
    pred = (p >= threshold).astype(int)
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "n": len(y),
        "n_positives": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p)) if len(y) else None,
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "threshold": threshold,
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 on validation predictions (ties: the lowest threshold)."""
    candidates = np.unique(np.round(p, 6))
    best, best_f1 = 0.5, -1.0
    for t in candidates:
        f1 = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f1 > best_f1 + 1e-12:
            best, best_f1 = float(t), f1
    return best


def bootstrap(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, threshold: float, samples: int, seed: int
) -> dict[str, list[float | None]]:
    """95% percentile intervals, resampling students (groups) with replacement."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    collected: dict[str, list[float]] = {k: [] for k in POINT_METRICS}
    for _ in range(samples):
        idx = np.concatenate([index[g] for g in rng.choice(unique, len(unique))])
        m = compute(y[idx], p[idx], threshold)
        for k in POINT_METRICS:
            if m[k] is not None:
                collected[k].append(m[k])
    out: dict[str, list[float | None]] = {}
    for k, vals in collected.items():
        out[k] = (
            [float(v) for v in np.percentile(vals, [2.5, 97.5])]
            if len(vals) >= samples // 2
            else [None, None]
        )
    return out


def paired_difference(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    groups: np.ndarray,
    samples: int,
    seed: int,
    metric: str = "pr_auc",
) -> dict[str, Any]:
    """Paired bootstrap of metric(a) - metric(b) on the same resampled students."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    fn = average_precision_score if metric == "pr_auc" else roc_auc_score
    diffs = []
    for _ in range(samples):
        idx = np.concatenate([index[g] for g in rng.choice(unique, len(unique))])
        if len(np.unique(y[idx])) == 2:
            diffs.append(fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx]))
    point = float(fn(y, p_a) - fn(y, p_b)) if len(np.unique(y)) == 2 else None
    if len(diffs) < samples // 2 or point is None:
        return {"metric": metric, "difference": point, "ci": [None, None], "effect": False}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "metric": metric,
        "difference": point,
        "ci": [float(lo), float(hi)],
        "effect": bool(lo > 0 or hi < 0),
    }
