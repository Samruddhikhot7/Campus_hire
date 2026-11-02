"""Fold metrics, in numpy so the bootstrap over students stays fast (checked against sklearn
in tests/test_role_study.py).

Multi-label (role suitability), Y and P are n x k 0/1 arrays, Q holds P(role) per column:
  macro_f1, balanced_accuracy, mcc   means over the roles that have a positive in y_true (a
                                      role absent from a test fold is undefined there, not 0)
  recall:<role>                       per role; None where the role is absent
  log_loss                            mean binary log-loss over roles
Single-label (primary role), y and p are class indices, Q is n x n_classes:
  accuracy, macro_f1, balanced_accuracy (mean recall over classes present), mcc (multiclass),
  recall:<role>, log_loss.
Accuracy is computed for the primary-role arm only and never reported alone.
"""

from collections.abc import Sequence

import numpy as np

EPS = 1e-15
PRIMARY_METRIC = "macro_f1"
MULTILABEL_METRICS = ("macro_f1", "balanced_accuracy", "mcc", "log_loss")
PRIMARY_METRICS = ("macro_f1", "balanced_accuracy", "mcc", "accuracy", "log_loss")
HIGHER_IS_BETTER = {"log_loss": False}


def _counts(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, ...]:
    tp = ((y == 1) & (p == 1)).sum(axis=0).astype(float)
    fp = ((y == 0) & (p == 1)).sum(axis=0).astype(float)
    fn = ((y == 1) & (p == 0)).sum(axis=0).astype(float)
    tn = ((y == 0) & (p == 0)).sum(axis=0).astype(float)
    return tp, fp, fn, tn


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def multilabel(
    Y: np.ndarray, P: np.ndarray, Q: np.ndarray | None, roles: Sequence[str]
) -> dict[str, float | None]:
    tp, fp, fn, tn = _counts(Y, P)
    present = (tp + fn) > 0
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _safe_div(tp * tn - fp * fn, denom)
    out: dict[str, float | None] = {}
    if present.any():
        out["macro_f1"] = float(f1[present].mean())
        out["balanced_accuracy"] = float(((recall + specificity) / 2)[present].mean())
        out["mcc"] = float(mcc[present].mean())
    else:
        out["macro_f1"] = out["balanced_accuracy"] = out["mcc"] = None
    if Q is None:
        out["log_loss"] = None
    else:
        q = np.clip(Q, EPS, 1 - EPS)
        out["log_loss"] = float(-(Y * np.log(q) + (1 - Y) * np.log(1 - q)).mean())
    for j, role in enumerate(roles):
        out[f"recall:{role}"] = float(recall[j]) if present[j] else None
    return out


def single_label(
    y: np.ndarray, p: np.ndarray, Q: np.ndarray | None, classes: Sequence[str]
) -> dict[str, float | None]:
    k = len(classes)
    cm = np.zeros((k, k))
    np.add.at(cm, (y, p), 1)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    present = support > 0
    recall = _safe_div(tp, support)
    precision = _safe_div(tp, predicted)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    n = cm.sum()
    c = tp.sum()
    cov = c * n - (predicted * support).sum()
    den = np.sqrt((n * n - (predicted**2).sum()) * (n * n - (support**2).sum()))
    out: dict[str, float | None] = {
        "accuracy": float(c / n) if n else None,
        "macro_f1": float(f1[present].mean()) if present.any() else None,
        "balanced_accuracy": float(recall[present].mean()) if present.any() else None,
        "mcc": float(cov / den) if den > 0 else 0.0,
    }
    if Q is None:
        out["log_loss"] = None
    else:
        q = np.clip(Q[np.arange(len(y)), y], EPS, 1.0)
        out["log_loss"] = float(-np.log(q).mean())
    for j, role in enumerate(classes):
        out[f"recall:{role}"] = float(recall[j]) if present[j] else None
    return out
