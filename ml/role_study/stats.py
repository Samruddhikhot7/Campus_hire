"""Intervals and paired tests for the study.

* Bootstrap over students: résumés are resampled with replacement; for each resample the metric
  is computed on every repeat's out-of-fold predictions and averaged over repeats. The 95%
  interval is the 2.5th-97.5th percentile. Differences between two cells use the same resample
  for both (paired).
* Friedman test across the main cells, blocks = the outer folds (same folds for every cell).
* Pairwise Wilcoxon signed-rank tests on the fold scores, Holm-adjusted over all pairs.
* A winner is named only if the Friedman test and every Holm-adjusted comparison of the best
  cell against the others have p < 0.05 AND every bootstrap interval of the difference excludes
  zero. Otherwise: "no clear winner". Note the folds of repeated CV are not independent, so the
  p-values are optimistic; the interval condition guards against that.
"""

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import stats as sps

ALPHA = 0.05
OOF = list[tuple[np.ndarray, np.ndarray | None]]  # per repeat: (predictions, probabilities)
MetricFn = Callable[[np.ndarray, np.ndarray, np.ndarray | None], float | None]


def _mean_over_repeats(fn: MetricFn, y: np.ndarray, oof: OOF, idx: np.ndarray) -> float | None:
    values = [fn(y[idx], p[idx], None if q is None else q[idx]) for p, q in oof]
    kept = [v for v in values if v is not None]
    return float(np.mean(kept)) if kept else None


def bootstrap_ci(
    fn: MetricFn, y: np.ndarray, oof: OOF, samples: int, seed: int
) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(samples):
        v = _mean_over_repeats(fn, y, oof, rng.integers(0, n, n))
        if v is not None:
            values.append(v)
    if len(values) < samples // 2:
        return None, None
    lo, hi = np.percentile(values, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def bootstrap_diff_ci(
    fn: MetricFn, y: np.ndarray, oof_a: OOF, oof_b: OOF, samples: int, seed: int
) -> tuple[float | None, float | None]:
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        a = _mean_over_repeats(fn, y, oof_a, idx)
        b = _mean_over_repeats(fn, y, oof_b, idx)
        if a is not None and b is not None:
            values.append(a - b)
    if len(values) < samples // 2:
        return None, None
    lo, hi = np.percentile(values, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def holm(pvalues: Sequence[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return [float(x) for x in adjusted]


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="zsplit", method="approx").pvalue)


def compare_cells(
    fold_scores: dict[str, np.ndarray],
    diff_ci: Callable[[str, str], tuple[float | None, float | None]],
) -> dict[str, Any]:
    """Friedman over all cells, Holm-adjusted pairwise Wilcoxon, and the winner rule."""
    names = sorted(fold_scores)
    means = {n: float(np.mean(fold_scores[n])) for n in names}
    result: dict[str, Any] = {"cells": names, "means": means}
    if len(names) < 3:
        result.update(friedman=None, pairs=[], best=None, winner=None, verdict="no clear winner")
        return result
    stacked = [fold_scores[n] for n in names]
    if np.allclose(np.ptp(np.vstack(stacked), axis=0), 0):
        friedman = {"statistic": 0.0, "p": 1.0}
    else:
        stat, p = sps.friedmanchisquare(*stacked)
        friedman = {"statistic": float(stat), "p": float(p)}
    pairs: list[dict[str, Any]] = [
        {
            "a": a,
            "b": b,
            "mean_diff": means[a] - means[b],
            "p": wilcoxon_p(fold_scores[a], fold_scores[b]),
        }
        for a, b in itertools.combinations(names, 2)
    ]
    for pair, adj in zip(pairs, holm([p["p"] for p in pairs]), strict=True):
        pair["p_holm"] = adj
    best = max(names, key=lambda n: means[n])
    against_best: list[dict[str, Any]] = []
    for pair in pairs:
        if best not in (pair["a"], pair["b"]):
            continue
        other: str = pair["b"] if pair["a"] == best else pair["a"]
        lo, hi = diff_ci(best, other)
        pair["diff_ci"] = [lo, hi]
        against_best.append(
            {
                "other": other,
                "mean_diff": means[best] - means[other],
                "ci": [lo, hi],
                "p_holm": pair["p_holm"],
                "separated": bool(pair["p_holm"] < ALPHA and lo is not None and lo > 0),
            }
        )
    winner = (
        best
        if friedman["p"] < ALPHA and against_best and all(c["separated"] for c in against_best)
        else None
    )
    result.update(
        friedman=friedman,
        pairs=pairs,
        best=best,
        best_vs_others=against_best,
        tied_with_best=sorted(c["other"] for c in against_best if not c["separated"]),
        winner=winner,
        verdict=f"winner: {winner}" if winner else "no clear winner",
    )
    return result
