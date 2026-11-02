"""Nested, group-aware cross-validation of one cell on one outer fold.

Outer: repeated StratifiedGroupKFold (stratified on the primary role, groups from groups.py).
Inner: StratifiedGroupKFold(3) built on the outer training part only, handed to GridSearchCV as
explicit splits, so hyper-parameters are never chosen with outer-test résumés. The whole
Pipeline (representation + classifier) is cloned and refitted for every inner split and once on
the full outer training part.
"""

import time
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ml.role_study import classifiers, metrics, representations
from ml.role_study.classifiers import MULTILABEL, KeywordBaseline, MajorityBaseline

MAIN_ARM, CONTROL_ARM, EXTRA_ARM = "main", "control", "extra"
CONTROLS = ("majority", "keyword_rules", "shuffled_labels")


@dataclass(frozen=True)
class Cell:
    task: str
    representation: str
    algorithm: str
    arm: str = MAIN_ARM

    @property
    def name(self) -> str:
        return f"{self.representation}+{self.algorithm}"


@dataclass
class FoldOutput:
    pred: np.ndarray
    proba: np.ndarray | None
    fit_seconds: float
    predict_seconds: float
    best_params: dict[str, Any]


@contextmanager
def quiet() -> Iterator[None]:
    """Silence expected warnings of tiny folds; anything else still surfaces."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"The least populated class")
        warnings.filterwarnings("ignore", message=r"Label .* is present in all training examples")
        warnings.filterwarnings("ignore", message=r"Label not .* is present in all training")
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        # scikit-learn 1.9 deprecates SVC(probability=True) (removal in 1.11; pinned ~=1.9.1).
        # The replacement, CalibratedClassifierCV, needs >= 3 members per class in every fold,
        # which small folds do not have. Revisit before upgrading (docs/role_study.md).
        warnings.filterwarnings(
            "ignore", message=r"The `probability` parameter was deprecated", category=FutureWarning
        )
        yield


def stratify_labels(Y: np.ndarray, primary: np.ndarray) -> np.ndarray:
    """Primary role where known, else the first positive role, else a 'none' class."""
    first = np.where(Y.any(axis=1), Y.argmax(axis=1), Y.shape[1])
    return np.where(primary >= 0, primary, first)


def outer_splits(
    strat: np.ndarray, groups: np.ndarray, repeats: int, folds: int, seed: int
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    out = []
    with quiet():
        for r in range(repeats):
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + r)
            out.append(list(cv.split(np.zeros(len(strat)), strat, groups)))
    return out


def inner_splits(
    strat: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    k = min(n_splits, len(np.unique(groups)))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    with quiet():
        return list(cv.split(np.zeros(len(strat)), strat, groups))


def _scorer(task: str, labels: Sequence[str]) -> Any:
    def score(y: np.ndarray, p: np.ndarray) -> float:
        m = (
            metrics.multilabel(np.asarray(y), np.asarray(p), None, labels)
            if task == MULTILABEL
            else metrics.single_label(np.asarray(y), np.asarray(p), None, labels)
        )
        return float(m[metrics.PRIMARY_METRIC] or 0.0)

    return make_scorer(score)


def build_pipeline(cell: Cell, cfg: dict[str, Any], seed: int) -> tuple[Pipeline, list[dict]]:
    features = representations.build(cell.representation, cfg["representations"], seed)
    clf, grid = classifiers.build(cell.algorithm, cell.task, cfg["classifiers"], seed)
    return Pipeline([("features", features), ("clf", clf)]), grid


def fit_predict_fold(
    cell: Cell,
    texts: np.ndarray,
    target: np.ndarray,
    labels: Sequence[str],
    strat: np.ndarray,
    groups: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> FoldOutput:
    """Fit `cell` on `train` (with an inner grid search on `train` only) and predict `test`."""
    task = cell.task
    start = time.perf_counter()
    best: dict[str, Any] = {}
    with quiet():
        if cell.representation == "majority":
            model: Any = MajorityBaseline(task, n_classes=len(labels)).fit(
                texts[train], target[train]
            )
        elif cell.representation == "keyword_rules":
            kw = cfg["controls"]["keyword_rules"]
            model = KeywordBaseline(task, list(labels), kw["keywords"], kw.get("min_hits", 1))
            model.fit(texts[train], target[train])
        else:
            pipeline, grid = build_pipeline(cell, cfg, seed)
            search = GridSearchCV(
                pipeline,
                grid,
                cv=inner_splits(strat[train], groups[train], cfg["cv"]["inner_folds"], seed),
                scoring=_scorer(task, labels),
                refit=True,
                error_score="raise",
                n_jobs=cfg["cv"].get("n_jobs", 1),
            )
            search.fit(texts[train], target[train])
            model = search.best_estimator_
            best = dict(search.best_params_.items())
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = np.asarray(model.predict(texts[test]))
        proba: np.ndarray | None
        if cell.representation == "keyword_rules":
            proba = None
        elif task == MULTILABEL:
            proba = (
                model.predict_proba(texts[test])
                if isinstance(model, MajorityBaseline)
                else classifiers.positive_proba(model, texts[test], len(labels))
            )
        else:
            proba = (
                model.predict_proba(texts[test])
                if isinstance(model, MajorityBaseline)
                else classifiers.class_proba(model, texts[test], len(labels))
            )
        predict_seconds = time.perf_counter() - start
    return FoldOutput(pred, proba, fit_seconds, predict_seconds, best)


def fold_metrics(
    task: str, y: np.ndarray, out: FoldOutput, labels: Sequence[str]
) -> dict[str, float | None]:
    m = (
        metrics.multilabel(y, out.pred, out.proba, labels)
        if task == MULTILABEL
        else metrics.single_label(y, out.pred, out.proba, labels)
    )
    m["fit_seconds"] = out.fit_seconds
    m["predict_seconds"] = out.predict_seconds
    return m
