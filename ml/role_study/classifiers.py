"""Classifiers with their inner grid-search spaces, and the two non-learning baselines.

Multi-label (role suitability): LogisticRegression and SVC are wrapped one-vs-rest (one binary
model per role); RandomForest is natively multi-output. Single-label (primary role): each is
used as a multiclass model. LogisticRegression uses balanced class weights; SVC has
probability=True (Platt scaling, fitted inside the training fold by libsvm's internal CV).
"""

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

MAIN = ("logreg", "random_forest", "svc")
MULTILABEL = "multilabel"
PRIMARY = "primary"


def _grid(raw: Any, prefix: str) -> list[dict[str, list[Any]]]:
    grids = raw if isinstance(raw, list) else [raw or {}]
    return [{f"{prefix}{k}": list(v) for k, v in g.items()} for g in grids]


def build(name: str, task: str, cfg: dict[str, Any], seed: int) -> tuple[Any, list[dict]]:
    """(unfitted estimator, param grid for the step named 'clf')."""
    c = cfg.get(name, {})
    if name == "logreg":
        base: Any = LogisticRegression(
            class_weight=c.get("class_weight", "balanced"),
            max_iter=c.get("max_iter", 5000),
            random_state=seed,
        )
    elif name == "random_forest":
        rf = RandomForestClassifier(
            n_estimators=c.get("n_estimators", 500),
            class_weight=c.get("class_weight"),
            random_state=seed,
            n_jobs=c.get("n_jobs", -1),
        )
        return rf, _grid(c.get("grid"), "clf__")
    elif name == "svc":
        base = SVC(probability=True, class_weight=c.get("class_weight"), random_state=seed)
    else:
        raise ValueError(f"unknown classifier {name!r}")
    if task == MULTILABEL:
        return OneVsRestClassifier(base), _grid(c.get("grid"), "clf__estimator__")
    return base, _grid(c.get("grid"), "clf__")


def positive_proba(model: Any, X: Any, n_outputs: int) -> np.ndarray:
    """P(role) per column for a fitted multi-label model, whatever its proba layout."""
    raw = model.predict_proba(X)
    if isinstance(raw, list):  # multi-output forest: one (n, n_classes_j) array per role
        clf = model[-1] if hasattr(model, "steps") else model
        cols = []
        for j, proba in enumerate(raw):
            classes = list(clf.classes_[j])
            cols.append(proba[:, classes.index(1)] if 1 in classes else np.zeros(len(proba)))
        return np.column_stack(cols)
    return np.asarray(raw, dtype=float).reshape(-1, n_outputs)


def class_proba(model: Any, X: Any, n_classes: int) -> np.ndarray:
    """n x n_classes probabilities; classes absent from the training fold get 0."""
    clf = model[-1] if hasattr(model, "steps") else model
    raw = model.predict_proba(X)
    out = np.zeros((raw.shape[0], n_classes))
    out[:, np.asarray(clf.classes_, dtype=int)] = raw
    return out


class MajorityBaseline(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Predicts the training fold's majority per role (multi-label) or its majority class."""

    def __init__(self, task: str = MULTILABEL, n_classes: int = 0) -> None:
        self.task = task
        self.n_classes = n_classes

    def fit(self, X: Any, y: np.ndarray) -> "MajorityBaseline":
        y = np.asarray(y)
        if self.task == MULTILABEL:
            self.prevalence_ = y.mean(axis=0)
        else:
            self.freq_ = np.bincount(y, minlength=self.n_classes) / len(y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = len(X)
        if self.task == MULTILABEL:
            return np.tile((self.prevalence_ > 0.5).astype(int), (n, 1))
        return np.full(n, int(np.argmax(self.freq_)))

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        return np.tile(self.prevalence_ if self.task == MULTILABEL else self.freq_, (n, 1))


class KeywordBaseline(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Hand-written keyword rules per role (configs/role_study.yaml). Nothing is learned except
    the fallback class for the primary-role arm (the training fold's majority)."""

    def __init__(
        self,
        task: str = MULTILABEL,
        roles: Sequence[str] = (),
        keywords: dict[str, list[str]] | None = None,
        min_hits: int = 1,
    ) -> None:
        self.task = task
        self.roles = roles
        self.keywords = keywords
        self.min_hits = min_hits

    def _hits(self, X: Any) -> np.ndarray:
        rules = self.keywords or {}
        patterns = [
            re.compile(
                "|".join(rf"(?<![\w+#]){re.escape(k)}(?![\w+#])" for k in rules.get(r, [])) or "$^",
                re.IGNORECASE,
            )
            for r in self.roles
        ]
        return np.array([[len(p.findall(str(t))) for p in patterns] for t in X])

    def fit(self, X: Any, y: np.ndarray) -> "KeywordBaseline":
        if self.task == PRIMARY:
            self.fallback_ = int(np.argmax(np.bincount(np.asarray(y), minlength=len(self.roles))))
        return self

    def predict(self, X: Any) -> np.ndarray:
        hits = self._hits(X)
        if self.task == MULTILABEL:
            return (hits >= self.min_hits).astype(int)
        best = hits.argmax(axis=1)
        return np.where(hits.max(axis=1) >= self.min_hits, best, self.fallback_)
