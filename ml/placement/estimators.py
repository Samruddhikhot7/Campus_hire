"""Model pipelines for placement: baselines, LR, RF, XGBoost and the experimental SMOTE-NC arm.

Every pipeline starts with the same preprocessing (median imputation and scaling of numeric
columns, one-hot encoding of categorical ones), fitted inside each training fold. Imbalance:
balanced class weights (LR, RF), scale_pos_weight computed from the training labels inside
fit (XGBoost). SMOTE-NC creates synthetic minority rows only inside `fit`, i.e. only from the
training fold it is given, never before splitting; it is labelled experimental.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

MAIN = ("logreg", "random_forest", "xgboost")
BASELINES = ("baseline_prevalence", "baseline_cgpa")
EXPERIMENTAL = ("smote_nc_logreg",)


def _float(X: Any) -> np.ndarray:
    return np.asarray(X, dtype=float)


def preprocess(n_numeric: int, n_categorical: int) -> ColumnTransformer:
    parts: list[tuple[str, Any, list[int]]] = []
    if n_numeric:
        parts.append(
            (
                "num",
                Pipeline(
                    [
                        ("float", FunctionTransformer(_float)),
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(range(n_numeric)),
            )
        )
    if n_categorical:
        parts.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(range(n_numeric, n_numeric + n_categorical)),
            )
        )
    return ColumnTransformer(parts)


class BalancedXGBClassifier(XGBClassifier):  # type: ignore[misc]
    """XGBoost with scale_pos_weight = negatives / positives of the data it is fitted on."""

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "BalancedXGBClassifier":
        y = np.asarray(y)
        positives = int(y.sum())
        self.set_params(scale_pos_weight=float((len(y) - positives) / max(positives, 1)))
        super().fit(X, y, **kwargs)
        return self


class SmoteNCClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """SMOTE-NC (Chawla et al. 2002) applied to the training data passed to fit, then the
    wrapped pipeline is fitted on the augmented data. Experimental arm."""

    def __init__(
        self,
        estimator: Any = None,
        n_numeric: int = 0,
        k_neighbors: int = 5,
        random_state: int = 0,
    ) -> None:
        self.estimator = estimator
        self.n_numeric = n_numeric
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def _oversample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        minority = np.flatnonzero(y == 1)
        need = int((y == 0).sum() - len(minority))
        if len(minority) < 2 or need <= 0:
            return X, y
        num = np.asarray(X[:, : self.n_numeric], dtype=float)
        medians = np.where(np.isnan(np.nanmedian(num, axis=0)), 0.0, np.nanmedian(num, axis=0))
        num = np.where(np.isnan(num), medians, num)
        cat = X[:, self.n_numeric :]
        m_num, m_cat = num[minority], cat[minority]
        sd = m_num.std(axis=0)
        scale = np.where(sd > 0, sd, 1.0)
        penalty = float(np.median(sd)) ** 2 if sd.size else 1.0
        z = m_num / scale
        dist = ((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=2)
        if m_cat.shape[1]:
            dist = dist + penalty * (m_cat[:, None, :] != m_cat[None, :, :]).sum(axis=2)
        np.fill_diagonal(dist, np.inf)
        k = min(self.k_neighbors, len(minority) - 1)
        neighbours = np.argsort(dist, axis=1)[:, :k]
        new_rows = np.empty((need, X.shape[1]), dtype=object)
        for r in range(need):
            i = rng.integers(len(minority))
            j = neighbours[i, rng.integers(k)]
            gap = rng.random()
            new_rows[r, : self.n_numeric] = m_num[i] + gap * (m_num[j] - m_num[i])
            for c in range(m_cat.shape[1]):
                values, counts = np.unique(m_cat[neighbours[i], c].astype(str), return_counts=True)
                new_rows[r, self.n_numeric + c] = values[np.argmax(counts)]
        return np.vstack([X, new_rows]), np.concatenate([y, np.ones(need, dtype=y.dtype)])

    def fit(self, X: Any, y: Any) -> "SmoteNCClassifier":
        X_aug, y_aug = self._oversample(np.asarray(X, dtype=object), np.asarray(y))
        self.n_synthetic_ = len(y_aug) - len(y)
        self.estimator_ = clone(self.estimator).fit(X_aug, y_aug)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict(X))


def build(
    name: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
    cfg: dict[str, Any],
    seed: int,
) -> tuple[Any, list[dict[str, list[Any]]]]:
    """(unfitted estimator, grid) for model `name`."""
    n_num, n_cat = len(numeric), len(categorical)
    models = cfg.get("models", {})
    if name == "baseline_prevalence":
        return Pipeline([("clf", DummyClassifier(strategy="prior"))]), []
    if name == "baseline_cgpa":
        if "cgpa" not in numeric:
            raise ValueError("baseline_cgpa needs the cgpa feature")
        col = list(numeric).index("cgpa")
        pipe = Pipeline(
            [
                ("pick", ColumnTransformer([("cgpa", "passthrough", [col])])),
                ("float", FunctionTransformer(_float)),
                ("impute", SimpleImputer(strategy="median")),
                ("clf", LogisticRegression(class_weight="balanced", random_state=seed)),
            ]
        )
        return pipe, []
    if name == "logreg":
        clf: Any = LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed)
    elif name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=models.get("random_forest", {}).get("n_estimators", 500),
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    elif name == "xgboost":
        clf = BalancedXGBClassifier(
            random_state=seed, n_jobs=1, eval_metric="logloss", tree_method="hist"
        )
    elif name == "smote_nc_logreg":
        inner = Pipeline(
            [
                ("pre", preprocess(n_num, n_cat)),
                ("clf", LogisticRegression(max_iter=5000, random_state=seed)),  # no class weights
            ]
        )
        spec = models.get("smote_nc_logreg", {})
        wrapper = SmoteNCClassifier(inner, n_num, spec.get("k_neighbors", 5), seed)
        grid = {f"estimator__clf__{k}": list(v) for k, v in (spec.get("grid") or {}).items()}
        return wrapper, [grid] if grid else []
    else:
        raise ValueError(f"unknown model {name!r}")
    grid_raw = models.get(name, {}).get("grid") or {}
    pipe = Pipeline([("pre", preprocess(n_num, n_cat)), ("clf", clf)])
    return pipe, [{f"clf__{k}": list(v) for k, v in grid_raw.items()}] if grid_raw else []
