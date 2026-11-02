"""Inputs of the placement study: a list of records (ml/data/synthetic_ubs.py), never a frame.

TextSelector picks model_text; StructuredFeatures builds the structured block:
  * numeric fields: median imputation and standard scaling, fitted on train;
  * one missing-indicator column per academic field, always present, so a résumé that states
    no CGPA is told apart from an average one (scenario b and c rely on it);
  * one-hot branch and graduation year (unknown or missing -> all zeros);
  * binary skill flags for skills named in at least `min_df` training résumés.
Name, e-mail, phone, college, school and city are not fields of the record and so never
features.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data.synthetic_ubs import ACADEMIC_NUMERIC, CATEGORICAL, NUMERIC

ACADEMIC_INDICATORS = (
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "entrance_percentile",
    "branch",
    "graduation_year",
)


def _identity(items: Any) -> Any:
    return items


class TextSelector(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    def fit(self, X: Sequence[dict[str, Any]], y: Any = None) -> "TextSelector":
        return self

    def transform(self, X: Sequence[dict[str, Any]]) -> list[str]:
        return [str(r["model_text"]) for r in X]


class StructuredFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    def __init__(self, min_df: int = 5) -> None:
        self.min_df = min_df

    def _numeric(self, X: Sequence[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [np.nan if r["numeric"].get(n) is None else float(r["numeric"][n]) for n in NUMERIC]
                for r in X
            ],
            dtype=float,
        ).reshape(len(X), len(NUMERIC))

    def _categorical(self, X: Sequence[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [
                    "missing" if r["categorical"].get(n) in (None, "") else str(r["categorical"][n])
                    for n in CATEGORICAL
                ]
                for r in X
            ],
            dtype=object,
        ).reshape(len(X), len(CATEGORICAL))

    def _indicators(self, X: Sequence[dict[str, Any]]) -> np.ndarray:
        rows = []
        for r in X:
            values = {**r["numeric"], **r["categorical"]}
            rows.append([float(values.get(n) in (None, "")) for n in ACADEMIC_INDICATORS])
        return np.array(rows, dtype=float).reshape(len(X), len(ACADEMIC_INDICATORS))

    def fit(self, X: Sequence[dict[str, Any]], y: Any = None) -> "StructuredFeatures":
        numeric = self._numeric(X)
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(numeric)
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(numeric))
        self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            self._categorical(X)
        )
        self.skills_ = CountVectorizer(
            analyzer=_identity,
            binary=True,
            min_df=min(self.min_df, max(len(X), 1)),
            lowercase=False,
        ).fit([[s.casefold() for s in r["skills"]] for r in X])
        return self

    def transform(self, X: Sequence[dict[str, Any]]) -> np.ndarray:
        numeric = self.scaler_.transform(self.imputer_.transform(self._numeric(X)))
        categorical = self.onehot_.transform(self._categorical(X))
        skills = self.skills_.transform([[s.casefold() for s in r["skills"]] for r in X]).toarray()
        return np.hstack([numeric, self._indicators(X), categorical, skills]).astype(float)

    def feature_names(self) -> list[str]:
        return (
            list(NUMERIC)
            + [f"missing__{n}" for n in ACADEMIC_INDICATORS]
            + [str(n) for n in self.onehot_.get_feature_names_out(list(CATEGORICAL))]
            + [f"skill__{s}" for s in self.skills_.get_feature_names_out()]
        )


__all__ = ["ACADEMIC_NUMERIC", "StructuredFeatures", "TextSelector"]
