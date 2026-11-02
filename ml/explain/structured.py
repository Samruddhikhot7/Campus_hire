"""SHAP on the structured features (the companion model, or a structured serving model) and the
exact coefficient x TF-IDF contributions of a linear TF-IDF model. Explanation only: models
and backgrounds are fitted offline (ml/explain/build.py).

Columns are grouped into named items a student can read: a numeric field with its missing
indicator, the one-hot columns of branch and of graduation year, and one item per skill flag.
Each item carries the student's own value. Academic fields are "as stated on your résumé".
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

ACADEMIC = {
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "entrance_percentile",
    "has_entrance_exam",
    "branch",
    "graduation_year",
}
STATED = "as stated on your résumé"
_NAMES = {
    "cgpa": "CGPA",
    "tenth_percentage": "10th-standard percentage",
    "twelfth_percentage": "12th-standard percentage",
    "entrance_percentile": "entrance-exam percentile",
    "has_entrance_exam": "an entrance exam stated",
    "branch": "branch",
    "graduation_year": "graduation year",
    "internship_months_total": "total internship months",
}


def group_of(feature: str) -> str:
    if feature.startswith("missing__"):
        return feature.removeprefix("missing__")
    if feature.startswith("skill__"):
        return feature
    for categorical in ("branch", "graduation_year"):
        if feature.startswith(f"{categorical}_"):
            return categorical
    return feature


def label_of(group: str) -> str:
    if group.startswith("skill__"):
        return f"the skill {group.removeprefix('skill__')}"
    name = _NAMES.get(group) or group.replace("n_", "number of ", 1).replace("_", " ")
    return f"{name} ({STATED})" if group in ACADEMIC else name


def student_value(group: str, record: dict[str, Any]) -> str:
    if group.startswith("skill__"):
        skills = {s.casefold() for s in record.get("skills", [])}
        return "listed" if group.removeprefix("skill__") in skills else "not listed"
    value = {**record.get("numeric", {}), **record.get("categorical", {})}.get(group)
    if value in (None, ""):
        return "not stated" if group in ACADEMIC else "not available"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def grouped(
    values: np.ndarray, names: Sequence[str], record: dict[str, Any]
) -> list[dict[str, Any]]:
    sums: dict[str, float] = {}
    for name, v in zip(names, values, strict=True):
        g = group_of(name)
        sums[g] = sums.get(g, 0.0) + float(v)
    return [
        {
            "feature": g,
            "label": label_of(g),
            "value": student_value(g, record),
            "contribution": v,
            "academic": g in ACADEMIC,
        }
        for g, v in sums.items()
    ]


def linear_shap(clf: Any, X: np.ndarray, background: np.ndarray) -> tuple[float, np.ndarray]:
    """shap.LinearExplainer on log-odds with an independent background (stored with the model)."""
    import shap

    explainer = shap.LinearExplainer(
        clf, shap.maskers.Independent(background, max_samples=len(background))
    )
    values = np.asarray(explainer.shap_values(X), dtype=float).reshape(len(X), -1)
    return float(np.ravel(explainer.expected_value)[0]), values


def tree_shap(clf: Any, X: np.ndarray) -> tuple[float, np.ndarray]:
    """shap.TreeExplainer (tree-path-dependent), positive class."""
    import shap

    explainer = shap.TreeExplainer(clf)
    values = np.asarray(explainer.shap_values(X), dtype=float)
    if values.ndim == 3:  # (rows, features, classes)
        values = values[:, :, 1]
    expected = np.ravel(explainer.expected_value)
    return float(expected[-1]), values.reshape(len(X), -1)


def tfidf_linear(pipeline: Any, clf: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Exact contributions of a linear model on TF-IDF: coefficient x TF-IDF value per term, in
    the raw score (log-odds for logistic regression, the decision value for a linear SVC)."""
    features = pipeline[:-1]
    X = features.transform([record])
    vectoriser = pipeline.named_steps["features"].named_steps["features"]  # TextSelector, TF-IDF
    terms = vectoriser.get_feature_names_out()
    coef = np.asarray(clf.coef_, dtype=float).ravel()
    row = X.tocsr()[0]
    contributions = {
        f"term: {terms[j]}": float(coef[j] * v) for j, v in zip(row.indices, row.data, strict=True)
    }
    intercept = float(np.ravel(clf.intercept_)[0])
    return {
        "method": "tfidf_linear",
        "baseline": intercept,
        "output": float(np.ravel(clf.decision_function(X))[0]),
        "contributions": contributions,
        "units": "raw score (before calibration)",
    }
