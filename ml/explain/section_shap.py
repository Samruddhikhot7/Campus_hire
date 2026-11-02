"""SHAP over résumé sections, through the FULL serving pipeline (the primary explanation).

The players are the sections present in the résumé (ml/explain/sections.py, at most 8). The
value of a subset is the calibrated probability the serving pipeline gives to the record whose
model_text keeps only those sections; a removed section is absent from the text. The baseline
is the output for an empty résumé (no section). Exact Shapley values (shap.ExactExplainer,
2^n evaluations) for at most `exact_max_sections` sections, else shap.PermutationExplainer with
`max_evals`. Both are additive: baseline + contributions = output.

What this says: how the model's output depends on each part of the résumé. It does not say
which words or skills inside a section matter, and it is not a reason the student could act on.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ml.explain import sections as sec

Predict = Callable[[Sequence[dict[str, Any]]], np.ndarray]


def section_game(predict: Predict, record: dict[str, Any]) -> tuple[list[str], Any, Any]:
    """(players, value function on a 0/1 matrix, the split)."""
    s = sec.split(str(record["model_text"]))
    players = s.players

    def value(masks: np.ndarray) -> np.ndarray:
        masks = np.atleast_2d(np.asarray(masks))
        rows = [
            {
                **record,
                "model_text": sec.compose(s, [p for p, on in zip(players, m, strict=True) if on]),
            }
            for m in masks
        ]
        return np.asarray(predict(rows), dtype=float)

    return players, value, s


def explain_sections(
    predict: Predict,
    record: dict[str, Any],
    *,
    max_evals: int = 64,
    exact_max_sections: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    import shap

    players, value, _ = section_game(predict, record)
    n = len(players)
    if n == 0:
        out = float(value(np.zeros((1, 0)))[0])
        return {
            "method": "section_shap",
            "algorithm": "none (no section)",
            "players": [],
            "baseline": out,
            "output": out,
            "contributions": {},
            "n_evaluations": 1,
        }
    calls: list[int] = []

    def counted(masks: np.ndarray) -> np.ndarray:
        calls.append(len(np.atleast_2d(masks)))
        return value(masks)

    masker = shap.maskers.Independent(np.zeros((1, n)))  # absent = removed from the text
    x = np.ones((1, n))
    if n <= exact_max_sections:
        explanation = shap.ExactExplainer(counted, masker)(x)
        algorithm = f"exact Shapley values (shap.ExactExplainer, {n} sections)"
    else:
        evals = max(max_evals, 2 * n + 1)  # PermutationExplainer's minimum
        explainer = shap.PermutationExplainer(counted, masker, seed=seed)
        explanation = explainer(x, max_evals=evals)
        algorithm = f"shap.PermutationExplainer (max_evals {evals}, seed {seed})"
    values = np.asarray(explanation.values, dtype=float).reshape(-1)
    baseline = float(np.ravel(explanation.base_values)[0])
    output = float(value(x)[0])  # the model's real output for the whole résumé
    return {
        "method": "section_shap",
        "algorithm": algorithm,
        "players": players,
        "baseline": baseline,
        "output": output,
        "additivity_gap": abs(baseline + float(values.sum()) - output),
        "contributions": {p: float(v) for p, v in zip(players, values, strict=True)},
        "n_evaluations": int(sum(calls)),
    }
