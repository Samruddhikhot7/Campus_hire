"""Feature rows -> the model's input matrix. Shared by training and serving; fits nothing.

Columns are numeric features (float, missing = NaN) then categorical ones (str, missing =
"missing"). Every fitted transformation (imputer, scaler, one-hot encoder) is a step of the
model Pipeline, fitted inside the training folds.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

MISSING = "missing"


def to_matrix(
    rows: Sequence[Mapping[str, Any]], numeric: Sequence[str], categorical: Sequence[str]
) -> np.ndarray:
    out = np.empty((len(rows), len(numeric) + len(categorical)), dtype=object)
    for i, row in enumerate(rows):
        for j, name in enumerate(numeric):
            value = row.get(name)
            out[i, j] = np.nan if value is None else float(value)
        for j, name in enumerate(categorical, start=len(numeric)):
            value = row.get(name)
            out[i, j] = MISSING if value in (None, "") else str(value)
    return out
