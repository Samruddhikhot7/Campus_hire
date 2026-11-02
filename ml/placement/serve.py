"""Serving a promoted placement model. Loads and predicts only; nothing here fits.

The artifact (model.joblib from ml/placement/train.py) is loaded only if its SHA-256 matches
the registry record, then cached by hash.
"""

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.placement.matrix import to_matrix


class ArtifactError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _load(path: str, sha256: str) -> dict[str, Any]:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ArtifactError("model artifact fingerprint does not match the registry")
    artifact: dict[str, Any] = joblib.load(path)
    return artifact


def load(model_dir: Path, artifact_uri: str, sha256: str) -> dict[str, Any]:
    path = (model_dir / artifact_uri).resolve()
    if not path.is_relative_to(model_dir.resolve()) or not path.is_file():
        raise ArtifactError(f"model artifact not found: {artifact_uri}")
    return _load(str(path), sha256)


def band(probability: float, bands: dict[str, float]) -> str:
    if probability < bands["low_below"]:
        return "low"
    if probability >= bands["high_from"]:
        return "high"
    return "medium"


def predict(artifact: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
    X = to_matrix([features], artifact["numeric"], artifact["categorical"])
    probability = float(np.asarray(artifact["model"].predict_proba(X))[0, 1])
    replicates = [float(np.asarray(r.predict_proba(X))[0, 1]) for r in artifact["replicates"]]
    lo, hi = (
        (float(np.percentile(replicates, 2.5)), float(np.percentile(replicates, 97.5)))
        if replicates
        else (None, None)
    )
    return {
        "probability": probability,
        "ci_low": lo,
        "ci_high": hi,
        "band": band(probability, artifact["bands"]),
        "threshold": artifact["threshold"],
        "algorithm": artifact["algorithm"],
    }
