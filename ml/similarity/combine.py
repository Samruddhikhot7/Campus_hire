"""Combined score: non-negative weights over the three signals, summing to 1, read from config.

  SIMILARITY_WEIGHTS_FILE   JSON written by `make similarity-validate` when it fitted weights:
                            {"weights": {...}, "validated": true, "report": "..."}
  SIMILARITY_WEIGHTS        inline JSON {"coverage": .., "lexical": .., "semantic": ..};
                            never validated
  neither                   equal average, flagged "unvalidated"

A signal that is unavailable for a pair (posting without skills, no TF-IDF artifact, résumé
without the compared sections) is left out and the remaining weights are rescaled; the
response lists which signals were used.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

SIGNALS = ("coverage", "lexical", "semantic")
SUM_TOLERANCE = 1e-6


class WeightsError(ValueError):
    pass


@dataclass(frozen=True)
class Weights:
    values: dict[str, float]
    validated: bool
    source: str

    def __post_init__(self) -> None:
        if set(self.values) != set(SIGNALS):
            raise WeightsError(f"weights must name exactly {', '.join(SIGNALS)}")
        if any(w < 0 for w in self.values.values()):
            raise WeightsError("weights must be non-negative")
        if abs(sum(self.values.values()) - 1) > SUM_TOLERANCE:
            raise WeightsError("weights must sum to 1")

    @property
    def version(self) -> str:
        parts = ",".join(f"{k}={self.values[k]:.4f}" for k in SIGNALS)
        return f"{'validated' if self.validated else 'unvalidated'}:{parts}"


EQUAL = Weights({s: 1 / len(SIGNALS) for s in SIGNALS}, validated=False, source="default-equal")


def weights_from_env() -> Weights:
    path = os.environ.get("SIMILARITY_WEIGHTS_FILE")
    if path:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return Weights(
            {k: float(v) for k, v in payload["weights"].items()},
            validated=bool(payload.get("validated")),
            source=f"file:{Path(path).name}",
        )
    inline = os.environ.get("SIMILARITY_WEIGHTS")
    if inline:
        return Weights(
            {k: float(v) for k, v in json.loads(inline).items()}, validated=False, source="env"
        )
    return EQUAL


def combine(
    scores: dict[str, float | None], weights: Weights
) -> tuple[float | None, dict[str, float]]:
    """Weighted sum over available signals; returns the score and the weights actually used."""
    available = {k: v for k, v in scores.items() if v is not None and k in weights.values}
    total = sum(weights.values[k] for k in available)
    if not available or total <= 0:
        return None, {}
    used = {k: weights.values[k] / total for k in available}
    return sum(used[k] * min(max(v, 0.0), 1.0) for k, v in available.items()), used
