"""Field confidence = reliability of the match type x reliability of the section.

These scores are priors, not measurements. They are re-set once the parser has been measured
on the annotated real sample (`make parse-eval`); the flag threshold is configurable for the
same reason (PARSE_CONFIDENCE_THRESHOLD).
"""

import os
from dataclasses import dataclass
from typing import Any

MATCH_RELIABILITY: dict[str, float] = {
    "student": 1.0,  # entered or confirmed by the student
    "regex": 0.95,  # dates, links
    "labelled": 0.9,  # value after an explicit label ("Tech Stack: ...")
    "dictionary": 0.9,  # degree names, institution keywords, known providers
    "ner": 0.7,  # spaCy organisation entity
    "layout": 0.7,  # e.g. the first line of a project block is its title
    "positional": 0.55,  # what is left of a line after the other fields are taken out
    "stated": 1.0,  # academic value as stated on the résumé; scaled by the parser's own confidence
}

DEFAULT_THRESHOLD = 0.6


def threshold_from_env() -> float:
    return float(os.environ.get("PARSE_CONFIDENCE_THRESHOLD", DEFAULT_THRESHOLD))


@dataclass(frozen=True)
class Field:
    value: Any
    match_type: str
    confidence: float
    flagged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "match_type": self.match_type,
            "confidence": self.confidence,
            "flagged": self.flagged,
        }


def score(value: Any, match_type: str, section_reliability: float, threshold: float) -> Field:
    confidence = round(MATCH_RELIABILITY[match_type] * section_reliability, 3)
    return Field(value, match_type, confidence, confidence < threshold)
