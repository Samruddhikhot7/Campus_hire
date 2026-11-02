"""The fixed similarity threshold (CLAUDE.md rule 11). A project-owner policy value, the same for
every posting, not validated against human fit ratings. It is a constant on purpose: no setting,
environment variable or admin screen can change it.

Decisions compare the raw 0-to-1 score with SIMILARITY_THRESHOLD. score_100 is for display only;
it rounds down the exact decimal value of the score, so a shown 25 always means passed and a
score of 0.29 shows 29 (not 28 from 0.29 * 100 = 28.999...).
"""

import math
from decimal import Decimal

SIMILARITY_THRESHOLD = 0.25
THRESHOLD_POLICY = "fixed_0.25"  # analyses.threshold_policy for analyses gated by it
THRESHOLD_SOURCE = "fixed policy (2026-11-02), not validated"


def passes(score: float | None) -> bool:
    """Whether a similarity score reaches the threshold. A missing score never does."""
    return score is not None and score >= SIMILARITY_THRESHOLD


def score_100(score: float | None) -> int | None:
    """The score shown out of 100: floor(100 x score) on the score's shortest decimal form,
    clamped to 0..100. Never used to decide anything."""
    if score is None or not math.isfinite(score):
        return None
    shown = math.floor(Decimal(repr(score)) * 100)
    return max(0, min(100, shown))
