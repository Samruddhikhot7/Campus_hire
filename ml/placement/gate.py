"""The label-volume data gate (CLAUDE.md rule 6). Standard library only: the api uses it too.

Passed only when all three hold, with thresholds from configs/placement.yaml:
  positives overall >= min_positives_overall                    (default 150)
  positives in the time hold-out (latest batch) >= min_positives_holdout   (default 30)
  training positives / candidate predictors >= min_positives_per_predictor (default 10)

On failure the result names exactly how many more positive applications are needed: per
criterion, and the smallest total that satisfies all three (hold-out and training positives
are disjoint, and together they are the overall count).
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any

PASSED, FAILED = "passed", "failed"


@dataclass(frozen=True)
class GateResult:
    status: str
    positives_overall: int
    positives_holdout: int
    positives_training: int
    n_predictors: int
    thresholds: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    more_positives_needed: int = 0
    needed_by_criterion: dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == PASSED

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def message(self) -> str:
        if self.passed:
            return (
                f"data gate passed: {self.positives_overall} positives, "
                f"{self.positives_holdout} in the hold-out, "
                f"{self.positives_training / max(self.n_predictors, 1):.1f} per predictor"
            )
        return (
            f"data gate not passed: {self.more_positives_needed} more positive applications "
            "are needed. " + " ".join(self.reasons)
        )


def evaluate(
    positives_holdout: int,
    positives_training: int,
    n_predictors: int,
    thresholds: dict[str, Any],
) -> GateResult:
    min_overall = thresholds["min_positives_overall"]
    min_holdout = thresholds["min_positives_holdout"]
    per_predictor = thresholds["min_positives_per_predictor"]
    overall = positives_holdout + positives_training
    need_training = math.ceil(per_predictor * n_predictors)

    short_overall = max(0, math.ceil(min_overall) - overall)
    short_holdout = max(0, math.ceil(min_holdout) - positives_holdout)
    short_training = max(0, need_training - positives_training)
    reasons = []
    if short_overall:
        reasons.append(
            f"Overall: {overall} positives, {min_overall} required ({short_overall} more)."
        )
    if short_holdout:
        reasons.append(
            f"Hold-out batch: {positives_holdout} positives, {min_holdout} required "
            f"({short_holdout} more)."
        )
    if short_training:
        reasons.append(
            f"Per predictor: {positives_training} training positives for {n_predictors} "
            f"predictors, {need_training} required at {per_predictor} per predictor "
            f"({short_training} more)."
        )
    more = max(short_overall, short_holdout + short_training)
    return GateResult(
        status=FAILED if reasons else PASSED,
        positives_overall=overall,
        positives_holdout=positives_holdout,
        positives_training=positives_training,
        n_predictors=n_predictors,
        thresholds={
            "min_positives_overall": min_overall,
            "min_positives_holdout": min_holdout,
            "min_positives_per_predictor": per_predictor,
        },
        reasons=reasons,
        more_positives_needed=more,
        needed_by_criterion={
            "overall": short_overall,
            "holdout": short_holdout,
            "per_predictor": short_training,
        },
    )
