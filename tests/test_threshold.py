"""The fixed similarity threshold (CLAUDE.md rule 11): decided on the raw score, shown rounded
down, and not configurable."""

import math
import random

import pytest

from app.core import threshold
from app.core.config import Settings
from app.core.threshold import SIMILARITY_THRESHOLD, passes, score_100


def test_the_threshold_is_fixed_at_a_quarter() -> None:
    assert SIMILARITY_THRESHOLD == 0.25
    assert threshold.THRESHOLD_POLICY == "fixed_0.25"
    assert "not validated" in threshold.THRESHOLD_SOURCE


@pytest.mark.parametrize(
    ("score", "passed", "shown"),
    [
        (None, False, None),
        (0.0, False, 0),
        (0.2499, False, 24),
        (0.24999999999999997, False, 24),  # the float just below 0.25
        (0.25, True, 25),
        (0.2501, True, 25),
        (0.29, True, 29),  # 0.29 * 100 is 28.999...: still shown as 29
        (0.57, True, 57),
        (1.0, True, 100),
    ],
)
def test_decision_on_the_raw_score_display_rounded_down(
    score: float | None, passed: bool, shown: int | None
) -> None:
    assert passes(score) is passed
    assert score_100(score) == shown


def test_a_shown_25_or_more_always_means_passed() -> None:
    rng = random.Random(20261102)  # noqa: S311 - test sampling, not cryptography
    samples = [rng.random() for _ in range(20_000)]
    below = above = 0.25
    for _ in range(50):  # the 50 floats on each side of the threshold
        below, above = math.nextafter(below, 0.0), math.nextafter(above, 1.0)
        samples += [below, above]
    for score in samples:
        shown = score_100(score)
        assert shown is not None
        assert (shown >= 25) is passes(score), score


def test_display_is_clamped_and_ignores_non_numbers() -> None:
    assert score_100(1.2) == 100
    assert score_100(-0.1) == 0
    assert score_100(float("nan")) is None


def test_no_setting_can_change_it() -> None:
    fields = Settings.model_fields
    assert not [name for name in fields if "threshold" in name]
    # An old environment variable is ignored, not applied.
    settings = Settings(_env_file=None, similarity_default_threshold=0.9)  # type: ignore[call-arg]
    assert not hasattr(settings, "similarity_default_threshold")
