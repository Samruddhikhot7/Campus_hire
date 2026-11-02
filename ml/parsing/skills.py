"""Skill matching interface. The taxonomy-backed matcher is supplied later (module M2)."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SkillMatch:
    canonical_name: str
    surface: str  # the text as written in the résumé
    evidence: str  # the sentence it was found in (masked text)
    match_type: str  # exact, alias, fuzzy
    confidence: float


class SkillMatcher(Protocol):
    def match(self, text: str, section_type: str) -> list[SkillMatch]: ...


class StubSkillMatcher:
    """Returns no skills until the taxonomy exists. Never guesses."""

    version = "stub-0"

    def match(self, text: str, section_type: str) -> list[SkillMatch]:
        return []
