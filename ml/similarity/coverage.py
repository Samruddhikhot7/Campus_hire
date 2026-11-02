"""Skill coverage C(R, J) = sum of w over skills in both / sum of w over the posting's skills.

docs/architecture.md, Résumé-job-description similarity: the primary, explainable signal.
The matched and missing lists drive the student view and the skill recommendations.
"""

from dataclasses import dataclass, field

REQUIREMENT_TYPES = ("mandatory", "preferred")


@dataclass(frozen=True)
class PostingSkill:
    canonical_name: str
    weight: float
    requirement_type: str = "mandatory"

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError(f"{self.canonical_name}: weight must be non-negative")
        if self.requirement_type not in REQUIREMENT_TYPES:
            raise ValueError(f"{self.canonical_name}: unknown requirement {self.requirement_type}")


@dataclass(frozen=True)
class CoverageResult:
    score: float | None  # None when the posting has no skills (or all weights are 0)
    matched: list[dict[str, object]] = field(default_factory=list)
    missing: list[dict[str, object]] = field(default_factory=list)
    mandatory_missing: int = 0


def coverage(resume_skills: set[str], posting_skills: list[PostingSkill]) -> CoverageResult:
    total = sum(s.weight for s in posting_skills)
    matched = [s for s in posting_skills if s.canonical_name in resume_skills]
    missing = [s for s in posting_skills if s.canonical_name not in resume_skills]

    def rows(items: list[PostingSkill]) -> list[dict[str, object]]:
        ordered = sorted(items, key=lambda s: (s.requirement_type != "mandatory", -s.weight))
        return [
            {"skill": s.canonical_name, "weight": s.weight, "requirement_type": s.requirement_type}
            for s in ordered
        ]

    return CoverageResult(
        score=sum(s.weight for s in matched) / total if total > 0 else None,
        matched=rows(matched),
        missing=rows(missing),
        mandatory_missing=sum(s.requirement_type == "mandatory" for s in missing),
    )
