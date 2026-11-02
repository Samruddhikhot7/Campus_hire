"""The readiness score: served while the data gate is not passed. Not a prediction.

Standard library only (the api computes it). Two parts:
  1. Hard eligibility rules from the posting (min_cgpa, branches, graduation_years), checked
     against the academic values as stated on the résumé (unverified). A rule applies only when
     both the posting and the résumé state a value; otherwise it is "cannot check", never
     assumed. No other academic source is used.
  2. score = 100 x (w_cov x skill coverage + w_mand x share of mandatory skills evidenced),
     with the fixed weights below, published in docs/placement.md and in every response.
"""

from collections.abc import Iterable, Mapping
from typing import Any

from ml.similarity.coverage import PostingSkill, coverage

LABEL = "indicative, not a prediction"
VERSION = "readiness-1"
READINESS_WEIGHTS = {"skill_coverage": 0.7, "mandatory_skill_share": 0.3}
ELIGIBLE, NOT_ELIGIBLE, CANNOT_CHECK = "eligible", "not_eligible", "cannot_check"
ACADEMICS_LABEL = "as stated on your résumé (unverified)"


def eligibility(
    rules: Mapping[str, Any], academics: Mapping[str, Any] | None
) -> tuple[str, list[str]]:
    """Check the posting's rules against the résumé's stated academics (unverified). A rule the
    résumé gives no value for cannot be checked."""
    if not rules:
        return ELIGIBLE, ["the posting states no eligibility rules"]
    stated = academics or {}
    reasons: list[str] = []
    cannot: list[str] = []
    if (cut := rules.get("min_cgpa")) is not None:
        cgpa = stated.get("cgpa")
        if cgpa is None:
            cannot.append("CGPA cut-off: cannot check (the résumé states no CGPA)")
        elif cgpa < cut:
            reasons.append(f"CGPA {cgpa} ({ACADEMICS_LABEL}) is below the cut-off {cut}")
    if branches := rules.get("branches"):
        branch = stated.get("branch")
        if branch is None:
            cannot.append("branch: cannot check (the résumé states no branch)")
        elif str(branch).casefold() not in {b.casefold() for b in branches}:
            reasons.append(
                f"branch {branch} ({ACADEMICS_LABEL}) is not among {', '.join(branches)}"
            )
    if years := rules.get("graduation_years"):
        year = stated.get("graduation_year")
        if year is None:
            cannot.append("graduation year: cannot check (the résumé states none)")
        elif int(year) not in years:
            reasons.append(
                f"graduation year {year} ({ACADEMICS_LABEL}) is not among "
                f"{', '.join(map(str, years))}"
            )
    if reasons:
        return NOT_ELIGIBLE, reasons + cannot
    if cannot:
        return CANNOT_CHECK, cannot
    return ELIGIBLE, [f"meets every stated rule ({ACADEMICS_LABEL})"]


def readiness(
    rules: Mapping[str, Any],
    academics: Mapping[str, Any] | None,
    resume_skills: Iterable[str],
    posting_skills: Iterable[PostingSkill],
    taxonomy_version: str | None,
    weights: Mapping[str, float] = READINESS_WEIGHTS,
    version: str = VERSION,
) -> dict[str, Any]:
    skills = list(posting_skills)
    cov = coverage(set(resume_skills), skills)
    mandatory = [s for s in skills if s.requirement_type == "mandatory"]
    mandatory_share = (
        (len(mandatory) - cov.mandatory_missing) / len(mandatory) if mandatory else None
    )
    parts = {"skill_coverage": cov.score, "mandatory_skill_share": mandatory_share}
    used = {k: w for k, w in weights.items() if parts.get(k) is not None}
    total = sum(used.values())
    score = (
        round(100 * sum(w * float(parts[k] or 0.0) for k, w in used.items()) / total, 1)
        if total > 0
        else None
    )
    status, reasons = eligibility(rules, academics)
    weights_text = ",".join(f"{k}={v}" for k, v in sorted(weights.items()))
    return {
        "kind": "readiness",
        "label": LABEL,
        "model_version": f"{version}:{weights_text}|{taxonomy_version or 'no-taxonomy'}",
        "data_provenance": "not_applicable",  # fixed published weights, nothing learned
        "score": score,
        "eligibility": status,
        "eligibility_reasons": reasons,
        "academics": dict(academics or {}),
        "academics_source": ACADEMICS_LABEL,
        "components": parts,
        "weights": dict(weights),
        "matched": cov.matched,
        "missing": cov.missing,
    }
