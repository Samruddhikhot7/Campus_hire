"""A study record for a real résumé (serving), built from the parsed résumé only.

Standard library only (the api builds it). The shape is the loader's record
(ml/data/synthetic_ubs.py): model_text, numeric, categorical, skills.
  * model_text: the stored masked text, with the education items' institution names, city
    and state masked as well (ml/data/masking.py).
  * academics: the education profile items' values, as stated on the résumé (unverified).
  * counts: profile items and taxonomy skills. The synthetic generator's fields with no
    résumé-parsed equivalent (max problems solved, rating, positions, coursework) are left
    missing, so the model's training-set imputer fills them; this is an approximation and is
    stated with every prediction.
"""

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any

from ml.data.masking import mask_model_text
from ml.parsing.academics import field_value, from_profile_items
from ml.placement.features import CODING_EVIDENCE, internship_months

CATEGORY_COUNTS = {
    "n_programming_languages": {"programming_language", "hardware_description_language"},
    "n_frameworks_libraries": {"framework", "library", "stack", "runtime"},
    "n_databases": {"database"},
    "n_tools_platforms": {"tool", "platform", "cloud", "operating_system"},
    "n_technical_concepts": {"concept", "cs_fundamentals", "ai_ml", "practice", "embedded", "web"},
    "n_soft_skills": {"soft_skill"},
}
NOT_PARSED = ("max_problems_solved", "max_rating", "n_positions_of_responsibility", "n_coursework")


def build(
    text_masked: str,
    items: Sequence[Mapping[str, Any]],
    skills: Iterable[tuple[str, str]],
    snapshot: date,
) -> dict[str, Any]:
    """`skills` are (canonical name, taxonomy category) pairs found in the résumé."""
    skills = list(skills)
    stated = from_profile_items([dict(i) for i in items])
    institutions = [
        str(v)
        for i in items
        if i.get("item_type") == "education"
        if (v := field_value(i.get("data") or {}, "institution"))
    ]
    by_type: dict[str, int] = {}
    technologies = 0
    for item in items:
        t = str(item.get("item_type"))
        by_type[t] = by_type.get(t, 0) + 1
        if t == "project":
            techs = field_value(item.get("data") or {}, "technologies") or []
            technologies += len(techs) if isinstance(techs, list) else 0
    counts = {
        name: float(sum(1 for _, c in skills if c in cats))
        for name, cats in CATEGORY_COUNTS.items()
    }
    platforms = {m.lower() for m in CODING_EVIDENCE.findall(text_masked or "")}
    numeric: dict[str, Any] = {
        "cgpa": stated.get("cgpa"),
        "tenth_percentage": stated.get("tenth_percentage"),
        "twelfth_percentage": stated.get("twelfth_percentage"),
        "entrance_percentile": stated.get("entrance_percentile"),
        "has_entrance_exam": 1 if stated.get("entrance_percentile") is not None else 0,
        "n_skills_technical": float(sum(1 for _, c in skills if c != "soft_skill")),
        **counts,
        "n_projects": float(by_type.get("project", 0)),
        "n_project_technologies": float(technologies),
        "n_internships": float(by_type.get("internship", 0)),
        "internship_months_total": internship_months([dict(i) for i in items], snapshot),
        "n_certifications": float(by_type.get("certification", 0)),
        "n_achievements": float(by_type.get("achievement", 0)),
        "n_coding_profiles": float(len(platforms)),
        "has_coding_rating": 0,
        **dict.fromkeys(NOT_PARSED),
    }
    year = stated.get("graduation_year")
    return {
        "model_text": mask_model_text(text_masked or "", colleges=institutions),
        "numeric": numeric,
        "categorical": {
            "branch": stated.get("branch"),
            "graduation_year": str(year) if year is not None else None,
        },
        "skills": [name for name, _ in skills],
        "academics_stated": any(
            stated.get(n) is not None
            for n in (
                "cgpa",
                "tenth_percentage",
                "twelfth_percentage",
                "entrance_percentile",
                "branch",
                "graduation_year",
            )
        ),
    }
