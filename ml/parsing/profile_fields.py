"""Profile item types and the fields each may hold. Standard library only (the API imports it).

Education items hold the résumé's academic values as stated on the résumé (unverified): CGPA on a
10-point scale (with the original text in cgpa_original), 10th and 12th percentages, entrance
percentile, branch and graduation year. The parser fills them; the student may edit them.
"""

import re

ITEM_TYPES = ("education", "project", "internship", "certification", "achievement")

ALLOWED_FIELDS: dict[str, frozenset[str]] = {
    "education": frozenset(
        {
            "institution",
            "degree",
            "field_of_study",
            "start",
            "end",
            "cgpa",
            "cgpa_original",
            "tenth_percentage",
            "tenth_percentage_original",
            "twelfth_percentage",
            "twelfth_percentage_original",
            "entrance_percentile",
            "entrance_percentile_original",
            "branch",
            "branch_original",
            "graduation_year",
            "graduation_year_original",
        }
    ),
    "project": frozenset({"title", "technologies", "description", "links", "start", "end"}),
    "internship": frozenset({"organisation", "role", "description", "links", "start", "end"}),
    "certification": frozenset({"title", "issuer", "links", "start", "end"}),
    "achievement": frozenset({"description", "date", "links"}),
}

LIST_FIELDS = frozenset({"technologies", "links"})
DATE_FIELDS = frozenset({"start", "end", "date"})
DATE_VALUE_RE = re.compile(r"^(?:(?:19|20)\d{2}(?:-(?:0[1-9]|1[0-2]))?|present)$")
MAX_TEXT_LENGTH = 2000
MAX_LIST_ITEMS = 50
# Academic numbers as stated on the résumé: (minimum, maximum); CGPA is on a 10-point scale.
NUMERIC_FIELDS: dict[str, tuple[float, float]] = {
    "cgpa": (0, 10),
    "tenth_percentage": (0, 100),
    "twelfth_percentage": (0, 100),
    "entrance_percentile": (0, 100),
    "graduation_year": (1980, 2100),
}


def validate_field_value(name: str, value: object) -> str | None:
    """Return an error message, or None if `value` is acceptable for field `name`."""
    if name in NUMERIC_FIELDS:
        low, high = NUMERIC_FIELDS[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not low <= value <= high
        ):
            return f"{name} must be a number from {low} to {high}"
        return None
    if name in LIST_FIELDS:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            return f"{name} must be a list of strings"
        if len(value) > MAX_LIST_ITEMS or any(len(v) > MAX_TEXT_LENGTH for v in value):
            return f"{name} is too long"
        return None
    if not isinstance(value, str):
        return f"{name} must be a string"
    if len(value) > MAX_TEXT_LENGTH:
        return f"{name} is too long"
    if name in DATE_FIELDS and not DATE_VALUE_RE.match(value):
        return f"{name} must be YYYY, YYYY-MM or 'present'"
    return None
