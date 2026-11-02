"""Academic data as stated on the résumé (unverified). Standard library only (the api uses it).

The only academic source in the system is the student's own résumé: nothing is read from a
college record, the students table, a form or a file, and nothing is inferred. Every value keeps
the text it came from and a confidence flag, and the student can edit it.

CGPA is converted to a 10-point scale:
  "8.55 / 10", "CGPA 8.55" (a value above 4 cannot be out of 4)      -> 8.55
  "3.6 / 4", "3.6 out of 4.0", "GPA 3.6/4"                          -> 3.6 x 2.5 = 9.0
  "82%", "82 percent", "Percentage: 82" on the degree line          -> 82 / 10   = 8.2
  a bare value of 4 or less with no scale ("GPA 3.4")               -> missing (ambiguous)
10th and 12th marks are kept only as percentages; a 10th CGPA (e.g. CBSE) has no single
official conversion, so it is left missing. Entrance-exam percentiles are kept as stated.
"""

import re
from dataclasses import dataclass
from typing import Any

LABEL = "as stated on your résumé (unverified)"
FIELDS = (
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "entrance_percentile",
    "branch",
    "graduation_year",
)

_NUM = r"(\d{1,3}(?:\.\d{1,2})?)"
_CGPA_LABEL = (
    r"(?:c\.?\s?g\.?\s?p\.?\s?a|s\.?g\.?p\.?a|c\.?p\.?i|g\.?p\.?a|grade\s+point(?:\s+average)?)"
)
CGPA_SCALED_RE = re.compile(rf"{_NUM}\s*(?:/|out\s+of)\s*(10|4)(?:\.0+)?\b", re.IGNORECASE)
CGPA_LABELLED_RE = re.compile(rf"\b{_CGPA_LABEL}\b\s*(?:[:\-–]|of|is)?\s*{_NUM}", re.IGNORECASE)
PERCENT_RE = re.compile(
    rf"(?:\b(?:percentage|percent|marks|aggregate|score)\b\s*(?:[:\-–]|of)?\s*{_NUM}\s*%?)"
    rf"|(?:{_NUM}\s*(?:%|\bpercent\b))",
    re.IGNORECASE,
)
ENTRANCE_RE = re.compile(
    r"\b(mht[\s-]?cet|jee(?:\s+main|\s+advanced)?|gate|cet|bitsat|comedk|wbjee|kcet|ap\s?eamcet|"
    r"ts\s?eamcet|eamcet|neet)\b[^.\n]{0,40}?(\d{1,2}(?:\.\d{1,4})?|100(?:\.0+)?)\s*(?:%ile|percentile)"
    r"|(\d{1,2}(?:\.\d{1,4})?|100(?:\.0+)?)\s*(?:%ile|percentile)[^.\n]{0,40}?"
    r"\b(mht[\s-]?cet|jee(?:\s+main|\s+advanced)?|gate|cet|bitsat|comedk|wbjee|kcet|eamcet|neet)\b",
    re.IGNORECASE,
)
TENTH_RE = re.compile(
    r"\b(ssc|s\.s\.c|10th|x\b|class\s+(?:10|x)\b|secondary\s+school|matric|sslc|cbse\s+10)",
    re.IGNORECASE,
)
TWELFTH_RE = re.compile(
    r"\b(hsc|h\.s\.c|12th|xii\b|class\s+(?:12|xii)\b|higher\s+secondary|intermediate|junior\s+college|"
    r"pre[\s-]?university|puc|diploma)",
    re.IGNORECASE,
)
DEGREE_HINT_RE = re.compile(
    r"\b(b\.?\s?tech|b\.?\s?e\b|bachelor|m\.?\s?tech|m\.?\s?e\b|master|b\.?\s?sc|bca|mca|degree|engineering)",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(19[89]\d|20\d{2})\b")
BRANCHES = (
    (
        "Computer Science and Engineering",
        r"computer\s+science(?:\s+(?:and|&)\s+engineering)?|\bcse\b",
    ),
    ("Information Technology", r"information\s+technology|\bit\b(?=\s|,|\)|$)"),
    (
        "Electronics and Telecommunication Engineering",
        r"electronics\s+(?:and|&)\s+tele\s?communication|\be\s?&\s?tc\b|\bentc\b",
    ),
    ("Electronics and Computer Engineering", r"electronics\s+(?:and|&)\s+computer"),
    ("Electronics Engineering", r"electronics(?:\s+engineering)?"),
    ("Computer Engineering", r"computer\s+engineering|\bcomp\b"),
    (
        "Artificial Intelligence and Data Science",
        r"artificial\s+intelligence|data\s+science|\bai\s?&\s?ds\b",
    ),
    ("Mechanical Engineering", r"mechanical"),
    ("Electrical Engineering", r"electrical"),
    ("Civil Engineering", r"civil"),
)


@dataclass(frozen=True)
class Stated:
    """One academic value as stated on the résumé."""

    value: Any
    original: str
    confidence: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "value": self.value,
            "original": self.original,
            "confidence": self.confidence,
            "source": LABEL,
        }
        if self.note:
            out["note"] = self.note
        return out


def parse_cgpa(text: str) -> Stated | None:
    """CGPA on a 10-point scale, from a degree line. None when absent or ambiguous."""
    scaled = CGPA_SCALED_RE.search(text)
    if scaled:
        value, scale = float(scaled.group(1)), int(scaled.group(2))
        if value > scale:
            return None  # "11/10": not a valid value on its stated scale
        converted = round(value * (10 / scale), 2)
        note = "" if scale == 10 else f"converted from {value} out of {scale}"
        return Stated(converted, scaled.group(0).strip(), 0.95, note)
    labelled = CGPA_LABELLED_RE.search(text)
    if labelled:
        value = float(labelled.group(1))
        if 4 < value <= 10:
            return Stated(round(value, 2), labelled.group(0).strip(), 0.9)
        if 10 < value <= 100:
            return Stated(
                round(value / 10, 2),
                labelled.group(0).strip(),
                0.6,
                f"read as a percentage ({value}); divided by 10",
            )
        return None  # 4 or less without a scale: out of 4 or of 10? ambiguous
    percent = PERCENT_RE.search(text)
    if percent:
        value = float(percent.group(1) or percent.group(2))
        if 30 <= value <= 100:
            return Stated(
                round(value / 10, 2),
                percent.group(0).strip(),
                0.7,
                f"converted from {value}%: divided by 10",
            )
    return None


def parse_percentage(text: str) -> Stated | None:
    percent = PERCENT_RE.search(text)
    if not percent:
        return None
    value = float(percent.group(1) or percent.group(2))
    if not 30 <= value <= 100:
        return None
    return Stated(round(value, 2), percent.group(0).strip(), 0.9)


def parse_entrance(text: str) -> Stated | None:
    match = ENTRANCE_RE.search(text)
    if not match:
        return None
    raw = match.group(2) or match.group(3)
    value = float(raw)
    if not 0 <= value <= 100:
        return None
    exam = (match.group(1) or match.group(4) or "").upper()
    return Stated(round(value, 2), match.group(0).strip(), 0.85, exam)


def parse_branch(text: str) -> Stated | None:
    for name, pattern in BRANCHES:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return Stated(name, match.group(0), 0.8)
    return None


def parse_graduation_year(text: str) -> Stated | None:
    years = [int(y) for y in YEAR_RE.findall(text)]
    if not years:
        return None
    return Stated(max(years), str(max(years)), 0.7, "latest year on the degree line")


def classify_line(text: str) -> str | None:
    """'degree', 'twelfth' or 'tenth' for an education line, else None."""
    if TWELFTH_RE.search(text):
        return "twelfth"
    if TENTH_RE.search(text):
        return "tenth"
    if DEGREE_HINT_RE.search(text):
        return "degree"
    return None


def from_education_text(text: str) -> dict[str, Stated]:
    """Academic values found in one education entry's text."""
    kind = classify_line(text)
    out: dict[str, Stated] = {}
    if kind == "degree":
        for name, parser in (
            ("cgpa", parse_cgpa),
            ("branch", parse_branch),
            ("graduation_year", parse_graduation_year),
        ):
            found = parser(text)
            if found:
                out[name] = found
    elif kind == "twelfth":
        found = parse_percentage(text)
        if found:
            out["twelfth_percentage"] = found
    elif kind == "tenth":
        found = parse_percentage(text)
        if found:
            out["tenth_percentage"] = found
    entrance = parse_entrance(text)
    if entrance:
        out["entrance_percentile"] = entrance
    return out


def field_value(data: dict[str, Any], name: str) -> Any:
    """A field's value from a stored profile item (`{"fields": {name: {"value": ...}}}`)."""
    entry = (data.get("fields") or {}).get(name)
    if isinstance(entry, dict):
        return entry.get("value")
    return entry if entry is not None else data.get(name)


def from_profile_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """The résumé's stated academics, merged over its education profile items (values only).

    The student's edits replace the parsed value in the same field, so they win automatically.
    The first education item that states a field is used.
    """
    out: dict[str, Any] = {}
    for item in items:
        if item.get("item_type") != "education":
            continue
        data = item.get("data") or {}
        for name in FIELDS:
            value = field_value(data, name)
            if value not in (None, "") and name not in out:
                out[name] = value
    return out
