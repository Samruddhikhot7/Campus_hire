"""Masking of model_text: name, e-mail, phone, college and school names, city and state.
Standard library only (the api builds model_text for real résumés with it).

Known values (structured fields, or the education profile items in real mode) are masked
first; then the header and education lines are searched for institution segments (a segment
naming a college, institute, university, school ... that is not a qualification label such as
"Higher Secondary Education") and the city segment that follows them, and every occurrence of
those strings anywhere in the text is masked. Education lines stay, with their marks.
"""

import re
from collections.abc import Iterable, Sequence

from ml.parsing.pii import detect_names, mask_contacts

MASKS = ("[NAME]", "[EMAIL]", "[PHONE]", "[COLLEGE]", "[SCHOOL]", "[CITY]", "[LOCATION]")
INDIAN_STATES = (
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
    "Delhi",
)
_STATES_RE = re.compile(r"\b(" + "|".join(map(re.escape, INDIAN_STATES)) + r")\b")
_INSTITUTION_RE = re.compile(
    r"\b(college|institute|institution|university|school|vidyalaya|vidyapeeth|vidyapith|"
    r"mahavidyalaya|academy|polytechnic|mandir|iit|nit|iiit)\b",
    re.IGNORECASE,
)
_SCHOOL_RE = re.compile(r"\b(school|vidyalaya|mandir|junior college|high school)\b", re.IGNORECASE)
# Qualification labels that contain institution words but are not institutions.
_QUALIFICATION_RE = re.compile(
    r"^(?:(?:higher|senior)\s+)?secondary(?:\s+school)?(?:\s+(?:education|certificate))?$"
    r"|^(?:ssc|hsc|class\s+(?:x|xii|10|12)(?:th)?)$",
    re.IGNORECASE,
)
_EDUCATION_LINE_RE = re.compile(
    r"\b(b\.?\s?tech|b\.?\s?e\b|bachelor|m\.?\s?tech|diploma|hsc|ssc|secondary|cgpa|gpa|"
    r"percentile|percentage|junior college|school)\b|\d{1,3}(?:\.\d+)?\s*%",
    re.IGNORECASE,
)
_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:[,;|()]|\s[—–-]\s|:\s)\s*")
_CITY_SEGMENT_RE = re.compile(r"^[A-Z][a-z]+(?:\s[A-Z][a-z]+){0,2}\.?$")
_LOCATION_LINE_RE = re.compile(
    r"^(\s*(?:location|address|city)\s*[:\-]\s*).+$", re.IGNORECASE | re.M
)
_HEADINGS_RE = re.compile(
    r"^\s*(summary|profile|objective|education|academic|skills|technical skills|projects|"
    r"key projects|experience|internships?|certifications?|achievements?|coursework|"
    r"positions?|activities|languages|interests)\b",
    re.IGNORECASE,
)


def _segments(line: str) -> list[str]:
    return [s.strip(" .") for s in _SEGMENT_SPLIT_RE.split(line) if s.strip(" .")]


def _header_lines(lines: Sequence[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if _HEADINGS_RE.match(line) or (out and not line.strip()):
            break
        out.append(line)
    return out


def find_identifying(text: str) -> tuple[set[str], set[str], set[str]]:
    """(colleges, schools, cities) named in the header and education lines."""
    lines = text.splitlines()
    candidates = _header_lines(lines) + [ln for ln in lines if _EDUCATION_LINE_RE.search(ln)]
    colleges: set[str] = set()
    schools: set[str] = set()
    cities: set[str] = set()
    for line in candidates:
        segments = _segments(line)
        for i, seg in enumerate(segments):
            if _INSTITUTION_RE.search(seg) and not _QUALIFICATION_RE.match(seg):
                (schools if _SCHOOL_RE.search(seg) else colleges).add(seg)
                following = segments[i + 1] if i + 1 < len(segments) else ""
                if _CITY_SEGMENT_RE.match(following) and not _STATES_RE.fullmatch(following):
                    cities.add(following.rstrip("."))
            elif i + 1 < len(segments) and _STATES_RE.fullmatch(segments[i + 1]):
                if _CITY_SEGMENT_RE.match(seg):
                    cities.add(seg.rstrip("."))
    return colleges, schools, cities


def _replace_all(text: str, values: Iterable[str], mask: str) -> str:
    for value in sorted(set(values), key=len, reverse=True):
        if len(value) >= 3:
            text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", mask, text)
    return text


def mask_model_text(
    text: str,
    *,
    names: Iterable[str] = (),
    colleges: Iterable[str] = (),
    schools: Iterable[str] = (),
    cities: Iterable[str] = (),
) -> str:
    """Mask name, e-mail, phone, college, school, city and state. Known values (from structured
    fields, or the education profile items in real mode) are masked first; the text itself is
    then searched for more. Education lines stay, with their marks."""
    text = mask_contacts(text)
    found_c, found_s, found_city = find_identifying(text)
    lines = text.splitlines()
    name_parts: set[str] = set(names) | set(detect_names(lines))
    tokens = {t for n in name_parts for t in n.split() if len(t) >= 3 and t[0].isupper()}
    text = _replace_all(text, name_parts, "[NAME]")
    text = _replace_all(text, tokens, "[NAME]")
    text = _replace_all(text, set(colleges) | found_c, "[COLLEGE]")
    text = _replace_all(text, set(schools) | found_s, "[SCHOOL]")
    text = _LOCATION_LINE_RE.sub(lambda m: m.group(1) + "[LOCATION]", text)
    text = _replace_all(text, set(cities) | found_city, "[CITY]")
    return _STATES_RE.sub("[LOCATION]", text)
