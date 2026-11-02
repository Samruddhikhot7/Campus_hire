"""Section segmentation.

1. Heading detection: a line is a heading when it matches the heading dictionary exactly, or
   fuzzily (RapidFuzz) with at least one layout cue (bold, larger font, ALL CAPS, trailing colon,
   DOCX heading style, starts a block). "Skills: Python, SQL" is split into heading and content.
2. Fallback: with fewer than MIN_HEADINGS headings, a rule-based line classifier labels each
   line by keyword evidence and consecutive lines with the same label form a section.

Section confidence is the reliability of how the section was found; field confidence builds on
it (ml/parsing/confidence.py).
"""

import re
import statistics
from dataclasses import dataclass
from enum import StrEnum

from rapidfuzz import fuzz, process

from ml.parsing.document import Line


class SectionType(StrEnum):
    HEADER = "header"  # text before the first heading: name and contact lines
    SUMMARY = "summary"
    EDUCATION = "education"
    SKILLS = "skills"
    PROJECTS = "projects"
    EXPERIENCE = "experience"
    INTERNSHIPS = "internships"
    CERTIFICATIONS = "certifications"
    ACHIEVEMENTS = "achievements"
    OTHER = "other"  # recognised but not parsed: hobbies, languages, declaration, ...


HEADINGS: dict[SectionType, tuple[str, ...]] = {
    SectionType.SUMMARY: (
        "summary",
        "profile",
        "profile summary",
        "professional summary",
        "career objective",
        "objective",
        "about me",
        "career summary",
    ),
    SectionType.EDUCATION: (
        "education",
        "educational qualifications",
        "educational qualification",
        "educational background",
        "academic background",
        "academic qualifications",
        "academic details",
        "academics",
        "qualifications",
        "education details",
    ),
    SectionType.SKILLS: (
        "skills",
        "technical skills",
        "key skills",
        "core skills",
        "skill set",
        "skills and tools",
        "technical proficiency",
        "core competencies",
        "technologies",
        "tools and technologies",
        "programming skills",
    ),
    SectionType.PROJECTS: (
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
        "major projects",
        "project work",
        "project experience",
        "projects undertaken",
    ),
    SectionType.EXPERIENCE: (
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "employment",
        "industrial experience",
    ),
    SectionType.INTERNSHIPS: (
        "internships",
        "internship",
        "internship experience",
        "industrial training",
        "training and internships",
        "internships and training",
    ),
    SectionType.CERTIFICATIONS: (
        "certifications",
        "certification",
        "certificates",
        "courses and certifications",
        "certifications and courses",
        "licenses and certifications",
        "online courses",
        "courses",
    ),
    SectionType.ACHIEVEMENTS: (
        "achievements",
        "awards",
        "awards and achievements",
        "achievements and awards",
        "honors and awards",
        "honours and awards",
        "accomplishments",
        "extra curricular activities",
        "extracurricular activities",
        "co curricular activities",
        "positions of responsibility",
        "hackathons",
    ),
    SectionType.OTHER: (
        "hobbies",
        "interests",
        "hobbies and interests",
        "languages",
        "languages known",
        "personal details",
        "personal information",
        "declaration",
        "references",
        "strengths",
    ),
}

_LOOKUP: dict[str, SectionType] = {v: t for t, variants in HEADINGS.items() for v in variants}
_CHOICES = list(_LOOKUP)

FUZZY_CUTOFF = 88
MAX_HEADING_WORDS = 5
MAX_HEADING_CHARS = 45
MIN_HEADINGS = 2

# Reliability of the method that produced a section.
CONF_EXACT_WITH_CUE = 0.95
CONF_EXACT = 0.85
CONF_FUZZY_WITH_CUE = 0.75
CONF_HEADER = 0.7
CONF_CLASSIFIER = 0.45

_INLINE_HEADING = re.compile(r"^([A-Za-z&/ ]{3,40}?)\s*[:\-–]\s+(\S.*)$")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


@dataclass(frozen=True)
class HeadingMatch:
    section_type: SectionType
    match_type: str  # "exact" or "fuzzy"
    has_layout_cue: bool

    @property
    def confidence(self) -> float:
        if self.match_type == "exact":
            return CONF_EXACT_WITH_CUE if self.has_layout_cue else CONF_EXACT
        return CONF_FUZZY_WITH_CUE


@dataclass
class Section:
    section_type: SectionType
    lines: list[Line]
    confidence: float
    method: str  # exact, fuzzy, classifier, header
    heading: str | None = None


def normalize_heading(text: str) -> str:
    text = text.lower().replace("&", " and ").replace("-", " ")
    return " ".join(_NON_ALNUM.sub(" ", text).split())


def lookup_heading(text: str) -> tuple[SectionType, str] | None:
    key = normalize_heading(text)
    if not key:
        return None
    if key in _LOOKUP:
        return _LOOKUP[key], "exact"
    best = process.extractOne(key, _CHOICES, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF)
    if best is None:
        return None
    return _LOOKUP[best[0]], "fuzzy"


def _layout_cue(line: Line, body_size: float | None) -> bool:
    text = line.text.strip()
    letters = [c for c in text if c.isalpha()]
    return (
        line.bold
        or line.styled_heading
        or (
            body_size is not None
            and line.font_size is not None
            and line.font_size > body_size * 1.1
        )
        or (bool(letters) and all(c.isupper() for c in letters))
        or text.endswith(":")
    )


def match_heading(line: Line, body_size: float | None) -> HeadingMatch | None:
    text = line.text.strip().rstrip(":").strip()
    if len(text) > MAX_HEADING_CHARS or len(text.split()) > MAX_HEADING_WORDS:
        return None
    found = lookup_heading(text)
    if found is None:
        return None
    section_type, match_type = found
    cue = _layout_cue(line, body_size)
    if match_type == "fuzzy" and not cue:
        return None
    return HeadingMatch(section_type, match_type, cue)


# Labels that also appear inside a section ("Technologies: React" in a project block,
# "Languages: Python" in skills); they never start a section inline.
_AMBIGUOUS_INLINE = frozenset(
    {"technologies", "tools and technologies", "languages", "languages known", "courses", "profile"}
)


def _split_inline_heading(line: Line) -> tuple[SectionType, str, str] | None:
    """For "Skills: Python, SQL" return (type, label, content); exact dictionary matches only."""
    match = _INLINE_HEADING.match(line.text)
    if match is None:
        return None
    label = match.group(1).strip()
    if normalize_heading(label) in _AMBIGUOUS_INLINE:
        return None
    found = lookup_heading(label)
    if found is None or found[1] != "exact":
        return None
    return found[0], label, match.group(2)


def body_font_size(lines: list[Line]) -> float | None:
    sizes = [ln.font_size for ln in lines if ln.font_size]
    return statistics.median(sizes) if sizes else None


def segment_by_headings(lines: list[Line]) -> tuple[list[Section], int]:
    body = body_font_size(lines)
    sections = [Section(SectionType.HEADER, [], CONF_HEADER, "header")]
    headings = 0
    for line in lines:
        heading = match_heading(line, body)
        if heading is not None:
            headings += 1
            sections.append(
                Section(heading.section_type, [], heading.confidence, heading.match_type, line.text)
            )
            continue
        inline = _split_inline_heading(line)
        if inline is not None and inline[0] is not sections[-1].section_type:
            section_type, label, content = inline
            headings += 1
            sections.append(
                Section(section_type, [line.with_text(content)], CONF_EXACT, "exact", label)
            )
            continue
        sections[-1].lines.append(line)
    return [s for s in sections if s.lines or s.section_type is not SectionType.HEADER], headings


# ----------------------------------------------------------------------------- fallback

_CLASSIFIER_RULES: list[tuple[SectionType, re.Pattern[str]]] = [
    (
        SectionType.EDUCATION,
        re.compile(
            r"\b(b\.?\s?tech|b\.?e\b|m\.?\s?tech|bachelor|master|diploma|university|college|"
            r"institute|school|vidyalaya|hsc|ssc|cbse|icse|higher secondary|class (x|xii)|"
            r"10th|12th|degree)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SectionType.INTERNSHIPS,
        re.compile(r"\b(intern|internship|trainee|industrial training)\b", re.IGNORECASE),
    ),
    (
        SectionType.CERTIFICATIONS,
        re.compile(
            r"\b(certified|certificate|certification|coursera|udemy|nptel|edx|"
            r"hackerrank certificate|credential)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SectionType.ACHIEVEMENTS,
        re.compile(
            r"\b(won|winner|runner[- ]up|finalist|rank(ed)?|award(ed)?|secured|hackathon|"
            r"medal|scholarship)\b",
            re.IGNORECASE,
        ),
    ),
    (
        SectionType.PROJECTS,
        re.compile(r"\b(project|built|developed|implemented|github\.com)\b", re.IGNORECASE),
    ),
    (
        SectionType.EXPERIENCE,
        re.compile(
            r"\b(worked|employed|engineer at|developer at|company|pvt|ltd)\b", re.IGNORECASE
        ),
    ),
]


def classify_line(text: str) -> SectionType | None:
    for section_type, pattern in _CLASSIFIER_RULES:
        if pattern.search(text):
            return section_type
    # Contact lines (already masked) stay in the header.
    if any(mask in text for mask in ("[EMAIL]", "[PHONE]", "[NAME]")):
        return None
    # A list of short comma-separated terms reads as a skills line.
    parts = [p.strip() for p in re.split(r"[,|;/]", text) if p.strip()]
    if len(parts) >= 3 and all(len(p.split()) <= 3 for p in parts):
        return SectionType.SKILLS
    return None


def segment_by_classifier(lines: list[Line]) -> list[Section]:
    sections: list[Section] = []
    current: SectionType = SectionType.HEADER
    for line in lines:
        label = classify_line(line.text)
        # Unlabelled lines stay with the section before them (bullets, wrapped lines).
        if label is not None and label is not current:
            current = label
            sections.append(Section(current, [], CONF_CLASSIFIER, "classifier"))
        elif not sections:
            sections.append(Section(current, [], CONF_HEADER, "header"))
        sections[-1].lines.append(line)
    return sections


def segment(lines: list[Line]) -> list[Section]:
    sections, headings = segment_by_headings(lines)
    if headings >= MIN_HEADINGS:
        return sections
    return segment_by_classifier(lines)
