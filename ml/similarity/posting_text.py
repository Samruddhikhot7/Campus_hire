"""Job-description text: sections, boilerplate removal and requirement cues.

A posting is split at heading lines (a short line ending in ':' or one of the known heading
words). Sections about the company, benefits, how to apply and equal-opportunity statements
are boilerplate (architecture safeguard: stripped before embedding). The rest is the core text
that the lexical and semantic signals compare with the résumé.

`requirement_hint` proposes mandatory or preferred for a skill from its sentence and section:
cue words in the sentence win ("preferred", "nice to have", "a plus" -> preferred; "must",
"required", "mandatory" -> mandatory), then the section ("Preferred qualifications" ->
preferred), else mandatory. The admin reviews every proposal before saving.
"""

import re
from dataclasses import dataclass

BOILERPLATE = "boilerplate"
PREFERRED = "preferred"
REQUIREMENTS = "requirements"
RESPONSIBILITIES = "responsibilities"
OTHER = "other"

_HEADINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        BOILERPLATE,
        (
            "about us",
            "about the company",
            "about the team",
            "who we are",
            "company overview",
            "benefits",
            "perks",
            "what we offer",
            "why join us",
            "how to apply",
            "equal opportunity",
            "diversity",
            "disclaimer",
        ),
    ),
    (
        PREFERRED,
        ("preferred", "nice to have", "good to have", "desirable", "bonus", "additional skills"),
    ),
    (
        REQUIREMENTS,
        (
            "requirements",
            "qualifications",
            "required skills",
            "skills required",
            "eligibility",
            "must have",
            "what you need",
            "what we are looking for",
            "who you are",
            "technical skills",
            "skills",
        ),
    ),
    (
        RESPONSIBILITIES,
        ("responsibilities", "role", "what you will do", "job description", "duties", "key tasks"),
    ),
)
_BOILERPLATE_SENTENCE = re.compile(
    r"equal[- ]opportunity|without regard to|we are an? .{0,40}employer|apply (now|online|at)",
    re.IGNORECASE,
)
_PREFERRED_CUES = re.compile(
    r"\b(preferred|nice[- ]to[- ]have|good[- ]to[- ]have|a plus|is a bonus|desirable|"
    r"advantageous|optional|familiarity with)\b",
    re.IGNORECASE,
)
_MANDATORY_CUES = re.compile(
    r"\b(must|required|mandatory|essential|minimum|strong (knowledge|proficiency))\b",
    re.IGNORECASE,
)
MAX_HEADING_WORDS = 6


@dataclass(frozen=True)
class PostingSection:
    kind: str
    heading: str
    text: str


def _heading_kind(line: str) -> str | None:
    stripped = line.strip().strip("#*•-").strip()
    if not stripped or len(stripped.split()) > MAX_HEADING_WORDS:
        return None
    key = stripped.rstrip(":").strip().casefold()
    for kind, words in _HEADINGS:
        if any(key == w or key.startswith(w) or key.endswith(w) for w in words):
            return kind
    return OTHER if stripped.endswith(":") and len(key) > 2 else None


def split_posting(text: str) -> list[PostingSection]:
    sections: list[PostingSection] = []
    kind, heading = OTHER, ""
    body: list[str] = []
    for line in text.splitlines():
        found = _heading_kind(line)
        if found is not None:
            if any(b.strip() for b in body):
                sections.append(PostingSection(kind, heading, "\n".join(body).strip()))
            kind, heading, body = found, line.strip(), []
        else:
            body.append(line)
    if any(b.strip() for b in body):
        sections.append(PostingSection(kind, heading, "\n".join(body).strip()))
    return sections


def core_text(text: str) -> str:
    """The posting without boilerplate sections or boilerplate sentences."""
    kept = []
    for section in split_posting(text):
        if section.kind == BOILERPLATE:
            continue
        lines = [ln for ln in section.text.splitlines() if not _BOILERPLATE_SENTENCE.search(ln)]
        kept.append("\n".join(lines))
    return "\n".join(k for k in kept if k.strip()).strip()


def requirement_hint(sentence: str, section_kind: str) -> str:
    if _PREFERRED_CUES.search(sentence):
        return "preferred"
    if _MANDATORY_CUES.search(sentence):
        return "mandatory"
    return "preferred" if section_kind == PREFERRED else "mandatory"
