"""PII masking: name, e-mail and phone are removed before text reaches any model.

The name is found without a model (CLAUDE.md rule 7 forbids unmasked text reaching one): an
explicit "Name:" line, or the first short title-case line at the top of the résumé. Names known
from the student's account can be passed in and are always masked. Every occurrence of the
full name and of each name part is replaced, including inside URLs and handles
("linkedin.com/in/first-last", "firstlast123").
"""

import re
from dataclasses import dataclass, field

NAME_MASK = "[NAME]"
EMAIL_MASK = "[EMAIL]"
PHONE_MASK = "[PHONE]"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Optional +, digits with space, dot, dash or bracket separators; 10 to 15 digits in total.
# Separators exclude line breaks: a PIN code on one line and a phone on the next must not
# merge into one over-long run that is then rejected as "not a phone".
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w.])\+?\(?\d[\d \t().-]{7,}\d(?![\w])")
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
YEAR_RANGE_RE = re.compile(r"^(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}$")
NAME_LABEL_RE = re.compile(r"^\s*(?:full\s+)?name\s*[:\-]\s*(.+)$", re.IGNORECASE)
_NAME_TOKEN = re.compile(r"^[A-Z][a-zA-Z'.-]*$|^[A-Z]{2,}$")
_NAME_STOPWORDS = frozenset(
    {
        "resume",
        "curriculum",
        "vitae",
        "cv",
        "profile",
        "contact",
        "education",
        "skills",
        "projects",
        "experience",
        "summary",
        "objective",
        "engineer",
        "developer",
        "student",
    }
)
TOP_LINES_SEARCHED = 6
MIN_PART_LENGTH = 3


def _scrub_phone(match: re.Match[str]) -> str:
    text = match.group(0)
    digits = sum(ch.isdigit() for ch in text)
    if 10 <= digits <= 15 and not ISO_DATE_RE.search(text) and not YEAR_RANGE_RE.match(text):
        return PHONE_MASK
    return text


def mask_contacts(text: str) -> str:
    text = EMAIL_RE.sub(EMAIL_MASK, text)
    return PHONE_CANDIDATE_RE.sub(_scrub_phone, text)


def _looks_like_name(line: str) -> bool:
    if any(ch.isdigit() for ch in line) or "@" in line or "/" in line or len(line) > 40:
        return False
    tokens = line.replace(",", " ").split()
    if not 2 <= len(tokens) <= 4:
        return False
    if any(t.lower().strip(".") in _NAME_STOPWORDS for t in tokens):
        return False
    return all(_NAME_TOKEN.match(t) for t in tokens)


def detect_name(lines: list[str]) -> str | None:
    for line in lines:
        match = NAME_LABEL_RE.match(line)
        if match and _looks_like_name(match.group(1).strip()):
            return match.group(1).strip()
    for line in [ln for ln in lines if ln.strip()][:TOP_LINES_SEARCHED]:
        if _looks_like_name(line.strip()):
            return line.strip()
    return None


@dataclass
class Masker:
    names: list[str] = field(default_factory=list)
    _patterns: list[re.Pattern[str]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        parts: set[str] = set()
        fulls: set[str] = set()
        for name in self.names:
            tokens = [t.strip(".,'") for t in name.split() if t.strip(".,'")]
            if not tokens:
                continue
            fulls.add(r"\s+".join(map(re.escape, tokens)))
            # Handles: first.last, first_last, first-last, firstlast
            fulls.add(r"[._-]?".join(map(re.escape, tokens)))
            if len(tokens) >= 2:
                fulls.add(r"[._-]?".join(map(re.escape, reversed(tokens))))
            parts.update(t for t in tokens if len(t) >= MIN_PART_LENGTH)
        # Longest patterns first so the full name is replaced as one token.
        for pattern in sorted(fulls, key=len, reverse=True):
            self._patterns.append(re.compile(pattern, re.IGNORECASE))
        for part in sorted(parts, key=len, reverse=True):
            # Name parts also inside handles ("ada123", "github.com/ada"), so no \b on digits.
            self._patterns.append(
                re.compile(rf"(?<![A-Za-z]){re.escape(part)}(?![A-Za-z])", re.IGNORECASE)
            )

    def mask(self, text: str) -> str:
        text = mask_contacts(text)
        for pattern in self._patterns:
            text = pattern.sub(NAME_MASK, text)
        return text


def detect_names(lines: list[str]) -> list[str]:
    """Every name the document gives: a "Name:" line and the header line, when they differ.

    A declaration ("Name: First Last") often omits the middle name the header shows, so the
    header is checked on its own too.
    """
    header = [ln for ln in lines if not NAME_LABEL_RE.match(ln)]
    found = [detect_name(lines), detect_name(header[:TOP_LINES_SEARCHED])]
    return list(dict.fromkeys(name for name in found if name))


def build_masker(lines: list[str], known_names: list[str] | None = None) -> tuple[Masker, bool]:
    """Return a masker for this document and whether a name was found or supplied."""
    names = list(known_names or []) + detect_names(lines)
    return Masker(names=names), bool(names)
