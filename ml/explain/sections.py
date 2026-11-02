"""Résumé sections as the players of the section explanation.

model_text is split into lines; a line that is a section heading (ml/parsing/sections.py, plus
the coding-profile headings below) starts a section, and every following line belongs to it
until the next heading. Lines before the first heading (the masked header) and summary,
hobbies, declaration and similar sections belong to "other". So every line belongs to exactly
one player, and composing all players gives back model_text exactly: the full résumé's value
is the model's real output for it.

A player that is removed is absent from the text: compose() drops its heading and its lines.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass

from ml.parsing.sections import SectionType, lookup_heading

PLAYERS = (
    "education",
    "skills",
    "projects",
    "internships",
    "certifications",
    "achievements",
    "coding_profiles",
    "other",
)
LABELS = {
    "education": "Education (academics as stated on your résumé)",
    "skills": "Skills",
    "projects": "Projects",
    "internships": "Internships and experience",
    "certifications": "Certifications",
    "achievements": "Achievements and positions of responsibility",
    "coding_profiles": "Coding profiles",
    "other": "Other text (header, summary, hobbies, languages, declaration)",
}
_BY_TYPE = {
    SectionType.EDUCATION: "education",
    SectionType.SKILLS: "skills",
    SectionType.PROJECTS: "projects",
    SectionType.INTERNSHIPS: "internships",
    SectionType.EXPERIENCE: "internships",
    SectionType.CERTIFICATIONS: "certifications",
    SectionType.ACHIEVEMENTS: "achievements",
}
# Headings the parser does not know (it has no coding-profile section) or words differently.
_EXTRA_HEADINGS = {
    "coding profiles": "coding_profiles",
    "coding profile": "coding_profiles",
    "competitive programming": "coding_profiles",
    "online profiles": "coding_profiles",
    "soft skills": "skills",
    "leadership": "achievements",
}
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)\s*$")
MAX_HEADING_CHARS = 40


@dataclass(frozen=True)
class Split:
    lines: tuple[str, ...]  # with their line endings
    owners: tuple[str, ...]  # the player of each line

    @property
    def players(self) -> list[str]:
        """The players present (at most 8), in the fixed PLAYERS order."""
        present = set(self.owners)
        return [p for p in PLAYERS if p in present]


def heading_player(line: str) -> str | None:
    text = line.strip()
    if not text or len(text) > MAX_HEADING_CHARS or ":" in text or text[0] in "•-*[":
        return None
    text = _PARENTHETICAL.sub("", text)  # "Key Projects (2022-26)"
    extra = _EXTRA_HEADINGS.get(text.casefold().rstrip(":"))
    if extra:
        return extra
    found = lookup_heading(text)
    if found is None:
        return None
    return _BY_TYPE.get(found[0], "other")


def split(model_text: str) -> Split:
    lines = tuple(model_text.splitlines(keepends=True))
    owners, current = [], "other"
    for line in lines:
        current = heading_player(line) or current
        owners.append(current)
    return Split(lines, tuple(owners))


def compose(s: Split, keep: Collection[str]) -> str:
    """The text the model sees with only the `keep` players present."""
    return "".join(line for line, owner in zip(s.lines, s.owners, strict=True) if owner in keep)
