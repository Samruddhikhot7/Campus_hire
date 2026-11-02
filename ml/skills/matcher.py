"""Taxonomy-backed skill matcher: exact name, then alias, then RapidFuzz with a high cut-off.

Text is split into sentences (lines, bullets, sentence ends); each sentence into tokens that
keep the characters skills are written with ("C++", "C#", "Node.js", "scikit-learn", ".NET").
Windows of up to MAX_WINDOW tokens are tried longest first, so "React Native" wins over
"React", and a token used by one match is not reused.

  exact   the window equals a canonical name (case-insensitively)
  alias   it equals an alias, or a name or alias once spaces, dots, hyphens and underscores
          are dropped ("ReactJS" = "React.js" = "react js")
  fuzzy   RapidFuzz ratio >= fuzzy_cutoff against names and aliases of at least
          FUZZY_MIN_LENGTH characters ("Tensorflow" vs "TensorFlow" is exact already;
          "Kubernates" -> Kubernetes)

Case-sensitive names (a flagged canonical name such as "Go", or any name of one or two letters
or digits such as "C" or "R") match only as written and only as a whole token; a flagged
skill's longer aliases ("Golang") match normally. Each skill is returned once, with its best
match and the sentence it was found in. The input is masked text; the evidence is a slice
of it.
"""

import re
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from ml.parsing.skills import SkillMatch
from ml.skills.taxonomy import Skill, Taxonomy, compact, is_short, normalise

MATCHER_VERSION = "taxonomy-matcher-1"
MAX_WINDOW = 4
FUZZY_MAX_WINDOW = 3
FUZZY_MIN_LENGTH = 6
DEFAULT_FUZZY_CUTOFF = 90.0  # one wrong letter in ten
MAX_EVIDENCE_CHARS = 300
CONFIDENCE = {"exact": 0.95, "alias": 0.9}
FUZZY_CONFIDENCE_SCALE = 0.8  # fuzzy confidence = ratio / 100 * scale

# A token: starts with a letter, digit or ".NET"-style dot; continues through letters and
# digits, trailing + or # ("C++", "C#"), and . - _ joining two word characters ("Node.js").
_TOKEN = re.compile(
    r"(?<![\w.])\.?[A-Za-z0-9]"  # start; ".NET" may begin with a dot
    r"(?:[A-Za-z0-9]|[+#](?![A-Za-z0-9])|[._\-](?=[A-Za-z0-9]))*"
)
_SENTENCE_BREAK = re.compile(r"\n+|[•▪●◦]\s*|(?<=[.!?;])\s+(?=[A-Z(\[])|\s+-\s+|\s*\|\s*")


@dataclass(frozen=True)
class _Window:
    start: int  # token index
    end: int
    surface: str


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BREAK.split(text) if s and s.strip()]


def _windows(sentence: str, tokens: list[re.Match[str]], n: int) -> list[_Window]:
    out = []
    for i in range(len(tokens) - n + 1):
        # Tokens must be separated by spaces only: "React, Node" is two windows, not one.
        gaps = (sentence[tokens[k].end() : tokens[k + 1].start()] for k in range(i, i + n - 1))
        if any(gap.strip() for gap in gaps):
            continue
        out.append(_Window(i, i + n, sentence[tokens[i].start() : tokens[i + n - 1].end()]))
    return out


class TaxonomySkillMatcher:
    """SkillMatcher (ml/parsing/skills.py) over a validated Taxonomy."""

    def __init__(self, taxonomy: Taxonomy, fuzzy_cutoff: float = DEFAULT_FUZZY_CUTOFF) -> None:
        self.taxonomy = taxonomy
        self.fuzzy_cutoff = fuzzy_cutoff
        self.version = f"{MATCHER_VERSION}:{taxonomy.version}"
        self._case_sensitive: dict[str, Skill] = {}
        self._exact: dict[str, Skill] = {}
        self._alias: dict[str, Skill] = {}
        fuzzy: dict[str, Skill] = {}
        for skill in taxonomy.skills:
            for i, name in enumerate(skill.names()):
                if (skill.case_sensitive and i == 0) or is_short(name):
                    self._case_sensitive[name] = skill
                    continue
                (self._exact if i == 0 else self._alias).setdefault(normalise(name), skill)
                self._alias.setdefault(compact(name), skill)
                if len(normalise(name)) >= FUZZY_MIN_LENGTH:
                    fuzzy.setdefault(normalise(name), skill)
        self._fuzzy_choices = list(fuzzy)
        self._fuzzy = fuzzy

    def _lookup(self, surface: str) -> tuple[Skill, str, float] | None:
        if surface in self._case_sensitive:
            skill = self._case_sensitive[surface]
            kind = "exact" if surface == skill.canonical_name else "alias"
            return skill, kind, CONFIDENCE[kind]
        key = normalise(surface)
        if key in self._exact:
            return self._exact[key], "exact", CONFIDENCE["exact"]
        if key in self._alias:
            return self._alias[key], "alias", CONFIDENCE["alias"]
        if compact(surface) in self._alias:
            return self._alias[compact(surface)], "alias", CONFIDENCE["alias"]
        return None

    def _fuzzy_lookup(self, surface: str) -> tuple[Skill, str, float] | None:
        key = normalise(surface)
        if len(key) < FUZZY_MIN_LENGTH or not self._fuzzy_choices:
            return None
        found = process.extractOne(
            key, self._fuzzy_choices, scorer=fuzz.ratio, score_cutoff=self.fuzzy_cutoff
        )
        if found is None:
            return None
        choice, score, _ = found
        return self._fuzzy[choice], "fuzzy", round(score / 100 * FUZZY_CONFIDENCE_SCALE, 3)

    def match_sentence(self, sentence: str) -> list[SkillMatch]:
        tokens = list(_TOKEN.finditer(sentence))
        used = [False] * len(tokens)
        found: list[SkillMatch] = []
        for fuzzy_pass in (False, True):
            for n in range(min(MAX_WINDOW, len(tokens)), 0, -1):
                if fuzzy_pass and n > FUZZY_MAX_WINDOW:
                    continue
                for window in _windows(sentence, tokens, n):
                    if any(used[window.start : window.end]):
                        continue
                    surface = window.surface.rstrip(".")
                    hit = self._fuzzy_lookup(surface) if fuzzy_pass else self._lookup(surface)
                    if hit is None:
                        continue
                    skill, kind, confidence = hit
                    for k in range(window.start, window.end):
                        used[k] = True
                    found.append(
                        SkillMatch(
                            canonical_name=skill.canonical_name,
                            surface=surface,
                            evidence=sentence[:MAX_EVIDENCE_CHARS],
                            match_type=kind,
                            confidence=confidence,
                        )
                    )
        return found

    def match(self, text: str, section_type: str = "") -> list[SkillMatch]:
        best: dict[str, SkillMatch] = {}
        for sentence in sentences(text):
            for m in self.match_sentence(sentence):
                if m.canonical_name not in best or m.confidence > best[m.canonical_name].confidence:
                    best[m.canonical_name] = m
        return sorted(best.values(), key=lambda m: m.canonical_name.casefold())
