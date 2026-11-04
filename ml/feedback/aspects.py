"""Admin-configured feedback aspects (PUT /admin/feedback/aspects). Standard library only.

An aspect is a snake_case name with its keywords; the lexicon baseline (ml/feedback/lexicon.py)
assigns a clause to every aspect whose keyword it contains, or to the fallback aspect. The
defaults are the ten in configs/feedback.json; a saved configuration replaces only `aspects`
and `fallback_aspect`, never the sentiment lexicon.

Checks: 1 to MAX_ASPECTS aspects, the fallback among them, 1 to MAX_KEYWORDS keywords per aspect
(except the fallback, which may have none), no keyword used by two aspects. An aspect name or
keyword that names a sensitive attribute (CLAUDE.md rule 4) is refused, so feedback can never be
grouped by one. The refused terms are `refused_aspect_terms` in configs/feedback.json, outside the
code folders, as the leakage audit's excluded_features are (the scope test in tests/).
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ml.feedback.lexicon import load_config

MAX_ASPECTS = 10
MAX_KEYWORDS = 50
MAX_KEYWORD_LENGTH = 60
NAME = re.compile(r"[a-z][a-z0-9_]{1,39}")
_TOKEN = re.compile(r"[a-z0-9']+")


class AspectConfigError(ValueError):
    pass


def refused_terms(config: Mapping[str, Any] | None = None) -> frozenset[str]:
    """Whole tokens an aspect name or keyword may not contain (configs/feedback.json)."""
    cfg = config if config is not None else load_config()
    return frozenset(str(t).casefold() for t in cfg["refused_aspect_terms"])


def validate(
    aspects: Mapping[str, Sequence[str]], fallback: str, refused: frozenset[str] | None = None
) -> dict[str, list[str]]:
    """The aspects as stored: names in the given order, keywords trimmed, lower-cased, de-duplicated
    in order. Raises AspectConfigError with every problem found."""
    blocked = refused_terms() if refused is None else refused

    def _sensitive(text: str) -> list[str]:
        return sorted(
            {t for t in _TOKEN.findall(text.casefold().replace("_", " ")) if t in blocked}
        )

    problems: list[str] = []
    if not 1 <= len(aspects) <= MAX_ASPECTS:
        problems.append(f"between 1 and {MAX_ASPECTS} aspects are allowed, got {len(aspects)}")
    if fallback not in aspects:
        problems.append(f"the fallback aspect {fallback!r} must be one of the aspects")
    out: dict[str, list[str]] = {}
    owner: dict[str, str] = {}
    for name, keywords in aspects.items():
        if not NAME.fullmatch(name):
            problems.append(f"{name!r}: a name is 2 to 40 characters, a-z, 0-9 and _")
        if hit := _sensitive(name):
            problems.append(f"{name!r}: names a sensitive attribute ({', '.join(hit)})")
        cleaned: list[str] = []
        for k in keywords:
            word = " ".join(str(k).split()).casefold()
            if not word or len(word) > MAX_KEYWORD_LENGTH:
                problems.append(f"{name}: a keyword is 1 to {MAX_KEYWORD_LENGTH} characters")
                continue
            if hit := _sensitive(word):
                problems.append(f"{name}: keyword {word!r} names a sensitive attribute")
                continue
            if word in owner and owner[word] != name:
                problems.append(f"{name}: keyword {word!r} is already used by {owner[word]}")
                continue
            if word not in cleaned:
                cleaned.append(word)
                owner[word] = name
        if name != fallback and not 1 <= len(cleaned) <= MAX_KEYWORDS:
            problems.append(f"{name}: 1 to {MAX_KEYWORDS} keywords are needed")
        out[name] = cleaned
    if problems:
        raise AspectConfigError("; ".join(problems))
    return out


def apply(
    base: dict[str, Any], saved: Mapping[str, Any] | None, saved_version: int | None
) -> dict[str, Any]:
    """The file configuration with a saved aspect configuration in place of its aspects. The
    method version names both, so every stored analysis says which aspects produced it."""
    if saved is None or saved_version is None:
        return base
    return {
        **base,
        "aspects": dict(saved["aspects"]),
        "fallback_aspect": saved["fallback_aspect"],
        "version": f"{base['version']}+aspects-{saved_version}",
    }
