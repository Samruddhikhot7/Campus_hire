"""Skill taxonomy: canonical names, categories, aliases and prerequisites (module M2).

Standard library only: the API imports this module to validate an admin upload, the
ml-service to build the matcher.

File formats (data/taxonomy/ or the admin import endpoint):

  CSV   header canonical_name,category,aliases,prerequisites[,case_sensitive]
        aliases and prerequisites are separated by "|"; prerequisites are canonical names.
  JSON  {"skills": [{"canonical_name", "category", "aliases": [...], "prerequisites": [...],
        "case_sensitive": false}, ...]} or the bare list.

Rules checked by `parse_taxonomy`: canonical names unique; no alias or name shared by two
skills (compared case-insensitively and with spaces, dots, hyphens and underscores removed);
prerequisites name existing skills, never the skill itself, and form no cycle.
`case_sensitive` marks a canonical name that is also an ordinary word ("Go"): it matches only
as written. Names of one or two letters or digits are case-sensitive automatically.

`taxonomy_version` is a hash of the normalised content, so the API and the ml-service can tell
whether they hold the same taxonomy without sending it.
"""

import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

LIST_SEPARATOR = "|"
MAX_NAME_LENGTH = 80
SHORT_NAME_LENGTH = 2  # alphanumeric characters; shorter names are case-sensitive
CSV_COLUMNS = ("canonical_name", "category", "aliases", "prerequisites")
TRUE_VALUES = frozenset({"1", "true", "yes", "y"})

_SPACES = re.compile(r"\s+")
_COMPACT_DROP = re.compile(r"[\s._\-]+")


class TaxonomyError(ValueError):
    """The taxonomy file is malformed or inconsistent. Messages name the offending skill."""


@dataclass(frozen=True)
class Skill:
    canonical_name: str
    category: str
    aliases: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    case_sensitive: bool = False

    def names(self) -> tuple[str, ...]:
        return (self.canonical_name, *self.aliases)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["aliases"] = list(self.aliases)
        out["prerequisites"] = list(self.prerequisites)
        return out


@dataclass(frozen=True)
class Taxonomy:
    skills: tuple[Skill, ...]
    version: str = field(default="")

    def by_name(self) -> dict[str, Skill]:
        return {s.canonical_name: s for s in self.skills}

    def to_payload(self) -> dict[str, Any]:
        return {"version": self.version, "skills": [s.to_dict() for s in self.skills]}


def normalise(text: str) -> str:
    """Case-folded, whitespace collapsed: the key for exact matches."""
    return _SPACES.sub(" ", text.strip()).casefold()


def compact(text: str) -> str:
    """normalise() without spaces, dots, hyphens and underscores: "React.js" = "ReactJS".

    + and # are kept, so C, C++ and C# stay three skills.
    """
    return _COMPACT_DROP.sub("", normalise(text))


def is_short(name: str) -> bool:
    return sum(ch.isalnum() for ch in name) <= SHORT_NAME_LENGTH and name.isalnum()


def _split(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        items = value
    elif isinstance(value, str):
        items = value.split(LIST_SEPARATOR)
    else:
        raise TaxonomyError(
            f"expected a list or a '|'-separated string, got {type(value).__name__}"
        )
    out = []
    for item in items:
        if not isinstance(item, str):
            raise TaxonomyError(f"list entries must be text, got {item!r}")
        if item.strip():
            out.append(_SPACES.sub(" ", item.strip()))
    return out


def _flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().casefold() in TRUE_VALUES


def _skill(raw: dict[str, Any], row: int) -> Skill:
    name = _SPACES.sub(" ", str(raw.get("canonical_name") or "").strip())
    category = _SPACES.sub(" ", str(raw.get("category") or "").strip())
    if not name:
        raise TaxonomyError(f"row {row}: canonical_name is empty")
    if len(name) > MAX_NAME_LENGTH:
        raise TaxonomyError(f"{name!r}: canonical_name longer than {MAX_NAME_LENGTH}")
    if not category:
        raise TaxonomyError(f"{name!r}: category is empty")
    aliases = tuple(dict.fromkeys(a for a in _split(raw.get("aliases")) if a != name))
    prerequisites = tuple(dict.fromkeys(_split(raw.get("prerequisites"))))
    return Skill(name, category, aliases, prerequisites, _flag(raw.get("case_sensitive")))


def _check(skills: list[Skill]) -> None:
    names: set[str] = set()
    for skill in skills:
        if skill.canonical_name in names:
            raise TaxonomyError(f"{skill.canonical_name!r}: canonical_name appears twice")
        names.add(skill.canonical_name)
    owner: dict[str, str] = {}
    for skill in skills:
        for surface in skill.names():
            for key in {normalise(surface), compact(surface)}:
                other = owner.setdefault(key, skill.canonical_name)
                if other != skill.canonical_name:
                    raise TaxonomyError(
                        f"{surface!r} names both {other!r} and {skill.canonical_name!r}"
                    )
    for skill in skills:
        for prereq in skill.prerequisites:
            if prereq == skill.canonical_name:
                raise TaxonomyError(f"{skill.canonical_name!r} lists itself as a prerequisite")
            if prereq not in names:
                raise TaxonomyError(f"{skill.canonical_name!r}: unknown prerequisite {prereq!r}")
    _check_acyclic(skills)


def _check_acyclic(skills: list[Skill]) -> None:
    graph = {s.canonical_name: s.prerequisites for s in skills}
    state: dict[str, int] = {}  # 1 = on the current path, 2 = done

    def visit(node: str, path: list[str]) -> None:
        if state.get(node) == 2:
            return
        if state.get(node) == 1:
            cycle = [*path[path.index(node) :], node]
            raise TaxonomyError(f"prerequisite cycle: {' -> '.join(cycle)}")
        state[node] = 1
        for nxt in graph[node]:
            visit(nxt, [*path, node])
        state[node] = 2

    for name in sorted(graph):
        visit(name, [])


def taxonomy_version(skills: list[Skill] | tuple[Skill, ...]) -> str:
    content = json.dumps(
        sorted((s.to_dict() for s in skills), key=lambda d: d["canonical_name"]),
        sort_keys=True,
        ensure_ascii=False,
    )
    return "tax-" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def parse_taxonomy(records: list[dict[str, Any]]) -> Taxonomy:
    if not records:
        raise TaxonomyError("the taxonomy has no skills")
    skills = [_skill(r, i + 1) for i, r in enumerate(records)]
    _check(skills)
    ordered = tuple(sorted(skills, key=lambda s: s.canonical_name.casefold()))
    return Taxonomy(skills=ordered, version=taxonomy_version(ordered))


def parse_csv(text: str) -> Taxonomy:
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise TaxonomyError(f"CSV is missing columns: {', '.join(missing)}")
    return parse_taxonomy([dict(row) for row in reader])


def parse_json(text: str) -> Taxonomy:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TaxonomyError(f"invalid JSON: {exc.msg} at line {exc.lineno}") from None
    records = payload.get("skills") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise TaxonomyError('expected {"skills": [...]} or a list of skill objects')
    return parse_taxonomy(records)


def parse_bytes(data: bytes, filename: str) -> Taxonomy:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise TaxonomyError("the file is not UTF-8 text") from None
    suffix = Path(filename).suffix.casefold()
    if suffix == ".csv":
        return parse_csv(text)
    if suffix == ".json":
        return parse_json(text)
    raise TaxonomyError("expected a .csv or .json file")


def load_taxonomy(path: Path) -> Taxonomy:
    return parse_bytes(Path(path).read_bytes(), Path(path).name)
