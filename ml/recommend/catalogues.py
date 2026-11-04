"""The two curated catalogues behind the recommendations, maintained by the placement office and
faculty. Standard library only. Neither is ever generated: rows that name a skill outside the
taxonomy, or a link that is not http(s), are refused, not repaired.

  data/taxonomy/prerequisites.csv   skill,prerequisite        one edge per row
  data/taxonomy/resources.csv       skill,title,provider,url,hours,cost,reviewer
                                    cost is "free" or "paid"; hours may be empty

Inactive drafts. data/taxonomy/resources.csv (49 links) and data/taxonomy/prerequisites.csv
(65 edges) as they stand today are Claude-written drafts that nobody has reviewed. They are kept
on disk as inactive draft data and never loaded: a file whose SHA-256 is in INACTIVE_DRAFTS is
refused, and a load of one already in a database is ignored (app/services/catalogues.py). Any
resources.csv row whose reviewer says UNREVIEWED is refused as well.

Verification manifest. Fingerprints alone would let an edited copy of a draft through, so every
load also needs an explicitly supplied verification manifest
(docs/catalogue_verification_schema.json) bound to the file's exact bytes: catalogue,
file_sha256, verified_by, verified_on, source, statement. A manifest naming an AI system, a draft
or an unreviewed source as its verifier or source is refused, and so is a manifest whose hash
does not match the file. The manifest is stored with the load (catalogue_imports.content); a
load without one is ignored at use time. This is an explicit, named, hash-bound attestation, not
a review workflow: software cannot prove that a person checked every row, and the docs say so.

Both use canonical skill names. Loaded into skills.prerequisites and skills.resources by
`make recommend-catalogues-import` (app/services/catalogues.py).
"""

import csv
import hashlib
import io
import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

PREREQUISITE_COLUMNS = ("skill", "prerequisite")
RESOURCE_COLUMNS = ("skill", "title", "provider", "url", "hours", "cost", "reviewer")
REQUIRED_RESOURCE_FIELDS = ("skill", "title", "provider", "url", "cost", "reviewer")
COSTS = ("free", "paid")
UNREVIEWED = "unreviewed"
VERIFICATION_FIELDS = (
    "catalogue",
    "file_sha256",
    "verified_by",
    "verified_on",
    "source",
    "statement",
)
# Whole words that disqualify a verifier or a source: generated or unreviewed data is not
# independently verified.
NOT_INDEPENDENT = frozenset(
    {"claude", "anthropic", "ai", "llm", "gpt", "chatgpt", "generated", "draft", "unreviewed"}
)
# SHA-256 of the unreviewed Claude-written drafts (2026-11-01). Never loaded or used.
INACTIVE_DRAFTS = {
    "e7a272c63f0c6ec6f2af83ecb40d0b31d6bdccffa76df345df4832d1fd1c414e": "resources.csv",
    "0734ea3eb3340874fe2ef64ecba189951765fba7ca2fecf39a76dfcf2657cf79": "prerequisites.csv",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_inactive_draft(file_sha256: str | None) -> bool:
    return file_sha256 in INACTIVE_DRAFTS


def _refuse_draft(data: bytes, name: str) -> None:
    if is_inactive_draft(sha256(data)):
        raise CatalogueError(
            f"{name}: this is the inactive, unreviewed draft written by Claude; it is never "
            "loaded (data/taxonomy/CATALOGUES_README.md)"
        )


class CatalogueError(ValueError):
    pass


def _rows(data: bytes, columns: tuple[str, ...], name: str) -> list[dict[str, str]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CatalogueError(f"{name}: not UTF-8") from None
    reader = csv.DictReader(io.StringIO(text))
    header = tuple(h.strip() for h in (reader.fieldnames or ()))
    if header != columns:
        raise CatalogueError(f"{name}: header must be {','.join(columns)}, got {','.join(header)}")
    rows = [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in reader]
    if not rows:
        raise CatalogueError(f"{name}: no rows")
    return rows


def _check_known(names: Iterable[tuple[int, str]], known: set[str], name: str) -> None:
    unknown = sorted({f"row {i}: {n!r}" for i, n in names if n not in known})
    if unknown:
        raise CatalogueError(f"{name}: not canonical taxonomy skills: {'; '.join(unknown)}")


def parse_prerequisites(data: bytes, known: set[str]) -> dict[str, list[str]]:
    """skill -> its prerequisites. Refuses unknown skills, self-edges and cycles."""
    _refuse_draft(data, "prerequisites.csv")
    rows = _rows(data, PREREQUISITE_COLUMNS, "prerequisites.csv")
    _check_known(
        [(i + 2, r[c]) for i, r in enumerate(rows) for c in PREREQUISITE_COLUMNS],
        known,
        "prerequisites.csv",
    )
    graph: dict[str, list[str]] = {}
    for i, r in enumerate(rows):
        if r["skill"] == r["prerequisite"]:
            raise CatalogueError(
                f"prerequisites.csv: row {i + 2}: a skill cannot be its own prerequisite"
            )
        pres = graph.setdefault(r["skill"], [])
        if r["prerequisite"] not in pres:
            pres.append(r["prerequisite"])
    _check_acyclic(graph)
    return graph


def _check_acyclic(graph: dict[str, list[str]]) -> None:
    state: dict[str, int] = {}  # 1 visiting, 2 done

    def visit(node: str, path: list[str]) -> None:
        if state.get(node) == 2:
            return
        if state.get(node) == 1:
            cycle = [*path[path.index(node) :], node]
            raise CatalogueError(f"prerequisites.csv: cycle {' -> '.join(cycle)}")
        state[node] = 1
        for pre in graph.get(node, []):
            visit(pre, [*path, node])
        state[node] = 2

    for node in sorted(graph):
        visit(node, [])


def parse_resources(data: bytes, known: set[str]) -> dict[str, list[dict[str, Any]]]:
    """skill -> its curated resources, in file order."""
    _refuse_draft(data, "resources.csv")
    rows = _rows(data, RESOURCE_COLUMNS, "resources.csv")
    _check_known([(i + 2, r["skill"]) for i, r in enumerate(rows)], known, "resources.csv")
    out: dict[str, list[dict[str, Any]]] = {}
    for i, r in enumerate(rows):
        where = f"resources.csv: row {i + 2}"
        missing = [f for f in REQUIRED_RESOURCE_FIELDS if not r[f]]
        if missing:
            raise CatalogueError(f"{where}: empty {', '.join(missing)}")
        if not r["url"].startswith(("https://", "http://")):
            raise CatalogueError(f"{where}: url must start with http:// or https://")
        if UNREVIEWED in r["reviewer"].casefold():
            raise CatalogueError(
                f"{where}: reviewer says UNREVIEWED; a faculty or placement-office reviewer must "
                "check the row and put their name in reviewer"
            )
        if r["cost"].casefold() not in COSTS:
            raise CatalogueError(f"{where}: cost must be free or paid")
        hours: float | None = None
        if r["hours"]:
            try:
                hours = float(r["hours"])
            except ValueError:
                raise CatalogueError(f"{where}: hours must be a number") from None
        out.setdefault(r["skill"], []).append(
            {
                "title": r["title"],
                "provider": r["provider"],
                "url": r["url"],
                "hours": hours,
                "cost": r["cost"].casefold(),
                "reviewer": r["reviewer"],
                "source": "resources.csv",
            }
        )
    return out


def check_verification(
    manifest: Mapping[str, Any], data: bytes, kind: str, today: date
) -> dict[str, str]:
    """The verification manifest as stored, or CatalogueError naming every problem."""
    problems: list[str] = []
    values = {f: str(manifest.get(f) or "").strip() for f in VERIFICATION_FIELDS}
    missing = [f for f, v in values.items() if not v]
    if missing:
        problems.append(f"missing {', '.join(missing)}")
    if extra := sorted(set(manifest) - set(VERIFICATION_FIELDS)):
        problems.append(f"unknown fields {', '.join(extra)}")
    if values["catalogue"] and values["catalogue"] != kind:
        problems.append(f"catalogue is {values['catalogue']!r}, this load is {kind!r}")
    if values["file_sha256"] and values["file_sha256"].casefold() != sha256(data):
        problems.append("file_sha256 does not match the file: verify the exact file you load")
    if values["verified_on"]:
        try:
            if date.fromisoformat(values["verified_on"]) > today:
                problems.append("verified_on is in the future")
        except ValueError:
            problems.append("verified_on must be YYYY-MM-DD")
    for f in ("verified_by", "source"):
        words = set(re.findall(r"[a-z0-9]+", values[f].casefold()))
        if hit := sorted(words & NOT_INDEPENDENT):
            problems.append(f"{f} names {', '.join(hit)}: not independently verified")
    if problems:
        raise CatalogueError(f"verification manifest: {'; '.join(problems)}")
    return {**values, "file_sha256": values["file_sha256"].casefold()}
