"""The two curated catalogues behind the recommendations, maintained by the placement office and
faculty. Standard library only. Neither is ever generated: rows that name a skill outside the
taxonomy, or a link that is not http(s), are refused, not repaired.

  data/taxonomy/prerequisites.csv   skill,prerequisite        one edge per row
  data/taxonomy/resources.csv       skill,title,provider,url,hours,cost,reviewer
                                    cost is "free" or "paid"; hours may be empty

Both use canonical skill names. Loaded into skills.prerequisites and skills.resources by
`make recommend-catalogues-import` (app/services/catalogues.py).
"""

import csv
import io
from collections.abc import Iterable
from typing import Any

PREREQUISITE_COLUMNS = ("skill", "prerequisite")
RESOURCE_COLUMNS = ("skill", "title", "provider", "url", "hours", "cost", "reviewer")
REQUIRED_RESOURCE_FIELDS = ("skill", "title", "provider", "url", "cost", "reviewer")
COSTS = ("free", "paid")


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
