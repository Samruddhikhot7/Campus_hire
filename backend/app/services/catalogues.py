"""Load the curated recommendation catalogues into the skills table (ml/recommend/catalogues.py).

    python -m app.services.catalogues prerequisites < data/taxonomy/prerequisites.csv
    python -m app.services.catalogues resources < data/taxonomy/resources.csv
    (make recommend-catalogues-import)

Each load replaces the column for every skill: a skill the file does not name gets no
prerequisites, or no resources. The load is recorded in catalogue_imports with the file's
SHA-256; until a prerequisites.csv load exists, recommendations are ordered by priority only and
say so. A taxonomy import rewrites skills.prerequisites from the taxonomy file, so the latest
prerequisites.csv load is applied again after it (app/services/taxonomy.py).
"""

import argparse
import hashlib
import sys
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CatalogueImport, Skill
from app.db.session import get_sessionmaker
from ml.recommend.catalogues import CatalogueError, parse_prerequisites, parse_resources


def latest(db: Session, kind: str) -> CatalogueImport | None:
    return db.scalar(
        select(CatalogueImport)
        .where(CatalogueImport.kind == kind)
        .order_by(CatalogueImport.imported_at.desc())
        .limit(1)
    )


def _skills(db: Session) -> dict[str, Skill]:
    return {s.canonical_name: s for s in db.scalars(select(Skill))}


def _apply_prerequisites(skills: dict[str, Skill], graph: dict[str, list[str]]) -> None:
    for name, row in skills.items():
        row.prerequisites = [skills[p].id for p in graph.get(name, []) if p in skills]


def import_prerequisites(db: Session, data: bytes) -> dict[str, Any]:
    skills = _skills(db)
    graph = parse_prerequisites(data, set(skills))
    _apply_prerequisites(skills, graph)
    n = sum(len(v) for v in graph.values())
    db.add(
        CatalogueImport(
            kind="prerequisites",
            file_sha256=hashlib.sha256(data).hexdigest(),
            rows=n,
            content={"prerequisites": graph},
        )
    )
    db.flush()
    return {"kind": "prerequisites", "edges": n, "skills": len(graph)}


def reapply_prerequisites(db: Session) -> None:
    """After a taxonomy import: put the latest prerequisites.csv back (skills it named that the
    taxonomy no longer has are skipped)."""
    loaded = latest(db, "prerequisites")
    if loaded is not None:
        _apply_prerequisites(_skills(db), loaded.content["prerequisites"])
        db.flush()


def import_resources(db: Session, data: bytes) -> dict[str, Any]:
    skills = _skills(db)
    catalogue = parse_resources(data, set(skills))
    for name, row in skills.items():
        row.resources = catalogue.get(name, [])
    n = sum(len(v) for v in catalogue.values())
    db.add(
        CatalogueImport(
            kind="resources",
            file_sha256=hashlib.sha256(data).hexdigest(),
            rows=n,
            content={"skills": sorted(catalogue)},
        )
    )
    db.flush()
    return {"kind": "resources", "resources": n, "skills": len(catalogue)}


def prerequisites(db: Session) -> dict[str, list[str]] | None:
    """skill -> prerequisite names from skills.prerequisites, or None when prerequisites.csv has
    not been loaded."""
    if latest(db, "prerequisites") is None:
        return None
    rows = list(db.scalars(select(Skill)))
    names = {r.id: r.canonical_name for r in rows}
    return {r.canonical_name: [names[p] for p in r.prerequisites if p in names] for r in rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load a curated recommendation catalogue (stdin)")
    parser.add_argument("kind", choices=["prerequisites", "resources"])
    args = parser.parse_args(argv)
    data = sys.stdin.buffer.read()
    try:
        with get_sessionmaker()() as session:
            load = import_prerequisites if args.kind == "prerequisites" else import_resources
            summary = load(session, data)
            session.commit()
    except CatalogueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
