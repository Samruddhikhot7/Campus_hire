"""The skill taxonomy in the database: read it, import a file into it.

Import is an upsert by canonical name. The merged result (skills already stored plus the file)
is validated as one taxonomy before anything is written, so an alias in the file cannot
collide with a stored skill. Stored skills missing from the file are kept (postings may use
them) and reported.

    python -m app.services.taxonomy import FILE      (make taxonomy-import FILE=...)
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Skill
from app.db.session import get_sessionmaker
from ml.skills.taxonomy import (
    Taxonomy,
    TaxonomyError,
    load_taxonomy,
    parse_bytes,
    parse_taxonomy,
)


def _records(rows: list[Skill]) -> list[dict[str, Any]]:
    names = {r.id: r.canonical_name for r in rows}
    return [
        {
            "canonical_name": r.canonical_name,
            "category": r.category,
            "aliases": list(r.aliases),
            "prerequisites": [names[p] for p in r.prerequisites if p in names],
            "case_sensitive": r.case_sensitive,
        }
        for r in rows
    ]


def db_taxonomy(session: Session) -> Taxonomy | None:
    rows = list(session.scalars(select(Skill)))
    return parse_taxonomy(_records(rows)) if rows else None


def import_taxonomy(session: Session, incoming: Taxonomy) -> dict[str, Any]:
    stored = {s.canonical_name: s for s in session.scalars(select(Skill))}
    merged = {r["canonical_name"]: r for r in _records(list(stored.values()))}
    merged.update({s.canonical_name: s.to_dict() for s in incoming.skills})
    result = parse_taxonomy(list(merged.values()))  # raises TaxonomyError

    created = updated = unchanged = 0
    for skill in incoming.skills:
        row = stored.get(skill.canonical_name)
        values = {
            "category": skill.category,
            "aliases": list(skill.aliases),
            "case_sensitive": skill.case_sensitive,
        }
        if row is None:
            row = Skill(
                canonical_name=skill.canonical_name, prerequisites=[], resources=[], **values
            )
            session.add(row)
            stored[skill.canonical_name] = row
            created += 1
        elif any(getattr(row, k) != v for k, v in values.items()):
            for k, v in values.items():
                setattr(row, k, v)
            updated += 1
        else:
            unchanged += 1
    session.flush()
    for skill in incoming.skills:
        row = stored[skill.canonical_name]
        prereqs = [stored[p].id for p in skill.prerequisites]
        if list(row.prerequisites) != prereqs:
            row.prerequisites = prereqs
        row.taxonomy_ref = result.version
    session.flush()
    from app.services.catalogues import reapply_prerequisites

    reapply_prerequisites(session)  # prerequisites.csv, when loaded, wins over the taxonomy file
    return {
        "version": result.version,
        "skills": len(result.skills),
        "created": created,
        "updated": updated,
        "unchanged": unchanged,
        "kept_not_in_file": sorted(set(stored) - {s.canonical_name for s in incoming.skills}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import a skill taxonomy file into the database")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("import")
    cmd.add_argument("file", help="a .csv or .json file, or - for stdin (with --format)")
    cmd.add_argument("--format", choices=["csv", "json"], help="needed when reading stdin")
    args = parser.parse_args(argv)
    try:
        if args.file == "-":
            incoming = parse_bytes(sys.stdin.buffer.read(), f"stdin.{args.format or 'csv'}")
        else:
            incoming = load_taxonomy(Path(args.file))
        with get_sessionmaker()() as session:
            summary = import_taxonomy(session, incoming)
            session.commit()
    except TaxonomyError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
