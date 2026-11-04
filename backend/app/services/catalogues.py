"""Load a verified recommendation catalogue into the skills table (ml/recommend/catalogues.py).

    python -m app.services.catalogues prerequisites --verification-b64 <manifest> < FILE
    python -m app.services.catalogues resources --verification-b64 <manifest> < FILE
    (make recommend-catalogues-import PREREQUISITES=... PREREQUISITES_VERIFICATION=... ...)

Every load needs a verification manifest bound to the file's SHA-256; it is stored with the load
in catalogue_imports.content. Each load replaces the column for every skill: a skill the file
does not name gets no prerequisites, or no resources.

Only a verified load counts. A load that is an inactive draft, or that has no manifest (loads
made before 2026-11-02), is ignored: recommendations are then ordered by priority only and say
so, and no resource is shown. skills.prerequisites holds only the edges of the latest verified
load: a taxonomy import never writes it from the taxonomy file's own prerequisite column, and
re-applies the latest verified load, or clears the column when there is none
(app/services/taxonomy.py).
"""

import argparse
import base64
import binascii
import json
import sys
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CatalogueImport, Skill
from app.db.session import get_sessionmaker
from ml.recommend.catalogues import (
    CatalogueError,
    check_verification,
    is_inactive_draft,
    parse_prerequisites,
    parse_resources,
    sha256,
)


def _usable(row: CatalogueImport) -> bool:
    return not is_inactive_draft(row.file_sha256) and bool((row.content or {}).get("verification"))


def latest(db: Session, kind: str) -> CatalogueImport | None:
    """The latest verified load of a kind. A newer draft or unverified load hides nothing behind
    it: it counts as no load at all, so the catalogue is then inactive."""
    row = db.scalar(
        select(CatalogueImport)
        .where(CatalogueImport.kind == kind)
        .order_by(CatalogueImport.imported_at.desc())
        .limit(1)
    )
    return row if row is not None and _usable(row) else None


def resources_active(db: Session) -> bool:
    """skills.resources may be read only when the latest resources load is verified."""
    return latest(db, "resources") is not None


def _skills(db: Session) -> dict[str, Skill]:
    return {s.canonical_name: s for s in db.scalars(select(Skill))}


def _apply_prerequisites(skills: dict[str, Skill], graph: dict[str, list[str]]) -> None:
    for name, row in skills.items():
        row.prerequisites = [skills[p].id for p in graph.get(name, []) if p in skills]


def import_prerequisites(
    db: Session, data: bytes, verification: dict[str, Any], today: date | None = None
) -> dict[str, Any]:
    skills = _skills(db)
    graph = parse_prerequisites(data, set(skills))  # refuses an inactive draft first
    verified = check_verification(verification, data, "prerequisites", today or date.today())
    _apply_prerequisites(skills, graph)
    n = sum(len(v) for v in graph.values())
    db.add(
        CatalogueImport(
            kind="prerequisites",
            file_sha256=sha256(data),
            rows=n,
            content={"prerequisites": graph, "verification": verified},
        )
    )
    db.flush()
    return {"kind": "prerequisites", "edges": n, "skills": len(graph)}


def reapply_prerequisites(db: Session) -> None:
    """After a taxonomy import: put the latest verified load back (skills it named that the
    taxonomy no longer has are skipped), or clear every skill's prerequisites when there is
    none."""
    loaded = latest(db, "prerequisites")
    _apply_prerequisites(_skills(db), loaded.content["prerequisites"] if loaded else {})
    db.flush()


def import_resources(
    db: Session, data: bytes, verification: dict[str, Any], today: date | None = None
) -> dict[str, Any]:
    skills = _skills(db)
    catalogue = parse_resources(data, set(skills))  # refuses a draft and UNREVIEWED rows first
    verified = check_verification(verification, data, "resources", today or date.today())
    for name, row in skills.items():
        row.resources = catalogue.get(name, [])
    n = sum(len(v) for v in catalogue.values())
    db.add(
        CatalogueImport(
            kind="resources",
            file_sha256=sha256(data),
            rows=n,
            content={"skills": sorted(catalogue), "verification": verified},
        )
    )
    db.flush()
    return {"kind": "resources", "resources": n, "skills": len(catalogue)}


def prerequisites(db: Session) -> dict[str, list[str]] | None:
    """skill -> prerequisite names from skills.prerequisites, or None when no verified
    prerequisites load exists."""
    if latest(db, "prerequisites") is None:
        return None
    rows = list(db.scalars(select(Skill)))
    names = {r.id: r.canonical_name for r in rows}
    return {r.canonical_name: [names[p] for p in r.prerequisites if p in names] for r in rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load a verified recommendation catalogue (stdin)")
    parser.add_argument("kind", choices=["prerequisites", "resources"])
    parser.add_argument(
        "--verification-b64",
        help="the verification manifest JSON, base64-encoded (docs/catalogue_verification_schema"
        ".json)",
    )
    args = parser.parse_args(argv)
    if not args.verification_b64:
        print(
            "refused: a verification manifest is required (docs/catalogue_verification_schema"
            ".json); nothing was loaded",
            file=sys.stderr,
        )
        return 2
    try:
        manifest = json.loads(base64.b64decode(args.verification_b64, validate=True))
    except (binascii.Error, ValueError):
        print("refused: the verification manifest is not base64-encoded JSON", file=sys.stderr)
        return 2
    if not isinstance(manifest, dict):
        print("refused: the verification manifest must be a JSON object", file=sys.stderr)
        return 2
    data = sys.stdin.buffer.read()
    try:
        with get_sessionmaker()() as session:
            load = import_prerequisites if args.kind == "prerequisites" else import_resources
            summary = load(session, data, manifest)
            session.commit()
    except CatalogueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
