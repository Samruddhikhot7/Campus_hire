"""Skill taxonomy: list for everyone signed in, import for admin editors."""

import logging

from fastapi import APIRouter, UploadFile
from sqlalchemy import select

from app.api.deps import DbDep, EditorDep, PrincipalDep
from app.core.problems import ProblemError
from app.db.models import Skill
from app.schemas.postings import SkillOut, TaxonomyImportOut
from app.services import catalogues
from app.services.taxonomy import import_taxonomy
from ml.skills.taxonomy import TaxonomyError, parse_bytes

logger = logging.getLogger(__name__)
router = APIRouter(tags=["skills"])

MAX_TAXONOMY_BYTES = 2 * 1024 * 1024


@router.get("/skills")
def list_skills(db: DbDep, _: PrincipalDep) -> list[SkillOut]:
    rows = list(db.scalars(select(Skill).order_by(Skill.canonical_name)))
    verified = catalogues.prerequisites(db) or {}  # only a verified catalogue load is shown
    return [
        SkillOut(
            id=r.id,
            canonical_name=r.canonical_name,
            category=r.category,
            aliases=list(r.aliases),
            case_sensitive=r.case_sensitive,
            prerequisites=verified.get(r.canonical_name, []),
        )
        for r in rows
    ]


@router.post("/admin/skills/import")
def import_skills(file: UploadFile, db: DbDep, editor: EditorDep) -> TaxonomyImportOut:
    """Upload a taxonomy as CSV or JSON (ml/skills/taxonomy.py). Upserts by canonical name."""
    data = file.file.read(MAX_TAXONOMY_BYTES + 1)
    if len(data) > MAX_TAXONOMY_BYTES:
        raise ProblemError(413, "file_too_large", "Taxonomy file too large")
    try:
        summary = import_taxonomy(db, parse_bytes(data, file.filename or ""))
    except TaxonomyError as exc:
        db.rollback()
        raise ProblemError(422, "invalid_taxonomy", "Taxonomy rejected", str(exc)) from None
    db.commit()
    logger.info("taxonomy imported", extra={"version": summary["version"], "by": str(editor.id)})
    return TaxonomyImportOut(**summary)
