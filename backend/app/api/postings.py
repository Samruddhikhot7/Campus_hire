"""Job postings: versioned. Admin editors create and edit; everyone signed in can read.

A posting has a stable `posting_id`; every PUT adds a version row and moves `is_current` to it,
so a similarity result always points at the exact text and skills it was computed on.
DELETE archives the current version (history is kept). Students see open postings only.

Descriptions are entered by the placement office as supplied by the company. This service
never writes or generates job descriptions (CLAUDE.md rule 8).
"""

import uuid
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Query, Response, status
from sqlalchemy import Select, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import (
    AdminDep,
    DbDep,
    EditorDep,
    MlClientDep,
    PageDep,
    Principal,
    PrincipalDep,
    paginate,
)
from app.core.problems import ProblemError
from app.core.threshold import SIMILARITY_THRESHOLD
from app.db.models import Company, JobPosting, PostingSkill, Skill
from app.schemas.postings import (
    ExtractSkillsIn,
    ExtractSkillsOut,
    PostingIn,
    PostingOut,
    PostingSkillOut,
    PostingSummary,
    PostingUpdate,
    SkillProposal,
)
from app.services import audit
from app.services.ml_client import MlServiceError
from app.services.taxonomy import db_taxonomy

router = APIRouter(prefix="/postings", tags=["postings"])


def _out(p: JobPosting) -> PostingOut:
    return PostingOut(
        posting_id=p.posting_id,
        version_id=p.id,
        version=p.version,
        is_current=p.is_current,
        company=p.company.name,
        title=p.title,
        description=p.description,
        role_family=p.role_family,
        drive_date=p.drive_date,
        eligibility=p.eligibility or {},
        visible_to_students=p.visible_to_students,
        valid_until=p.valid_until,
        status=p.status,
        created_by=p.created_by,
        created_at=p.created_at,
        skills=sorted(
            (
                PostingSkillOut(
                    skill=s.skill.canonical_name,
                    category=s.skill.category,
                    requirement_type=s.requirement_type,
                    weight=s.weight,
                )
                for s in p.skills
            ),
            key=lambda s: (s.requirement_type != "mandatory", -s.weight, s.skill),
        ),
    )


def _query() -> Select[JobPosting]:
    return select(JobPosting).options(
        selectinload(JobPosting.company),
        selectinload(JobPosting.skills).selectinload(PostingSkill.skill),
    )


def visible_to_students(p: JobPosting) -> bool:
    return (
        p.status == "open"
        and p.visible_to_students
        and p.company.active
        and (p.valid_until is None or p.valid_until >= date.today())
    )


def current_posting(db: Session, posting_id: uuid.UUID, *, admin: bool) -> JobPosting:
    posting = db.scalar(_query().where(JobPosting.posting_id == posting_id, JobPosting.is_current))
    if posting is None or (not admin and not visible_to_students(posting)):
        raise ProblemError(404, "posting_not_found", "Posting not found")
    return posting


def _company(db: Session, name: str) -> Company:
    company = db.scalar(select(Company).where(Company.name == name.strip()))
    if company is None:
        company = Company(id=uuid.uuid4(), name=name.strip())
        db.add(company)
        db.flush()
    return company


def _skill_rows(db: Session, body: PostingIn, version_id: uuid.UUID) -> list[PostingSkill]:
    names = [s.skill for s in body.skills]
    if len(set(names)) != len(names):
        raise ProblemError(422, "duplicate_skill", "A skill is listed twice")
    known = dict(db.execute(select(Skill.canonical_name, Skill.id)).all())
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ProblemError(
            422, "unknown_skill", "Skills must be canonical taxonomy names", unknown=unknown
        )
    return [
        PostingSkill(
            posting_version_id=version_id,
            skill_id=known[s.skill],
            requirement_type=s.requirement_type,
            weight=s.weight,
        )
        for s in body.skills
    ]


def _new_version(
    db: Session,
    body: PostingIn,
    posting_id: uuid.UUID,
    version: int,
    author: uuid.UUID,
    visible: bool,
) -> JobPosting:
    if body.match_threshold is not None and body.match_threshold != SIMILARITY_THRESHOLD:
        raise ProblemError(
            422,
            "threshold_fixed",
            "The similarity threshold is fixed",
            "It is 25 out of 100 (0.25) for every posting and cannot be changed.",
            threshold=SIMILARITY_THRESHOLD,
        )
    row = JobPosting(
        id=uuid.uuid4(),
        posting_id=posting_id,
        version=version,
        is_current=True,
        company_id=_company(db, body.company).id,
        title=body.title.strip(),
        description=body.description,
        role_family=body.role_family,
        drive_date=body.drive_date,
        eligibility=body.eligibility.model_dump(exclude_none=True),
        match_threshold=None,  # deprecated column, kept for history; never read
        visible_to_students=visible
        if body.visible_to_students is None
        else body.visible_to_students,
        valid_until=body.valid_until,
        status=body.status,
        created_by=author,
    )
    db.add(row)
    db.flush()
    db.add_all(_skill_rows(db, body, row.id))
    db.flush()
    return row


def _reload(db: Session, version_id: uuid.UUID) -> PostingOut:
    db.expire_all()
    return _out(db.scalars(_query().where(JobPosting.id == version_id)).one())


@router.get("")
def list_postings(
    db: DbDep,
    principal: PrincipalDep,
    response: Response,
    page: PageDep,
    include_closed: Annotated[bool, Query()] = False,
) -> list[PostingSummary]:
    """Students see only visible postings, read fresh on every request (never cached)."""
    query = _query().where(JobPosting.is_current)
    if not (principal.is_admin and include_closed):
        query = query.where(JobPosting.status == "open")
    rows = [
        p
        for p in db.scalars(query.order_by(JobPosting.created_at.desc()))
        if principal.is_admin or visible_to_students(p)
    ]
    response.headers["Cache-Control"] = "no-store"
    rows = paginate(response, rows, page)
    return [
        PostingSummary(
            posting_id=p.posting_id,
            version=p.version,
            company=p.company.name,
            title=p.title,
            role_family=p.role_family,
            drive_date=p.drive_date,
            visible_to_students=p.visible_to_students,
            valid_until=p.valid_until,
            status=p.status,
            n_skills=len(p.skills),
            created_at=p.created_at,
        )
        for p in rows
    ]


@router.get("/{posting_id}")
def get_posting(
    posting_id: uuid.UUID,
    db: DbDep,
    principal: PrincipalDep,
    response: Response,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> PostingOut:
    response.headers["Cache-Control"] = "no-store"
    if version is None:
        return _out(current_posting(db, posting_id, admin=principal.is_admin))
    if not principal.is_admin:
        raise ProblemError(403, "forbidden", "Admin role required for past versions")
    row = db.scalar(
        _query().where(JobPosting.posting_id == posting_id, JobPosting.version == version)
    )
    if row is None:
        raise ProblemError(404, "posting_not_found", "Posting version not found")
    return _out(row)


@router.get("/{posting_id}/versions")
def list_versions(posting_id: uuid.UUID, db: DbDep, _: AdminDep) -> list[PostingSummary]:
    """The version history (read-only for admin viewers)."""
    rows = list(
        db.scalars(_query().where(JobPosting.posting_id == posting_id).order_by(JobPosting.version))
    )
    if not rows:
        raise ProblemError(404, "posting_not_found", "Posting not found")
    return [
        PostingSummary(
            posting_id=p.posting_id,
            version=p.version,
            company=p.company.name,
            title=p.title,
            role_family=p.role_family,
            drive_date=p.drive_date,
            visible_to_students=p.visible_to_students,
            valid_until=p.valid_until,
            status=p.status,
            n_skills=len(p.skills),
            created_at=p.created_at,
        )
        for p in rows
    ]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_posting(body: PostingIn, response: Response, db: DbDep, editor: EditorDep) -> PostingOut:
    row = _new_version(db, body, uuid.uuid4(), 1, editor.id, visible=False)  # unpublished
    audit.record(db, editor, "posting.create", "posting", row.posting_id, detail={"version": 1})
    db.commit()
    response.headers["Location"] = f"/api/v1/postings/{row.posting_id}"
    return _reload(db, row.id)


@router.put("/{posting_id}")
def update_posting(
    posting_id: uuid.UUID, body: PostingUpdate, db: DbDep, editor: EditorDep
) -> PostingOut:
    current = current_posting(db, posting_id, admin=True)
    if body.base_version is not None and body.base_version != current.version:
        raise ProblemError(
            409,
            "version_conflict",
            "The posting changed since you loaded it",
            current_version=current.version,
        )
    current.is_current = False
    db.flush()
    row = _new_version(
        db, body, posting_id, current.version + 1, editor.id, visible=current.visible_to_students
    )
    audit.record(
        db, editor, "posting.update", "posting", posting_id, detail={"version": row.version}
    )
    db.commit()
    return _reload(db, row.id)


@router.delete("/{posting_id}", status_code=status.HTTP_204_NO_CONTENT)
def archive_posting(posting_id: uuid.UUID, db: DbDep, editor: EditorDep) -> Response:
    current = current_posting(db, posting_id, admin=True)
    current.status = "archived"
    audit.record(db, editor, "posting.archive", "posting", posting_id)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _set_visibility(
    db: Session, posting_id: uuid.UUID, editor: Principal, visible: bool
) -> PostingOut:
    """Publish or unpublish the current version in place: visibility is state, not content, so
    no new version is made and its matches stay current. Applications already made are kept."""
    current = current_posting(db, posting_id, admin=True)
    if visible and current.status == "archived":
        raise ProblemError(409, "posting_archived", "An archived posting cannot be published")
    if visible and current.status != "open":
        raise ProblemError(
            409,
            "posting_not_open",
            "Only an open posting can be published",
            posting_status=current.status,
        )
    if current.visible_to_students != visible:
        current.visible_to_students = visible
        action = "posting.publish" if visible else "posting.unpublish"
        audit.record(db, editor, action, "posting", posting_id, detail={"version": current.version})
        db.commit()
    return _reload(db, current.id)


@router.post("/{posting_id}/publish")
def publish_posting(posting_id: uuid.UUID, db: DbDep, editor: EditorDep) -> PostingOut:
    """Students can see and apply to the posting (admin editors only)."""
    return _set_visibility(db, posting_id, editor, visible=True)


@router.post("/{posting_id}/unpublish")
def unpublish_posting(posting_id: uuid.UUID, db: DbDep, editor: EditorDep) -> PostingOut:
    """Students no longer see it or apply; existing applications are kept (admin editors only)."""
    return _set_visibility(db, posting_id, editor, visible=False)


@router.post("/{posting_id}/extract-skills")
def extract_skills(
    posting_id: uuid.UUID,
    db: DbDep,
    editor: EditorDep,
    ml: MlClientDep,
    body: ExtractSkillsIn | None = None,
) -> ExtractSkillsOut:
    """Propose mandatory and preferred skills with weights. Nothing is saved."""
    current = current_posting(db, posting_id, admin=True)
    taxonomy = db_taxonomy(db)
    if taxonomy is None:
        raise ProblemError(409, "taxonomy_empty", "Import a skill taxonomy first")
    text = (body.text if body and body.text else None) or current.description
    try:
        out = ml.extract_skills(text, taxonomy)
    except MlServiceError as exc:
        raise ProblemError(503, exc.code, "ML service unavailable") from None
    return ExtractSkillsOut(
        posting_id=posting_id,
        version=current.version,
        taxonomy_version=out["taxonomy_version"],
        matcher_version=out["matcher_version"],
        proposals=[SkillProposal(**p) for p in out["proposals"]],
    )
