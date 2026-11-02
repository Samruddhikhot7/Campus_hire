"""Résumé upload, read, profile confirmation and deletion. A student sees only their own rows."""

import hashlib
import logging
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Header, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.deps import DbDep, QueueDep, SettingsDep, StoreDep, StudentDep
from app.core.problems import ProblemError
from app.db.models import Job, ProfileItem, Resume, ResumeSkill, Skill
from app.schemas.resumes import (
    ProfileItemOut,
    ProfileOut,
    ProfilePatch,
    ProfileSkillOut,
    ResumeDetail,
    ResumeOut,
    SectionOut,
    UploadAccepted,
)
from app.services import idempotency
from app.services.parsing_job import JOB_TYPE
from ml.parsing.profile_fields import ALLOWED_FIELDS, validate_field_value
from ml.parsing.validation import (
    FileRejectedError,
    FileType,
    RejectCode,
    file_type_from_name,
    validate_upload,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/resumes", tags=["resumes"])

PDF_ONLY = "upload your résumé as a PDF file"
_REJECT_STATUS = {
    RejectCode.TOO_LARGE: status.HTTP_413_CONTENT_TOO_LARGE,
    RejectCode.UNSUPPORTED_TYPE: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    RejectCode.TYPE_MISMATCH: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
}


def _own_resume(db: DbDep, student_id: uuid.UUID, resume_id: uuid.UUID) -> Resume:
    resume = db.get(Resume, resume_id)
    # Someone else's résumé is reported as missing, not as forbidden.
    if resume is None or resume.student_id != student_id:
        raise ProblemError(404, "resume_not_found", "Résumé not found")
    return resume


@router.post("", status_code=status.HTTP_202_ACCEPTED)
def upload_resume(
    file: UploadFile,
    response: Response,
    db: DbDep,
    student_id: StudentDep,
    store: StoreDep,
    queue: QueueDep,
    settings: SettingsDep,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> UploadAccepted:
    """Upload a PDF résumé (max 5 MB); any other type is refused with 415. Parsing runs as a
    background job. Send an Idempotency-Key header to make a retried upload return the first
    answer. The parser itself keeps DOCX and TXT for the college import and its evaluation."""
    if (seen := idempotency.replay(db, student_id, idempotency_key, "/resumes")) is not None:
        response.headers["Location"] = seen.response["job_url"]
        return UploadAccepted.model_validate(seen.response)
    data = file.file.read(settings.max_upload_bytes + 1)
    try:
        if file_type_from_name(file.filename or "") is not FileType.PDF:
            raise FileRejectedError(RejectCode.UNSUPPORTED_TYPE, PDF_ONLY)
        checked = validate_upload(file.filename or "", data, settings.max_upload_bytes)
    except FileRejectedError as exc:
        raise ProblemError(
            _REJECT_STATUS.get(exc.code, status.HTTP_422_UNPROCESSABLE_CONTENT),
            exc.code.value,
            "File rejected",
            exc.detail,
        ) from None

    sha256 = hashlib.sha256(data).hexdigest()
    existing = db.scalar(
        select(Resume.id).where(Resume.student_id == student_id, Resume.sha256 == sha256)
    )
    if existing is not None:
        raise ProblemError(
            409, "duplicate_resume", "This file was already uploaded", resume_id=str(existing)
        )

    resume = Resume(
        id=uuid.uuid4(),
        student_id=student_id,
        file_type=checked.file_type.value,
        size_bytes=checked.size,
        sha256=sha256,
        parse_status="queued",
        parse_warnings=[],
    )
    job = Job(
        id=uuid.uuid4(),
        type=JOB_TYPE,
        entity="resume",
        entity_id=resume.id,
        owner_id=student_id,
        status="queued",
        attempts=0,
    )
    # The original file name is not kept: it often contains the student's name.
    resume.file_uri = store.save(f"{student_id}/{resume.id}", data)
    db.add_all([resume, job])
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        store.delete(resume.file_uri)
        raise ProblemError(409, "duplicate_resume", "This file was already uploaded") from None

    try:
        queue.enqueue_parse(job.id)
    except Exception as exc:
        logger.error("enqueue failed", extra={"job_id": str(job.id), "error": type(exc).__name__})
        job.status, job.error = "failed", "queue_unavailable"
        resume.parse_status, resume.parse_error = "failed", "queue_unavailable"
        db.commit()
        raise ProblemError(503, "queue_unavailable", "Parsing queue unavailable") from None

    job_url = f"/api/v1/jobs/{job.id}"
    response.headers["Location"] = job_url
    accepted = UploadAccepted(
        resume_id=resume.id,
        job_id=job.id,
        status=job.status,
        job_url=job_url,
        events_url=f"{job_url}/events",
    )
    idempotency.remember(
        db, student_id, idempotency_key, "/resumes", 202, accepted.model_dump(mode="json")
    )
    return accepted


@router.get("")
def list_resumes(db: DbDep, student_id: StudentDep) -> list[ResumeOut]:
    rows = db.scalars(
        select(Resume).where(Resume.student_id == student_id).order_by(Resume.created_at.desc())
    )
    return [ResumeOut.model_validate(r) for r in rows]


@router.get("/{resume_id}")
def get_resume(resume_id: uuid.UUID, db: DbDep, student_id: StudentDep) -> ResumeDetail:
    resume = _own_resume(db, student_id, resume_id)
    detail = ResumeDetail.model_validate(resume)
    if resume.text is not None:
        detail.language = resume.text.language
        detail.extraction_method = resume.text.extraction_method
        detail.text_masked = resume.text.text_masked
    detail.sections = [SectionOut.model_validate(s) for s in resume.sections]
    return detail


def _profile(db: DbDep, resume: Resume) -> ProfileOut:
    skills = db.execute(
        select(ResumeSkill, Skill)
        .join(Skill, Skill.id == ResumeSkill.skill_id)
        .where(ResumeSkill.resume_id == resume.id)
        .order_by(Skill.canonical_name)
    ).all()
    return ProfileOut(
        resume_id=resume.id,
        parse_status=resume.parse_status,
        items=[ProfileItemOut.model_validate(i) for i in resume.items],
        skills=[
            ProfileSkillOut(
                skill=skill.canonical_name,
                category=skill.category,
                source=rs.source,
                evidence_span=rs.evidence_span,
                confirmed_by_student=rs.confirmed_by_student,
                confirmed_at=rs.confirmed_at,
            )
            for rs, skill in skills
        ],
    )


def _patch_skills(db: DbDep, resume: Resume, body: ProfilePatch, now: datetime) -> None:
    if not body.skills:
        return
    names = [s.skill for s in body.skills]
    known = {
        s.canonical_name: s
        for s in db.scalars(select(Skill).where(Skill.canonical_name.in_(names)))
    }
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise ProblemError(
            422, "unknown_skill", "Skills must be canonical taxonomy names", unknown=unknown
        )
    held = {
        rs.skill_id: rs
        for rs in db.scalars(select(ResumeSkill).where(ResumeSkill.resume_id == resume.id))
    }
    for patch in body.skills:
        skill = known[patch.skill]
        row = held.get(skill.id)
        if patch.remove:
            if row is not None:
                db.delete(row)
                del held[skill.id]
            continue
        if row is None:
            row = ResumeSkill(
                resume_id=resume.id,
                skill_id=skill.id,
                evidence_span="",
                surface=skill.canonical_name,
                match_type="student",
                confidence=1.0,
                source="student",
            )
            db.add(row)
            held[skill.id] = row
        row.confirmed_by_student = True
        row.confirmed_at = now


@router.get("/{resume_id}/profile")
def get_profile(resume_id: uuid.UUID, db: DbDep, student_id: StudentDep) -> ProfileOut:
    return _profile(db, _own_resume(db, student_id, resume_id))


def _check_fields(item_type: str, fields: dict[str, Any]) -> None:
    allowed = ALLOWED_FIELDS[item_type]
    unknown = sorted(set(fields) - allowed)
    if unknown:
        raise ProblemError(
            422,
            "field_not_allowed",
            "Field not allowed for this item type",
            f"{item_type} accepts: {', '.join(sorted(allowed))}",
            fields=unknown,
        )
    for name, value in fields.items():
        if value is not None and (error := validate_field_value(name, value)):
            raise ProblemError(422, "invalid_field_value", "Invalid field value", error)


def _apply_edits(item: ProfileItem, edits: dict[str, Any], now: datetime) -> None:
    data = deepcopy(item.data)  # a new object, so SQLAlchemy sees the JSONB change
    fields: dict[str, Any] = data.setdefault("fields", {})
    for name, value in edits.items():
        if value is None:
            fields.pop(name, None)
        else:
            fields[name] = {
                "value": value,
                "match_type": "student",
                "confidence": 1.0,
                "flagged": False,
            }
    item.data = data
    item.confidence = min((f["confidence"] for f in fields.values()), default=1.0)
    # Confirmation is the student's review: nothing stays flagged once they have confirmed it.
    item.flagged = False
    item.confirmed_by_student = True
    item.confirmed_at = now


@router.patch("/{resume_id}/profile")
def patch_profile(
    resume_id: uuid.UUID, body: ProfilePatch, db: DbDep, student_id: StudentDep
) -> ProfileOut:
    """Confirm, edit, add or remove profile items and skills. Every item or skill listed is
    marked confirmed_by_student. Academic values on education items are
    stored as stated on the résumé (unverified)."""
    resume = _own_resume(db, student_id, resume_id)
    if resume.parse_status != "parsed":
        raise ProblemError(409, "resume_not_parsed", "The résumé has not been parsed yet")
    by_id = {item.id: item for item in resume.items}
    now = datetime.now(UTC)
    next_ordinal = max((i.ordinal for i in resume.items), default=-1) + 1

    for patch in body.items:
        if patch.id is None:
            if patch.item_type is None or not patch.fields or patch.remove:
                raise ProblemError(422, "invalid_new_item", "A new item needs item_type and fields")
            _check_fields(patch.item_type, patch.fields)
            item = ProfileItem(
                resume_id=resume.id,
                ordinal=next_ordinal,
                item_type=patch.item_type,
                data={"fields": {}, "source_section": "student", "span": None},
                confidence=1.0,
                flagged=False,
            )
            next_ordinal += 1
            _apply_edits(item, patch.fields, now)
            resume.items.append(item)
            continue

        existing = by_id.get(patch.id)
        if existing is None:
            raise ProblemError(
                404, "item_not_found", "Profile item not found", item_id=str(patch.id)
            )
        if patch.item_type is not None and patch.item_type != existing.item_type:
            raise ProblemError(422, "item_type_immutable", "item_type cannot be changed")
        if patch.remove:
            resume.items.remove(existing)
            continue
        _check_fields(existing.item_type, patch.fields)
        _apply_edits(existing, patch.fields, now)

    _patch_skills(db, resume, body, now)
    db.commit()
    db.refresh(resume)
    return _profile(db, resume)


@router.delete("/{resume_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_resume(
    resume_id: uuid.UUID, db: DbDep, student_id: StudentDep, store: StoreDep
) -> Response:
    """Delete the résumé, its text, sections, profile items and stored file."""
    resume = _own_resume(db, student_id, resume_id)
    uri = resume.file_uri
    db.delete(resume)
    db.commit()
    if uri:
        store.delete(uri)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
