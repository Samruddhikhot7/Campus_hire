"""The signed-in student: GET /me, GET /me/consents (the consent log), POST /me/consents (grant
or withdraw), GET /me/export (download my data), DELETE /me (a deletion request for the
placement office). Every change is in the consent log and the audit log."""

from typing import Any

from fastapi import APIRouter, Response, status
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import DbDep, PrincipalDep, SettingsDep
from app.core.problems import ProblemError
from app.db.models import (
    Analysis,
    Consent,
    DeletionRequest,
    ProfileItem,
    Resume,
    ResumeSkill,
    Skill,
    StudentApplication,
)
from app.services import audit, consent

router = APIRouter(tags=["me"])


class ConsentIn(BaseModel):
    granted: bool
    policy_version: str


def _student(principal: PrincipalDep) -> None:
    if principal.is_admin:
        raise ProblemError(403, "forbidden", "Student role required")


@router.get("/me")
def get_me(db: DbDep, principal: PrincipalDep, settings: SettingsDep) -> dict[str, Any]:
    row = consent.latest(db, principal.id) if not principal.is_admin else None
    return {
        "id": str(principal.id),
        "role": principal.role,
        "consent": {
            "active": consent.active(db, principal.id, settings.consent_policy_version)
            if not principal.is_admin
            else None,
            "policy_version": settings.consent_policy_version,
            "purposes": settings.consent_purposes,
            "latest": None
            if row is None
            else {
                "granted": row.granted,
                "policy_version": row.policy_version,
                "at": row.created_at.isoformat(),
            },
        },
    }


@router.post("/me/consents", status_code=status.HTTP_201_CREATED)
def post_consent(
    body: ConsentIn, db: DbDep, principal: PrincipalDep, settings: SettingsDep
) -> dict[str, Any]:
    _student(principal)
    if body.policy_version != settings.consent_policy_version:
        raise ProblemError(
            409,
            "policy_version_mismatch",
            "Consent must be to the current policy",
            current=settings.consent_policy_version,
        )
    db.add(
        Consent(student_id=principal.id, policy_version=body.policy_version, granted=body.granted)
    )
    audit.record(
        db,
        principal,
        "consent.grant" if body.granted else "consent.withdraw",
        "consent",
        principal.id,
    )
    db.commit()
    return {"granted": body.granted, "policy_version": body.policy_version}


def _consent_log(db: DbDep, principal: PrincipalDep) -> list[dict[str, Any]]:
    rows = db.scalars(
        select(Consent)
        .where(Consent.student_id == principal.id)
        .order_by(Consent.created_at.desc(), Consent.id.desc())
    )
    return [
        {"granted": r.granted, "policy_version": r.policy_version, "at": r.created_at.isoformat()}
        for r in rows
    ]


@router.get("/me/consents")
def get_consents(db: DbDep, principal: PrincipalDep) -> list[dict[str, Any]]:
    _student(principal)
    return _consent_log(db, principal)


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


@router.get("/me/export")
def export_me(db: DbDep, principal: PrincipalDep, response: Response) -> dict[str, Any]:
    """Everything stored about the signed-in student: résumé metadata, the profile as confirmed,
    skills, analyses with their stored stages, applications, the consent log and deletion
    requests."""
    _student(principal)
    resumes = list(
        db.scalars(
            select(Resume)
            .where(Resume.student_id == principal.id)
            .order_by(Resume.created_at.desc())
        )
    )
    out_resumes = []
    for r in resumes:
        items = db.scalars(
            select(ProfileItem).where(ProfileItem.resume_id == r.id).order_by(ProfileItem.ordinal)
        )
        skills = db.execute(
            select(Skill.canonical_name, ResumeSkill.source, ResumeSkill.confirmed_by_student)
            .join(ResumeSkill, ResumeSkill.skill_id == Skill.id)
            .where(ResumeSkill.resume_id == r.id)
            .order_by(Skill.canonical_name)
        ).all()
        out_resumes.append(
            {
                "id": str(r.id),
                "file_type": r.file_type,
                "size_bytes": r.size_bytes,
                "sha256": r.sha256,
                "parse_status": r.parse_status,
                "created_at": _iso(r.created_at),
                "profile_items": [
                    {
                        "item_type": i.item_type,
                        "data": i.data,
                        "confirmed_by_student": i.confirmed_by_student,
                    }
                    for i in items
                ],
                "skills": [
                    {"skill": n, "source": src, "confirmed_by_student": ok} for n, src, ok in skills
                ],
            }
        )
    analyses = db.scalars(
        select(Analysis)
        .where(Analysis.student_id == principal.id)
        .order_by(Analysis.created_at.desc())
    )
    deletions = db.scalars(
        select(DeletionRequest).where(DeletionRequest.student_id == principal.id)
    )
    applied = db.scalars(
        select(StudentApplication)
        .where(StudentApplication.student_id == principal.id)
        .order_by(StudentApplication.applied_at.desc())
    )
    audit.record(db, principal, "student.export", "student", principal.id)
    db.commit()
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Disposition"] = 'attachment; filename="my-data.json"'
    return {
        "id": str(principal.id),
        "resumes": out_resumes,
        "analyses": [
            {
                "analysis_id": str(a.id),
                "resume_id": str(a.resume_id),
                "posting_id": str(a.posting_id),
                "posting_version": a.posting_version,
                "status": a.status,
                "stages": a.stages,
                "application_id": str(a.application_id) if a.application_id else None,
                "threshold_policy": a.threshold_policy,
                "created_at": _iso(a.created_at),
            }
            for a in analyses
        ],
        "applications": [
            {
                "application_id": str(a.id),
                "posting_id": str(a.posting_id),
                "posting_version_id": str(a.posting_version_id),
                "resume_id": str(a.resume_id) if a.resume_id else None,
                "status": a.status,
                "latest_analysis_id": str(a.latest_analysis_id) if a.latest_analysis_id else None,
                "applied_at": _iso(a.applied_at),
            }
            for a in applied
        ],
        "consents": _consent_log(db, principal),
        "deletion_requests": [
            {"id": str(d.id), "status": d.status, "at": _iso(d.created_at)} for d in deletions
        ],
    }


@router.delete("/me", status_code=status.HTTP_202_ACCEPTED)
def delete_me(db: DbDep, principal: PrincipalDep) -> dict[str, Any]:
    _student(principal)
    row = DeletionRequest(student_id=principal.id, status="requested")
    db.add(row)
    audit.record(db, principal, "account.deletion_requested", "student", principal.id)
    db.commit()
    return {"deletion_request_id": str(row.id), "status": row.status}
