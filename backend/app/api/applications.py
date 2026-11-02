"""Student applications (app/services/applications.py).

POST /applications                   {posting_id}: apply to a published posting; 201 with the
                                     application, its analysis queued (or linked)
GET  /applications                   the student's own applications (paginated), newest first
GET  /applications/{id}              one application: the latest analysis in full and every
                                     analysis in its history, failed ones included
POST /applications/{id}/reanalyse    a new analysis of the latest résumé against the posting's
                                     current version

Students only, and only their own: another student's application is reported as missing.
Applying needs active consent, a parsed résumé and a fully confirmed profile.
"""

import uuid
from typing import Any

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import (
    AnalysisQueueDep,
    DbDep,
    ExplainQueueDep,
    PageDep,
    PrincipalDep,
    RecommendQueueDep,
    SettingsDep,
    paginate,
)
from app.api.postings import current_posting, visible_to_students
from app.core.problems import ProblemError
from app.db.models import StudentApplication
from app.services import analyses, audit, consent
from app.services import applications as svc

router = APIRouter(prefix="/applications", tags=["applications"])


class ApplicationIn(BaseModel):
    posting_id: uuid.UUID


def _student(db: DbDep, principal: PrincipalDep, settings: SettingsDep) -> None:
    if principal.is_admin:
        raise ProblemError(403, "forbidden", "Student role required")
    if not consent.active(db, principal.id, settings.consent_policy_version):
        raise ProblemError(
            409,
            "consent_required",
            "Active consent is required",
            f"POST /api/v1/me/consents for policy {settings.consent_policy_version}",
        )


def _accepted(out: dict[str, Any], analysis_id: uuid.UUID, status: int) -> JSONResponse:
    url = f"/api/v1/analyses/{analysis_id}"
    return JSONResponse(
        status_code=status,
        content={**out, "analysis_url": url},
        headers={"Location": f"/api/v1/applications/{out['application_id']}"},
    )


@router.post("", response_model=None, responses={201: {"description": "applied"}})
def apply(
    body: ApplicationIn,
    db: DbDep,
    principal: PrincipalDep,
    settings: SettingsDep,
    queue: AnalysisQueueDep,
) -> JSONResponse:
    _student(db, principal, settings)
    posting = current_posting(db, body.posting_id, admin=False)  # unpublished: 404
    application, row, created = svc.apply(db, principal.id, posting, queue)
    audit.record(
        db,
        principal,
        "application.create",
        "student_application",
        application.id,
        detail={"analysis_id": str(row.id), "analysis_created": created},
    )
    db.commit()
    return _accepted(svc.summary(db, application), row.id, 201)


@router.get("")
def list_applications(
    db: DbDep, principal: PrincipalDep, response: Response, page: PageDep
) -> list[dict[str, Any]]:
    if principal.is_admin:
        raise ProblemError(403, "forbidden", "Student role required")
    rows = list(
        db.scalars(
            select(StudentApplication)
            .where(StudentApplication.student_id == principal.id)
            .order_by(StudentApplication.applied_at.desc(), StudentApplication.id)
        )
    )
    return [svc.summary(db, r) for r in paginate(response, rows, page)]


@router.get("/{application_id}")
def get_application(
    application_id: uuid.UUID,
    db: DbDep,
    principal: PrincipalDep,
    settings: SettingsDep,
    recommend_queue: RecommendQueueDep,
    explain_queue: ExplainQueueDep,
) -> dict[str, Any]:
    if principal.is_admin:
        raise ProblemError(403, "forbidden", "Student role required")
    application = svc.own(db, principal.id, application_id)
    history = svc.linked_analyses(db, application)
    latest = next((a for a in history if a.id == application.latest_analysis_id), None)
    return {
        **svc.summary(db, application),
        "analysis": analyses.bundle(db, latest, settings, recommend_queue, explain_queue)
        if latest is not None
        else None,
        "history": [svc.analysis_summary(db, a) for a in history],
    }


@router.post("/{application_id}/reanalyse", response_model=None)
def reanalyse(
    application_id: uuid.UUID,
    db: DbDep,
    principal: PrincipalDep,
    settings: SettingsDep,
    queue: AnalysisQueueDep,
) -> JSONResponse:
    _student(db, principal, settings)
    application = svc.own(db, principal.id, application_id)
    posting = current_posting(db, application.posting_id, admin=True)
    if not visible_to_students(posting):
        raise ProblemError(409, "posting_not_open", "This posting is no longer open")
    row, created = svc.reanalyse(db, application, posting, queue)
    audit.record(
        db,
        principal,
        "application.reanalyse",
        "student_application",
        application.id,
        detail={"analysis_id": str(row.id), "analysis_created": created},
    )
    db.commit()
    return _accepted(svc.summary(db, application), row.id, 202 if created else 200)
