"""The analysis workflow (app/services/analyses.py).

POST /analyses                {resume_id, posting_id}: 202 and a queued analysis, or 200 with the
                              stored one for the same résumé version and posting version
GET  /analyses                the student's own analyses (paginated)
GET  /analyses/{id}           the bundle: every stage's status and payload
GET  /analyses/{id}/events    server-sent events: `stages` on every stage change
POST /analyses/{id}/explain   start the explanation (S5) of a ready outlook

Students only, and only their own: another student's analysis is reported as missing. An
analysis needs active consent and a fully confirmed profile.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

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
from app.api.postings import current_posting
from app.core.config import get_settings
from app.core.problems import ProblemError
from app.db.models import Analysis, Resume
from app.db.session import get_sessionmaker
from app.services import analyses as svc
from app.services import audit, consent

router = APIRouter(prefix="/analyses", tags=["analyses"])

POLL_SECONDS = 1.0
MAX_STREAM_SECONDS = 600.0
TERMINAL = {"ready", "failed", svc.SKIPPED, "available", "not_available", "below_threshold"}


class AnalysisIn(BaseModel):
    resume_id: uuid.UUID
    posting_id: uuid.UUID


def _student(principal: PrincipalDep) -> None:
    if principal.is_admin:
        raise ProblemError(403, "forbidden", "Student role required")


def _own(db: DbDep, principal: PrincipalDep, analysis_id: uuid.UUID) -> Analysis:
    row = db.get(Analysis, analysis_id)
    if row is None or row.student_id != principal.id:
        raise ProblemError(404, "analysis_not_found", "Analysis not found")
    return row


@router.post("", response_model=None, responses={202: {"description": "queued"}})
def create_analysis(
    body: AnalysisIn,
    db: DbDep,
    principal: PrincipalDep,
    settings: SettingsDep,
    queue: AnalysisQueueDep,
    recommend_queue: RecommendQueueDep,
    explain_queue: ExplainQueueDep,
) -> JSONResponse | dict[str, Any]:
    _student(principal)
    if not consent.active(db, principal.id, settings.consent_policy_version):
        raise ProblemError(
            409,
            "consent_required",
            "Active consent is required",
            f"POST /api/v1/me/consents for policy {settings.consent_policy_version}",
        )
    resume = db.get(Resume, body.resume_id)
    if resume is None or resume.student_id != principal.id:
        raise ProblemError(404, "resume_not_found", "Résumé not found")
    posting = current_posting(db, body.posting_id, admin=False)
    row, created = svc.create(db, resume, posting, principal.id, queue)
    if created:
        audit.record(db, principal, "analysis.create", "analysis", row.id)
        db.commit()
    out = svc.bundle(db, row, settings, recommend_queue, explain_queue)
    if created:
        location = f"/api/v1/analyses/{row.id}"
        return JSONResponse(status_code=202, content=out, headers={"Location": location})
    return out


@router.get("")
def list_analyses(
    db: DbDep, principal: PrincipalDep, response: Response, page: PageDep
) -> list[dict[str, Any]]:
    rows = list(
        db.scalars(
            select(Analysis)
            .where(Analysis.student_id == principal.id)
            .order_by(Analysis.created_at.desc())
        )
    )
    return [
        {
            "analysis_id": str(r.id),
            "status": r.status,
            "posting_id": str(r.posting_id),
            "posting_version": r.posting_version,
            "threshold_policy": r.threshold_policy,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in paginate(response, rows, page)
    ]


@router.get("/{analysis_id}")
def get_analysis(
    analysis_id: uuid.UUID,
    db: DbDep,
    principal: PrincipalDep,
    settings: SettingsDep,
    recommend_queue: RecommendQueueDep,
    explain_queue: ExplainQueueDep,
) -> dict[str, Any]:
    return svc.bundle(
        db, _own(db, principal, analysis_id), settings, recommend_queue, explain_queue
    )


@router.post("/{analysis_id}/explain", status_code=202)
def explain_analysis(
    analysis_id: uuid.UUID,
    db: DbDep,
    principal: PrincipalDep,
    settings: SettingsDep,
    recommend_queue: RecommendQueueDep,
    explain_queue: ExplainQueueDep,
) -> dict[str, Any]:
    row = _own(db, principal, analysis_id)
    svc.start_explanation(db, row, explain_queue)
    stage: dict[str, Any] = svc.bundle(db, row, settings, recommend_queue, explain_queue)["stages"][
        "explain"
    ]
    return stage


def _statuses(analysis_id: uuid.UUID) -> dict[str, Any] | None:
    with get_sessionmaker()() as session:
        row = session.get(Analysis, analysis_id)
        if row is None:
            return None
        b = svc.bundle(session, row, get_settings(), None, None)
        return {"status": b["status"], "stages": svc.stage_statuses(b)}


async def analysis_events(analysis_id: uuid.UUID) -> AsyncIterator[str]:
    last: str | None = None
    elapsed = 0.0
    while elapsed < MAX_STREAM_SECONDS:
        state = await run_in_threadpool(_statuses, analysis_id)
        if state is None:
            yield "event: deleted\ndata: {}\n\n"
            return
        payload = json.dumps(state, sort_keys=True)
        if payload != last:
            last = payload
            yield f"event: stages\ndata: {payload}\n\n"
            done = state["status"] in ("ready", "failed") and all(
                s in TERMINAL for s in state["stages"].values()
            )
            if done:
                return
        await asyncio.sleep(POLL_SECONDS)
        elapsed += POLL_SECONDS
    yield f"event: timeout\ndata: {json.dumps({'analysis_id': str(analysis_id)})}\n\n"


@router.get("/{analysis_id}/events", response_class=StreamingResponse)
def stream_analysis(
    analysis_id: uuid.UUID, db: DbDep, principal: PrincipalDep
) -> StreamingResponse:
    _own(db, principal, analysis_id)
    return StreamingResponse(
        analysis_events(analysis_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
