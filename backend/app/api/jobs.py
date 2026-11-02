"""Background-job status: GET /jobs/{id} and a server-sent event stream."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.api.deps import DbDep, PrincipalDep
from app.core.problems import ProblemError
from app.db.models import TERMINAL_JOB_STATUSES, Job
from app.db.session import get_sessionmaker
from app.schemas.resumes import JobOut

router = APIRouter(prefix="/jobs", tags=["jobs"])

POLL_SECONDS = 1.0
HEARTBEAT_SECONDS = 15.0
MAX_STREAM_SECONDS = 600.0


def _own_job(db: DbDep, owner_id: uuid.UUID, job_id: uuid.UUID) -> Job:
    job = db.get(Job, job_id)
    if job is None or job.owner_id != owner_id:
        raise ProblemError(404, "job_not_found", "Job not found")
    return job


@router.get("/{job_id}")
def get_job(job_id: uuid.UUID, db: DbDep, principal: PrincipalDep) -> JobOut:
    return JobOut.model_validate(_own_job(db, principal.id, job_id))


def _load(job_id: uuid.UUID) -> JobOut | None:
    with get_sessionmaker()() as session:
        job = session.get(Job, job_id)
        return JobOut.model_validate(job) if job else None


async def job_events(job_id: uuid.UUID) -> AsyncIterator[str]:
    last: str | None = None
    since_sent = 0.0
    elapsed = 0.0
    while elapsed < MAX_STREAM_SECONDS:
        job = await run_in_threadpool(_load, job_id)
        if job is None:
            yield "event: deleted\ndata: {}\n\n"
            return
        payload = job.model_dump_json()
        if payload != last:
            last, since_sent = payload, 0.0
            yield f"event: status\ndata: {payload}\n\n"
            if job.status in TERMINAL_JOB_STATUSES:
                return
        elif since_sent >= HEARTBEAT_SECONDS:
            since_sent = 0.0
            yield ": keep-alive\n\n"
        await asyncio.sleep(POLL_SECONDS)
        since_sent += POLL_SECONDS
        elapsed += POLL_SECONDS
    yield f"event: timeout\ndata: {json.dumps({'job_id': str(job_id)})}\n\n"


@router.get("/{job_id}/events", response_class=StreamingResponse)
def stream_job(job_id: uuid.UUID, db: DbDep, principal: PrincipalDep) -> StreamingResponse:
    """Server-sent events: `status` on every change, ending at succeeded or failed."""
    _own_job(db, principal.id, job_id)  # ownership is checked before the stream opens
    return StreamingResponse(
        job_events(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
