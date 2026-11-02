"""Similarity of a résumé to a posting: POST /matches (background job), GET /matches/{id}.

A student may match only their own parsed résumé against an open posting; an admin any. Each
POST computes afresh against the posting's current version and stores a new
similarity_results row, so earlier results stay as history. Every response carries the method,
model_version and whether the combination weights are validated.
"""

import logging
import uuid

from fastapi import APIRouter, Response, status

from app.api.deps import DbDep, MatchQueueDep, PrincipalDep
from app.api.postings import current_posting
from app.core.problems import ProblemError
from app.db.models import Job, Resume, SimilarityResult
from app.schemas.postings import MatchAccepted, MatchIn, MatchOut
from app.services.match_job import JOB_TYPE
from app.services.taxonomy import db_taxonomy

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/matches", tags=["matches"])


def _resume_for(db: DbDep, principal: PrincipalDep, resume_id: uuid.UUID) -> Resume:
    resume = db.get(Resume, resume_id)
    if resume is None or (not principal.is_admin and resume.student_id != principal.id):
        raise ProblemError(404, "resume_not_found", "Résumé not found")
    return resume


@router.post("", status_code=status.HTTP_202_ACCEPTED)
def create_match(
    body: MatchIn, response: Response, db: DbDep, principal: PrincipalDep, queue: MatchQueueDep
) -> MatchAccepted:
    resume = _resume_for(db, principal, body.resume_id)
    if resume.parse_status != "parsed":
        raise ProblemError(409, "resume_not_parsed", "The résumé has not been parsed")
    posting = current_posting(db, body.posting_id, admin=principal.is_admin)
    if db_taxonomy(db) is None:
        raise ProblemError(409, "taxonomy_empty", "No skill taxonomy has been imported")
    result = SimilarityResult(
        id=uuid.uuid4(),
        resume_id=resume.id,
        posting_id=posting.posting_id,
        posting_version_id=posting.id,
        status="queued",
        subscores={},
        requested_by=principal.id,
    )
    job = Job(
        id=uuid.uuid4(),
        type=JOB_TYPE,
        entity="similarity_result",
        entity_id=result.id,
        owner_id=principal.id,
        status="queued",
        attempts=0,
    )
    db.add_all([result, job])
    db.commit()
    try:
        queue.enqueue_match(job.id)
    except Exception as exc:
        logger.error("enqueue failed", extra={"job_id": str(job.id), "error": type(exc).__name__})
        job.status, job.error = "failed", "queue_unavailable"
        result.status, result.error = "failed", "queue_unavailable"
        db.commit()
        raise ProblemError(503, "queue_unavailable", "Match queue unavailable") from None
    match_url = f"/api/v1/matches/{result.id}"
    response.headers["Location"] = match_url
    return MatchAccepted(
        match_id=result.id,
        job_id=job.id,
        status=job.status,
        match_url=match_url,
        job_url=f"/api/v1/jobs/{job.id}",
    )


@router.get("/{match_id}")
def get_match(match_id: uuid.UUID, db: DbDep, principal: PrincipalDep) -> MatchOut:
    result = db.get(SimilarityResult, match_id)
    if result is None:
        raise ProblemError(404, "match_not_found", "Match not found")
    _resume_for(db, principal, result.resume_id)  # a student sees only their own résumé's matches
    sub = result.subscores or {}
    return MatchOut(
        match_id=result.id,
        resume_id=result.resume_id,
        posting_id=result.posting_id,
        posting_version_id=result.posting_version_id,
        status=result.status,
        error=result.error,
        method=result.method,
        model_version=result.model_version,
        weights_validated=result.weights_validated,
        score=result.score,
        signals=sub.get("signals"),
        weights={k: sub.get(k) for k in ("weights", "weights_used", "weights_source")}
        if sub
        else None,
        taxonomy_version=result.taxonomy_version,
        created_at=result.created_at,
        finished_at=result.finished_at,
    )
