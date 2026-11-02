"""Background matching: POST /matches enqueues, the RQ worker calls ml-service /match.

Only masked text leaves the database: the résumé's sections (resume_sections.text, masked at
parse time) and the posting description. Retries follow the parse job: a transient failure
raises and RQ retries it; the final attempt marks the match failed with an error code.
"""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol

from rq import Queue, Retry, get_current_job

from app.core.config import Settings, get_settings
from app.core.redis import redis_from_settings
from app.core.threshold import score_100
from app.db.models import Job, JobPosting, Resume, SimilarityResult
from app.db.session import get_sessionmaker
from app.services.ml_client import HttpMlClient, MlClient, MlServiceError
from app.services.taxonomy import db_taxonomy

logger = logging.getLogger(__name__)

JOB_TYPE = "match"
JOB_FUNCTION = "app.services.match_job.run_match_job"


class MatchQueue(Protocol):
    def enqueue_match(self, job_id: uuid.UUID) -> None: ...


class RqMatchQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_match(self, job_id: uuid.UUID) -> None:
        queue = Queue(self.settings.rq_queue, connection=redis_from_settings(self.settings))
        queue.enqueue(
            JOB_FUNCTION,
            str(job_id),
            job_id=f"match-{job_id}",
            retry=Retry(
                max=self.settings.parse_max_retries, interval=self.settings.parse_retry_intervals
            ),
            job_timeout=self.settings.parse_job_timeout,
        )


def get_ml_client() -> MlClient:
    return HttpMlClient(get_settings())


def _now() -> datetime:
    return datetime.now(UTC)


def match_payload(resume: Resume, posting: JobPosting) -> dict[str, Any]:
    return {
        "resume_sections": [
            {"section_type": s.section_type, "text": s.text} for s in resume.sections
        ],
        "posting_text": posting.description,
        "posting_skills": [
            {
                "canonical_name": ps.skill.canonical_name,
                "weight": ps.weight,
                "requirement_type": ps.requirement_type,
            }
            for ps in posting.skills
        ],
    }


def match_stage(result: SimilarityResult) -> dict[str, Any]:
    sub = result.subscores or {}
    signals = sub.get("signals") or {}
    coverage = signals.get("coverage") or {}
    return {
        "match_id": str(result.id),
        "score": result.score,
        "score_100": score_100(result.score),
        "coverage": coverage.get("score"),
        "lexical": (signals.get("lexical") or {}).get("score"),
        "semantic": (signals.get("semantic") or {}).get("score"),
        "matched_skills": coverage.get("matched", []),
        "missing_skills": coverage.get("missing", []),
        "weights": sub.get("weights_used"),
        "weights_status": "validated" if result.weights_validated else "unvalidated",
        "model_version": result.model_version,
        "data_provenance": "not_applicable",  # pretrained and unsupervised: no outcome labels
    }


def run_match_job(job_id: str) -> None:
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.warning("match job not found", extra={"job_id": job_id})
            return
        result = session.get(SimilarityResult, job.entity_id) if job.entity_id else None
        if result is None:
            job.status, job.error, job.finished_at = "failed", "match_deleted", _now()
            session.commit()
            return
        job.status, result.status = "running", "running"
        job.attempts += 1
        job.started_at = job.started_at or _now()
        session.commit()
        result_id = result.id
        try:
            resume = session.get(Resume, result.resume_id)
            posting = session.get(JobPosting, result.posting_version_id)
            taxonomy = db_taxonomy(session)
            if resume is None or resume.parse_status != "parsed" or posting is None:
                raise _PermanentError("resume_not_parsed" if resume else "resume_deleted")
            if taxonomy is None:
                raise _PermanentError("taxonomy_empty")
            out = get_ml_client().match(match_payload(resume, posting), taxonomy)
            result.status = "succeeded"
            result.method = out["method"]
            result.score = out["score"]
            result.subscores = out
            result.model_version = out["model_version"]
            result.weights_validated = out["weights_validated"]
            result.taxonomy_version = out["taxonomy_version"]
            result.error = None
            job.status, job.error = "succeeded", None
            result.finished_at = job.finished_at = _now()
            session.commit()
            logger.info("match job finished", extra={"job_id": job_id, "attempt": job.attempts})
        except _PermanentError as exc:
            session.rollback()
            _fail(session, job_id, result_id, exc.code, final=True)
        except Exception as exc:
            session.rollback()
            code = exc.code if isinstance(exc, MlServiceError) else f"error_{type(exc).__name__}"
            rq_job = get_current_job()
            final = rq_job is None or not rq_job.retries_left
            _fail(session, job_id, result_id, code, final=final)
            raise


class _PermanentError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _fail(session: Any, job_id: str, result_id: uuid.UUID, code: str, *, final: bool) -> None:
    job = session.get(Job, uuid.UUID(job_id))
    result = session.get(SimilarityResult, result_id)
    if job is not None:
        job.status = "failed" if final else "retrying"
        job.error = code[:64]
        if final:
            job.finished_at = _now()
    if result is not None and final:
        result.status, result.error, result.finished_at = "failed", code[:64], _now()
    session.commit()
    logger.warning(
        "match job attempt failed", extra={"job_id": job_id, "error": code, "final": final}
    )
