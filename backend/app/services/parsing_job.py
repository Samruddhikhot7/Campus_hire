"""Background parsing: enqueue from the API, run in the RQ worker.

A transient failure (ml-service down, database error) raises, so RQ retries it
`parse_max_retries` times (default 2) with `parse_retry_intervals` between attempts. A file the
parser rejects (password protected, malware, unreadable) is a permanent outcome: the résumé is
marked rejected, its stored file deleted, and the job is not retried.
"""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol

from rq import Queue, Retry, get_current_job
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.redis import redis_from_settings
from app.db.models import Job, ProfileItem, Resume, ResumeSection, ResumeSkill, ResumeText, Skill
from app.db.session import get_sessionmaker
from app.schemas.parsing import ParseResultIn
from app.services.ml_client import HttpParseClient, MlServiceError, ParseClient
from app.services.storage import FileStore, LocalFileStore
from app.services.taxonomy import db_taxonomy

logger = logging.getLogger(__name__)

JOB_TYPE = "parse_resume"
JOB_FUNCTION = "app.services.parsing_job.run_parse_job"


class ParseQueue(Protocol):
    def enqueue_parse(self, job_id: uuid.UUID) -> None: ...


class RqParseQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_parse(self, job_id: uuid.UUID) -> None:
        queue = Queue(self.settings.rq_queue, connection=redis_from_settings(self.settings))
        queue.enqueue(
            JOB_FUNCTION,
            str(job_id),
            job_id=f"parse-{job_id}",
            retry=Retry(
                max=self.settings.parse_max_retries, interval=self.settings.parse_retry_intervals
            ),
            job_timeout=self.settings.parse_job_timeout,
        )


# Indirection points so tests can run the job in-process without a live ml-service.
def get_parse_client() -> ParseClient:
    return HttpParseClient(get_settings())


def get_file_store() -> FileStore:
    return LocalFileStore(get_settings().upload_dir)


def _now() -> datetime:
    return datetime.now(UTC)


def _is_final_attempt() -> bool:
    rq_job = get_current_job()
    # RQ counts retries_left down to 0 (stored as None) on the last attempt.
    return rq_job is None or not rq_job.retries_left


def _store_result(session: Session, resume: Resume, result: ParseResultIn) -> None:
    # A retry after a partial write starts clean.
    session.execute(delete(ResumeSkill).where(ResumeSkill.resume_id == resume.id))
    session.execute(delete(ProfileItem).where(ProfileItem.resume_id == resume.id))
    session.execute(delete(ResumeSection).where(ResumeSection.resume_id == resume.id))
    session.execute(delete(ResumeText).where(ResumeText.resume_id == resume.id))
    session.add(
        ResumeText(
            resume_id=resume.id,
            text_raw=result.text_raw,
            text_masked=result.text_masked,
            language=result.language,
            extraction_method=result.extraction_method,
        )
    )
    for ordinal, section in enumerate(result.sections):
        session.add(ResumeSection(resume_id=resume.id, ordinal=ordinal, **section.model_dump()))
    for ordinal, item in enumerate(result.items):
        session.add(
            ProfileItem(
                resume_id=resume.id,
                ordinal=ordinal,
                item_type=item.item_type,
                data=item.data,
                confidence=item.confidence,
                flagged=item.flagged,
                confirmed_by_student=False,
            )
        )
    skill_ids = dict(session.execute(select(Skill.canonical_name, Skill.id)).all())
    # The parser reports a skill once per section; keep its most confident sighting.
    best: dict[str, dict[str, Any]] = {}
    for match in result.skills:
        name = str(match.get("canonical_name"))
        if name not in best or float(match["confidence"]) > float(best[name]["confidence"]):
            best[name] = match
    for name, match in best.items():
        skill_id = skill_ids.get(name)
        if skill_id is not None:  # a skill removed since the taxonomy was sent is skipped
            session.add(
                ResumeSkill(
                    resume_id=resume.id,
                    skill_id=skill_id,
                    evidence_span=str(match["evidence"]),
                    surface=str(match["surface"])[:120],
                    match_type=str(match["match_type"]),
                    confidence=float(match["confidence"]),
                    source="parsed",
                )
            )
    resume.parse_status = "parsed"
    resume.parse_error = None
    resume.parser_version = result.parser_version
    resume.parse_warnings = result.warnings


def run_parse_job(job_id: str) -> None:
    store = get_file_store()
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.warning("parse job not found", extra={"job_id": job_id})
            return
        resume = session.get(Resume, job.entity_id) if job.entity_id else None
        if resume is None or resume.file_uri is None:
            job.status, job.error, job.finished_at = "failed", "resume_deleted", _now()
            session.commit()
            return

        resume_id = resume.id
        job.status = "running"
        job.attempts += 1
        job.started_at = job.started_at or _now()
        resume.parse_status = "processing"
        session.commit()

        try:
            outcome = get_parse_client().parse(
                resume.file_type, store.read(resume.file_uri), db_taxonomy(session)
            )
            if outcome.rejection is not None:
                store.delete(resume.file_uri)
                resume.file_uri = None
                resume.parse_status = "rejected"
                resume.parse_error = outcome.rejection.code
                job.status, job.error = "failed", outcome.rejection.code
            else:
                assert outcome.result is not None  # noqa: S101 - one of the two is always set
                _store_result(session, resume, outcome.result)
                job.status, job.error = "succeeded", None
            job.finished_at = _now()
            session.commit()
            logger.info(
                "parse job finished",
                extra={"job_id": job_id, "status": job.status, "attempt": job.attempts},
            )
        except Exception as exc:
            session.rollback()
            code = exc.code if isinstance(exc, MlServiceError) else f"error_{type(exc).__name__}"
            final = _is_final_attempt()
            job = session.get(Job, uuid.UUID(job_id))
            failed_resume = session.get(Resume, resume_id)
            if job is not None:
                job.status = "failed" if final else "retrying"
                job.error = code[:64]
                if final:
                    job.finished_at = _now()
            if failed_resume is not None and final:
                failed_resume.parse_status, failed_resume.parse_error = "failed", code[:64]
            session.commit()
            logger.warning(
                "parse job attempt failed",
                extra={"job_id": job_id, "error": code, "final": final},
            )
            raise
