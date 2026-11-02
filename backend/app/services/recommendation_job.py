"""The what-if job on the `recommend` queue (app/services/recommendations.py).

For each candidate skill without a cached result: the skill is added to the résumé's skills
section (or a new one) and to its skill list, the study record is rebuilt exactly as for a
prediction, and ml-service scores the record and every variant with the serving pipeline
(ml/recommend/whatif.py). Results go to what_if_results, keyed by (model version, record hash,
skill), and the recommendation becomes "ready". Only masked text leaves the database.
"""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from rq import Queue, Retry, get_current_job
from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.core.redis import redis_from_settings
from app.db.models import (
    Job,
    ModelRecord,
    Recommendation,
    Resume,
    ResumeSection,
    Skill,
    WhatIfResult,
)
from app.db.session import get_sessionmaker
from app.services.ml_client import HttpMlClient, MlClient, MlServiceError
from app.services.predictions import study_inputs
from app.services.recommendations import JOB_FUNCTION, record_sha256, serving_model, what_if_key
from ml.placement_study import real_record
from ml.recommend.whatif_inputs import add_skill_to_text

logger = logging.getLogger(__name__)


class RqRecommendQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_recommendation(self, job_id: uuid.UUID) -> None:
        queue = Queue(
            self.settings.rq_recommend_queue, connection=redis_from_settings(self.settings)
        )
        queue.enqueue(
            JOB_FUNCTION,
            str(job_id),
            job_id=f"recommend-{job_id}",
            retry=Retry(
                max=self.settings.parse_max_retries, interval=self.settings.parse_retry_intervals
            ),
            job_timeout=self.settings.recommend_job_timeout,
        )


def get_ml_client() -> MlClient:
    return HttpMlClient(get_settings())


def _now() -> datetime:
    return datetime.now(UTC)


class _PermanentError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def variants(
    session: Any, resume: Resume, skills: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The base study record and one record per added skill."""
    text, items, held = study_inputs(session, resume)
    section = session.scalar(
        select(ResumeSection)
        .where(ResumeSection.resume_id == resume.id, ResumeSection.section_type == "skills")
        .order_by(ResumeSection.ordinal)
        .limit(1)
    )
    span = (section.span_start, section.span_end) if section is not None else None
    categories = dict(
        session.execute(
            select(Skill.canonical_name, Skill.category).where(Skill.canonical_name.in_(skills))
        ).all()
    )
    base = real_record.build(text, items, held, resume.snapshot_date)
    out = {}
    for skill in skills:
        changed = add_skill_to_text(text, span, skill)
        pairs = sorted([*held, (skill, str(categories.get(skill, "")))])
        out[skill] = real_record.build(changed, items, pairs, resume.snapshot_date)
    return base, out


def run_recommend_job(job_id: str) -> None:
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.warning("recommend job not found", extra={"job_id": job_id})
            return
        row = session.get(Recommendation, job.entity_id) if job.entity_id else None
        if row is None:
            job.status, job.error, job.finished_at = "failed", "recommendation_deleted", _now()
            session.commit()
            return
        job.status = "running"
        job.attempts += 1
        job.started_at = job.started_at or _now()
        session.commit()
        recommendation_id = row.id
        try:
            resume = session.get(Resume, row.resume_id)
            if resume is None or resume.parse_status != "parsed":
                raise _PermanentError("resume_not_parsed" if resume else "resume_deleted")
            model: ModelRecord | None = serving_model(session)
            if model is None or str(model.version) != row.model_version:
                raise _PermanentError("model_changed")
            base, changed = variants(session, resume, list(row.candidates))
            text_sha = record_sha256(base)
            todo = {
                skill: rec
                for skill, rec in changed.items()
                if session.get(WhatIfResult, what_if_key(str(model.version), text_sha, skill))
                is None
            }
            if todo:
                out = get_ml_client().whatif_placement(
                    str(model.artifact_uri), str(model.metrics["artifact_sha256"]), base, todo
                )
                for r in out["results"]:
                    lo, hi = r["interval"]
                    session.merge(
                        WhatIfResult(
                            cache_key=what_if_key(str(model.version), text_sha, r["skill"]),
                            model_version=str(model.version),
                            text_sha256=text_sha,
                            skill=r["skill"],
                            delta=r["delta"],
                            ci_low=lo,
                            ci_high=hi,
                            probability_base=out["baseline_probability"],
                            probability_with=r["probability_with"],
                            data_provenance=out["data_provenance"],
                        )
                    )
            row.text_sha256 = text_sha
            row.what_if_status, row.error = "ready", None
            job.status, job.error, job.finished_at = "succeeded", None, _now()
            session.commit()
            logger.info("recommend job finished", extra={"job_id": job_id, "scored": len(todo)})
        except _PermanentError as exc:
            session.rollback()
            _fail(session, job_id, recommendation_id, exc.code, final=True)
        except Exception as exc:
            session.rollback()
            code = exc.code if isinstance(exc, MlServiceError) else f"error_{type(exc).__name__}"
            rq_job = get_current_job()
            _fail(
                session,
                job_id,
                recommendation_id,
                code,
                final=rq_job is None or not rq_job.retries_left,
            )
            raise


def _fail(
    session: Any, job_id: str, recommendation_id: uuid.UUID, code: str, *, final: bool
) -> None:
    job = session.get(Job, uuid.UUID(job_id))
    row = session.get(Recommendation, recommendation_id)
    if job is not None:
        job.status = "failed" if final else "retrying"
        job.error = code[:64]
        if final:
            job.finished_at = _now()
    if row is not None and final:
        row.what_if_status, row.error = "failed", code[:64]
    session.commit()
    logger.warning(
        "recommend job attempt failed", extra={"job_id": job_id, "error": code, "final": final}
    )
