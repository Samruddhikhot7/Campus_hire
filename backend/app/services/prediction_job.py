"""Background embeddings for placement predictions: the embeddings worker's job.

POST /predictions leaves a prediction "pending" when the promoted study model needs the résumé
text's BERT embedding and ml-service has not cached it. This job asks ml-service to compute it
(once: ml-service caches it by text hash, and a second job for the same text finds it cached),
then scores the résumé and marks the prediction "ready". Only masked text leaves the database.
Retries follow the match job: a transient failure raises and RQ retries it; the final attempt
marks the job and the prediction failed with an error code.
"""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from rq import Queue, Retry, get_current_job

from app.core.config import Settings, get_settings
from app.core.redis import redis_from_settings
from app.db.models import Job, ModelRecord, Prediction, Resume
from app.db.session import get_sessionmaker
from app.services.ml_client import HttpMlClient, MlClient, MlServiceError
from app.services.predictions import fill_study, study_record

logger = logging.getLogger(__name__)

JOB_FUNCTION = "app.services.prediction_job.run_prediction_job"


class RqEmbeddingQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_embedding(self, job_id: uuid.UUID) -> None:
        queue = Queue(
            self.settings.rq_embeddings_queue, connection=redis_from_settings(self.settings)
        )
        queue.enqueue(
            JOB_FUNCTION,
            str(job_id),
            job_id=f"embedding-{job_id}",
            retry=Retry(
                max=self.settings.parse_max_retries, interval=self.settings.parse_retry_intervals
            ),
            job_timeout=self.settings.embedding_job_timeout,
        )


def get_ml_client() -> MlClient:
    return HttpMlClient(get_settings())


def _now() -> datetime:
    return datetime.now(UTC)


class _PermanentError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def run_prediction_job(job_id: str) -> None:
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.warning("prediction job not found", extra={"job_id": job_id})
            return
        row = session.get(Prediction, job.entity_id) if job.entity_id else None
        if row is None:
            job.status, job.error, job.finished_at = "failed", "prediction_deleted", _now()
            session.commit()
            return
        job.status = "running"
        job.attempts += 1
        job.started_at = job.started_at or _now()
        session.commit()
        prediction_id = row.id
        try:
            resume = session.get(Resume, row.resume_id)
            model = session.get(ModelRecord, row.model_id) if row.model_id else None
            if resume is None or resume.parse_status != "parsed":
                raise _PermanentError("resume_not_parsed" if resume else "resume_deleted")
            if model is None or not model.artifact_uri:
                raise _PermanentError("model_unavailable")
            record = study_record(session, resume)
            uri, sha = str(model.artifact_uri), str(model.metrics["artifact_sha256"])
            ml = get_ml_client()
            embedding = ml.placement_embedding(uri, sha, record, compute=True)
            fill_study(row, model, ml.predict_placement(uri, sha, record=record))
            job.status, job.error = "succeeded", None
            job.finished_at = _now()
            session.commit()
            logger.info(
                "prediction job finished",
                extra={
                    "job_id": job_id,
                    "attempt": job.attempts,
                    "embedding_computed": embedding.get("computed"),
                    "embedding_seconds": embedding.get("seconds"),
                },
            )
        except _PermanentError as exc:
            session.rollback()
            _fail(session, job_id, prediction_id, exc.code, final=True)
        except Exception as exc:
            session.rollback()
            code = exc.code if isinstance(exc, MlServiceError) else f"error_{type(exc).__name__}"
            rq_job = get_current_job()
            final = rq_job is None or not rq_job.retries_left
            _fail(session, job_id, prediction_id, code, final=final)
            raise


def _fail(session: Any, job_id: str, prediction_id: uuid.UUID, code: str, *, final: bool) -> None:
    job = session.get(Job, uuid.UUID(job_id))
    row = session.get(Prediction, prediction_id)
    if job is not None:
        job.status = "failed" if final else "retrying"
        job.error = code[:64]
        if final:
            job.finished_at = _now()
    if row is not None and final:
        row.status, row.error = "failed", code[:64]
    session.commit()
    logger.warning(
        "prediction job attempt failed", extra={"job_id": job_id, "error": code, "final": final}
    )
