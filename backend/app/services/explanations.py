"""Explanations of placement predictions: GET /predictions/{id}/explanation (ml/explain).

On demand: the first request for a prediction looks for a ready explanation with the same cache
key, SHA-256 of (model version, model_text hash). A hit is copied and answered at once. A miss
stores the explanation "pending", puts a job on the `explain` queue and answers 202. The explain
worker asks ml-service to explain the record with the model's explainer bundle (from the registry
record) and stores the result, "ready". Only masked text leaves the database.

There is no explanation for the readiness score or for a prediction that is not ready ("no
explanation is shown when the prediction is gated off", docs/architecture.md).
"""

import hashlib
import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol

from rq import Queue, Retry, get_current_job
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.problems import ProblemError
from app.core.redis import redis_from_settings
from app.db.models import Explanation, Job, ModelRecord, Prediction, Resume
from app.db.session import get_sessionmaker
from app.services.ml_client import HttpMlClient, MlClient, MlServiceError
from app.services.predictions import study_record

logger = logging.getLogger(__name__)

JOB_TYPE = "explanation"
JOB_FUNCTION = "app.services.explanations.run_explanation_job"


class ExplainQueue(Protocol):
    def enqueue_explanation(self, job_id: uuid.UUID) -> None: ...


class RqExplainQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_explanation(self, job_id: uuid.UUID) -> None:
        queue = Queue(self.settings.rq_explain_queue, connection=redis_from_settings(self.settings))
        queue.enqueue(
            JOB_FUNCTION,
            str(job_id),
            job_id=f"explanation-{job_id}",
            retry=Retry(
                max=self.settings.parse_max_retries, interval=self.settings.parse_retry_intervals
            ),
            job_timeout=self.settings.explain_job_timeout,
        )


def get_ml_client() -> MlClient:
    return HttpMlClient(get_settings())


def _now() -> datetime:
    return datetime.now(UTC)


def cache_key(model_version: str, text_sha256: str) -> str:
    return hashlib.sha256(f"{model_version}\0{text_sha256}".encode()).hexdigest()


def _explainer(db: Session, prediction: Prediction) -> tuple[ModelRecord, dict[str, Any]]:
    if prediction.kind != "probability" or prediction.status != "ready" or not prediction.model_id:
        raise ProblemError(
            409,
            "no_explanation",
            "No explanation",
            "only a ready placement probability has an explanation (not the readiness score)",
        )
    model = db.get(ModelRecord, prediction.model_id)
    explainer = (model.metrics or {}).get("explanation") if model else None
    if model is None or not explainer:
        raise ProblemError(409, "explanation_unavailable", "This model has no explainer")
    return model, explainer


def get_or_start(
    db: Session, prediction: Prediction, requested_by: uuid.UUID, queue: ExplainQueue
) -> Explanation:
    current = db.scalar(select(Explanation).where(Explanation.prediction_id == prediction.id))
    if current is not None and current.status != "failed":
        return current
    model, _ = _explainer(db, prediction)
    resume = db.get(Resume, prediction.resume_id)
    if resume is None:
        raise ProblemError(404, "resume_not_found", "Résumé not found")
    text_sha = hashlib.sha256(str(study_record(db, resume)["model_text"]).encode()).hexdigest()
    key = cache_key(str(model.version), text_sha)
    if current is not None:  # a failed attempt: try again
        db.delete(current)
        db.flush()
    row = Explanation(
        id=uuid.uuid4(),
        prediction_id=prediction.id,
        cache_key=key,
        text_sha256=text_sha,
        model_version=model.version,
        data_provenance=model.data_provenance,
    )
    hit = db.scalar(
        select(Explanation)
        .where(Explanation.cache_key == key, Explanation.status == "ready")
        .order_by(Explanation.created_at)
        .limit(1)
    )
    job: Job | None = None
    if hit is not None:
        row.status, row.result, row.method = "ready", hit.result, hit.method
        row.cache_hit, row.finished_at = True, _now()
    else:
        job = Job(
            id=uuid.uuid4(),
            type=JOB_TYPE,
            entity="explanation",
            entity_id=row.id,
            owner_id=requested_by,
            status="queued",
        )
        row.status, row.job_id = "pending", job.id
        db.add(job)
        db.flush()  # the job row first: explanations.job_id references it
    db.add(row)
    db.commit()
    if job is not None:
        queue.enqueue_explanation(job.id)
    return row


def response(row: Explanation, prediction: Prediction) -> dict[str, Any]:
    details = prediction.details or {}
    out: dict[str, Any] = {
        "explanation_id": str(row.id),
        "prediction_id": str(prediction.id),
        "status": row.status,
        "model_version": row.model_version,
        "data_gate_status": details.get("data_gate_display", prediction.data_gate_status),
        "data_provenance": row.data_provenance,
        "job_id": str(row.job_id) if row.job_id else None,
        "cache_hit": row.cache_hit,
        # The call this explanation belongs to, with its quality at the threshold (rule 9).
        "label": details.get("label"),
        "probability": prediction.probability,
        "threshold": details.get("threshold"),
        "precision_at_threshold": details.get("precision_at_threshold"),
        "recall_at_threshold": details.get("recall_at_threshold"),
        "placed_rate": details.get("placed_rate"),
        "n_positives": details.get("n_positives"),
        "scope_note": details.get("scope_note"),
    }
    if row.status == "failed":
        out["error"] = row.error
    if row.status == "ready" and row.result:
        out.update(
            {
                "method": row.result["method"],
                "explanation": row.result["primary"],
                "companion": row.result.get("companion"),
            }
        )
    banner = details.get("banner") or (row.result or {}).get("banner")
    if banner:
        out["banner"] = banner
    return out


class _PermanentError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def run_explanation_job(job_id: str) -> None:
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.warning("explanation job not found", extra={"job_id": job_id})
            return
        row = session.get(Explanation, job.entity_id) if job.entity_id else None
        if row is None:
            job.status, job.error, job.finished_at = "failed", "explanation_deleted", _now()
            session.commit()
            return
        job.status = "running"
        job.attempts += 1
        job.started_at = job.started_at or _now()
        session.commit()
        explanation_id = row.id
        try:
            prediction = session.get(Prediction, row.prediction_id)
            if prediction is None:
                raise _PermanentError("prediction_deleted")
            resume = session.get(Resume, prediction.resume_id)
            if resume is None or resume.parse_status != "parsed":
                raise _PermanentError("resume_not_parsed" if resume else "resume_deleted")
            try:
                model, explainer = _explainer(session, prediction)
            except ProblemError as exc:
                raise _PermanentError(exc.code) from None
            out = get_ml_client().explain_placement(
                str(model.artifact_uri),
                str(model.metrics["artifact_sha256"]),
                str(explainer["artifact_uri"]),
                str(explainer["artifact_sha256"]),
                study_record(session, resume),
            )
            row.status, row.result, row.method, row.error = "ready", out, out["method"], None
            # The résumé may have changed since the request: key the result by what was explained.
            row.text_sha256 = out["text_sha256"]
            row.cache_key = cache_key(str(model.version), row.text_sha256)
            row.finished_at = job.finished_at = _now()
            job.status, job.error = "succeeded", None
            session.commit()
            logger.info("explanation job finished", extra={"job_id": job_id})
        except _PermanentError as exc:
            session.rollback()
            _fail(session, job_id, explanation_id, exc.code, final=True)
        except Exception as exc:
            session.rollback()
            code = exc.code if isinstance(exc, MlServiceError) else f"error_{type(exc).__name__}"
            rq_job = get_current_job()
            _fail(
                session,
                job_id,
                explanation_id,
                code,
                final=rq_job is None or not rq_job.retries_left,
            )
            raise


def _fail(session: Any, job_id: str, explanation_id: uuid.UUID, code: str, *, final: bool) -> None:
    job = session.get(Job, uuid.UUID(job_id))
    row = session.get(Explanation, explanation_id)
    if job is not None:
        job.status = "failed" if final else "retrying"
        job.error = code[:64]
        if final:
            job.finished_at = _now()
    if row is not None and final:
        row.status, row.error, row.finished_at = "failed", code[:64], _now()
    session.commit()
    logger.warning(
        "explanation job attempt failed", extra={"job_id": job_id, "error": code, "final": final}
    )
