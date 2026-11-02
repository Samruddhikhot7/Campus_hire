"""The analysis workflow: POST /analyses runs the stages for one résumé version and one posting
version, GET /analyses/{id} returns the bundle (docs/workflow.md).

  S1 profile    the confirmed profile (items and skills) as stored
  S2 match      skill coverage, TF-IDF cosine, semantic cosine, combined score (ml-service /match)
  S3 gate       the raw combined score against the fixed similarity threshold 0.25
                (app/core/threshold.py, CLAUDE.md rule 11); below it S4 and S5 are
                skipped_below_threshold and no prediction is made or stored
  S4 predict    the serving model (app/services/predictions.py; BERT on the embeddings queue)
  S5 explain    section SHAP, on demand (POST /analyses/{id}/explain) or automatically when
                settings.explain_auto is true
  S6 recommend  Method 1 at once, Method 2 on the recommend queue (app/services/recommendations.py)

S1 to S3 and the start of S4 and S6 run in one job on the `predict` queue, never in the request.
S4 to S6 finish on their own queues; the bundle reads their rows, so GET always shows the
current state. Idempotent: the same résumé version (masked text and confirmed profile) and
posting version give the stored analysis. Analyses made before the fixed threshold
(threshold_policy "legacy") are kept as they are and never reused or rewritten.
"""

import hashlib
import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol

from rq import Queue, Retry, get_current_job
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.problems import ProblemError
from app.core.redis import redis_from_settings
from app.core.threshold import THRESHOLD_POLICY, passes, score_100
from app.db.models import (
    Analysis,
    Explanation,
    Job,
    JobPosting,
    Prediction,
    ProfileItem,
    Resume,
    ResumeSkill,
    ResumeText,
    SimilarityResult,
    Skill,
    StudentApplication,
)
from app.db.session import get_sessionmaker
from app.services import explanations, predictions, recommendations, skill_report
from app.services.match_job import match_payload, match_stage
from app.services.ml_client import HttpMlClient, MlClient, MlServiceError
from app.services.taxonomy import db_taxonomy

logger = logging.getLogger(__name__)

JOB_TYPE = "analysis"
JOB_FUNCTION = "app.services.analyses.run_analysis_job"
STAGES = ("profile", "match", "gate", "predict", "explain", "recommend")
SKIPPED = "skipped_below_threshold"
BELOW_MESSAGE = (
    "Not a close match for this role yet. Here is how your résumé compares with the job "
    "description and the skills to focus on."
)
CONFIRM_FIRST = "confirm your profile first"


class AnalysisQueue(Protocol):
    def enqueue_analysis(self, job_id: uuid.UUID) -> None: ...


class RqAnalysisQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_analysis(self, job_id: uuid.UUID) -> None:
        queue = Queue(self.settings.rq_predict_queue, connection=redis_from_settings(self.settings))
        queue.enqueue(
            JOB_FUNCTION,
            str(job_id),
            job_id=f"analysis-{job_id}",
            retry=Retry(
                max=self.settings.parse_max_retries, interval=self.settings.parse_retry_intervals
            ),
            job_timeout=self.settings.parse_job_timeout,
        )


# Indirection points: the worker builds real clients and queues; tests replace them.
def get_ml_client() -> MlClient:
    return HttpMlClient(get_settings())


def get_embedding_queue() -> predictions.EmbeddingQueue:
    from app.services.prediction_job import RqEmbeddingQueue

    return RqEmbeddingQueue(get_settings())


def get_recommend_queue() -> recommendations.RecommendQueue:
    from app.services.recommendation_job import RqRecommendQueue

    return RqRecommendQueue(get_settings())


def get_explain_queue() -> explanations.ExplainQueue:
    from app.services.explanations import RqExplainQueue

    return RqExplainQueue(get_settings())


def _now() -> datetime:
    return datetime.now(UTC)


# ----------------------------------------------------------------------------- S1 profile


def profile(db: Session, resume: Resume) -> dict[str, Any]:
    items = db.scalars(
        select(ProfileItem).where(ProfileItem.resume_id == resume.id).order_by(ProfileItem.ordinal)
    )
    skills = db.execute(
        select(Skill.canonical_name, ResumeSkill.source, ResumeSkill.confirmed_by_student)
        .join(ResumeSkill, ResumeSkill.skill_id == Skill.id)
        .where(ResumeSkill.resume_id == resume.id)
        .order_by(Skill.canonical_name)
    ).all()
    return {
        "items": [
            {
                "id": str(i.id),
                "item_type": i.item_type,
                "data": i.data,
                "confirmed_by_student": i.confirmed_by_student,
            }
            for i in items
        ],
        "skills": [
            {"skill": n, "source": src, "confirmed_by_student": ok} for n, src, ok in skills
        ],
        "academics_source": "as stated on your résumé (unverified)",
    }


def unconfirmed(prof: dict[str, Any]) -> list[str]:
    """What the student still has to confirm: every profile item and every skill."""
    items = [f"{i['item_type']} item" for i in prof["items"] if not i["confirmed_by_student"]]
    skills = [f"skill {s['skill']}" for s in prof["skills"] if not s["confirmed_by_student"]]
    return items + skills


def resume_version_hash(db: Session, resume: Resume, prof: dict[str, Any]) -> str:
    text = db.get(ResumeText, resume.id)
    payload = json.dumps(
        {"text": text.text_masked if text else "", "profile": prof}, sort_keys=True, default=str
    )
    return hashlib.sha256(payload.encode()).hexdigest()


# ----------------------------------------------------------------------------- POST


def _link(row: Analysis, application: StudentApplication) -> None:
    """Attach an analysis to an application and make it the latest one. Only the link and the
    pointer change; the analysis itself is never rewritten."""
    if row.application_id not in (None, application.id):
        raise ProblemError(409, "analysis_linked", "This analysis belongs to another application")
    row.application_id = application.id
    application.latest_analysis_id = row.id


def _same_version(
    db: Session, student_id: uuid.UUID, version_hash: str, posting: JobPosting
) -> Analysis | None:
    """The analysis of this résumé version and posting version under the fixed threshold that
    has not failed (failed attempts are kept beside it, migration 0013)."""
    return db.scalar(
        select(Analysis).where(
            Analysis.student_id == student_id,
            Analysis.resume_text_hash == version_hash,
            Analysis.posting_version_id == posting.id,
            Analysis.threshold_policy == THRESHOLD_POLICY,
            Analysis.status != "failed",
        )
    )


def create(
    db: Session,
    resume: Resume,
    posting: JobPosting,
    student_id: uuid.UUID,
    queue: AnalysisQueue,
    application: StudentApplication | None = None,
) -> tuple[Analysis, bool]:
    """The stored analysis for this résumé version and posting version, or a new queued one.
    Returns (analysis, created). A failed earlier attempt is kept and a new row is added.

    With `application` (apply and re-analyse, app/services/applications.py) the analysis is
    linked to it and becomes its latest analysis, in the same transaction. A stored analysis
    that no application holds yet is linked rather than repeated."""
    if resume.parse_status != "parsed":
        raise ProblemError(409, "resume_not_parsed", "The résumé has not been parsed")
    prof = profile(db, resume)
    missing = unconfirmed(prof)
    if missing or not prof["items"]:
        raise ProblemError(
            409, "profile_not_confirmed", CONFIRM_FIRST, CONFIRM_FIRST, unconfirmed=missing
        )
    version_hash = resume_version_hash(db, resume, prof)
    existing = _same_version(db, student_id, version_hash, posting)
    if existing is not None:
        if application is not None:
            _link(existing, application)
            db.commit()
        return existing, False
    row = Analysis(
        id=uuid.uuid4(),
        student_id=student_id,
        resume_id=resume.id,
        posting_id=posting.posting_id,
        posting_version_id=posting.id,
        posting_version=posting.version,
        resume_text_hash=version_hash,
        threshold_policy=THRESHOLD_POLICY,
        status="queued",
        stages={name: {"status": "pending"} for name in STAGES},
    )
    job = Job(
        id=uuid.uuid4(),
        type=JOB_TYPE,
        entity="analysis",
        entity_id=row.id,
        owner_id=student_id,
        status="queued",
    )
    db.add(job)
    db.flush()
    row.job_id = job.id
    db.add(row)
    if application is not None:
        db.flush()
        _link(row, application)
    try:
        db.commit()
    except IntegrityError:  # the same analysis was started at the same moment
        db.rollback()
        if application is not None:
            raise ProblemError(
                409, "analysis_in_progress", "This analysis is already starting; try again"
            ) from None
        again = _same_version(db, student_id, version_hash, posting)
        if again is None:
            raise
        return again, False
    queue.enqueue_analysis(job.id)
    return row, True


# ----------------------------------------------------------------------------- the job


def _match(db: Session, resume: Resume, posting: JobPosting, ml: MlClient) -> SimilarityResult:
    taxonomy = db_taxonomy(db)
    if taxonomy is None:
        raise _PermanentError("taxonomy_empty")
    out = ml.match(match_payload(resume, posting), taxonomy)
    result = SimilarityResult(
        id=uuid.uuid4(),
        resume_id=resume.id,
        posting_id=posting.posting_id,
        posting_version_id=posting.id,
        status="succeeded",
        method=out["method"],
        score=out["score"],
        subscores=out,
        model_version=out["model_version"],
        weights_validated=out["weights_validated"],
        taxonomy_version=out["taxonomy_version"],
        requested_by=resume.student_id,
        finished_at=_now(),
    )
    db.add(result)
    db.flush()
    return result


def run_analysis_job(job_id: str) -> None:
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            logger.warning("analysis job not found", extra={"job_id": job_id})
            return
        row = session.get(Analysis, job.entity_id) if job.entity_id else None
        if row is None:
            job.status, job.error, job.finished_at = "failed", "analysis_deleted", _now()
            session.commit()
            return
        job.status, row.status = "running", "running"
        job.attempts += 1
        job.started_at = job.started_at or _now()
        session.commit()
        analysis_id = row.id
        try:
            resume = session.get(Resume, row.resume_id)
            posting = session.get(JobPosting, row.posting_version_id)
            if resume is None or resume.parse_status != "parsed" or posting is None:
                raise _PermanentError("resume_or_posting_gone")
            stages: dict[str, Any] = {}
            stages["profile"] = {"status": "ready", "payload": profile(session, resume)}
            result = _match(session, resume, posting, get_ml_client())
            match = match_stage(result)
            stages["match"] = {"status": "ready", "payload": match}
            cut, source = predictions.threshold()
            passed = passes(result.score)  # the raw score; score_100 is display only
            stages["gate"] = {
                "status": "ready",
                "payload": {
                    "score": result.score,
                    "score_100": score_100(result.score),
                    "threshold": cut,
                    "threshold_100": score_100(cut),
                    "threshold_source": source,
                    "threshold_policy": THRESHOLD_POLICY,
                    "passed": passed,
                    "message": None if passed else BELOW_MESSAGE,
                    # Why, from the stored numbers only; kept with the analysis (history).
                    "reasons": None if passed else skill_report.low_score_reasons(match),
                },
            }
            if passed:
                prediction = predictions.predict(
                    session, resume, posting, row.student_id, get_ml_client(), get_embedding_queue()
                )
                stages["predict"] = {
                    "status": prediction.status,
                    "prediction_id": str(prediction.id),
                }
                stages["explain"] = {"status": "waiting"}
            else:
                stages["predict"] = {"status": SKIPPED}
                stages["explain"] = {"status": SKIPPED}
            rec = recommendations.get(
                session, resume, posting, row.student_id, get_recommend_queue()
            )
            stages["recommend"] = {
                "status": rec["status"],
                "recommendation_id": rec["recommendation_id"],
            }
            row = session.get(Analysis, analysis_id)  # predict and get commit
            if row is None:
                raise _PermanentError("analysis_deleted")
            row.stages = stages
            row.status = "ready"
            row.finished_at = _now()
            job = session.get(Job, uuid.UUID(job_id))
            if job is not None:
                job.status, job.error, job.finished_at = "succeeded", None, _now()
            session.commit()
        except _PermanentError as exc:
            session.rollback()
            _fail(session, job_id, analysis_id, exc.code, final=True)
        except ProblemError as exc:  # e.g. the ML service is unavailable
            session.rollback()
            rq_job = get_current_job()
            _fail(
                session,
                job_id,
                analysis_id,
                exc.code,
                final=rq_job is None or not rq_job.retries_left,
            )
            raise
        except Exception as exc:
            session.rollback()
            code = exc.code if isinstance(exc, MlServiceError) else f"error_{type(exc).__name__}"
            rq_job = get_current_job()
            _fail(
                session, job_id, analysis_id, code, final=rq_job is None or not rq_job.retries_left
            )
            raise


class _PermanentError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _fail(session: Any, job_id: str, analysis_id: uuid.UUID, code: str, *, final: bool) -> None:
    job = session.get(Job, uuid.UUID(job_id))
    row = session.get(Analysis, analysis_id)
    if job is not None:
        job.status = "failed" if final else "retrying"
        job.error = code[:64]
        if final:
            job.finished_at = _now()
    if row is not None and final:
        row.status, row.finished_at = "failed", _now()
        row.stages = {**(row.stages or {}), "error": code[:64]}
    session.commit()
    logger.warning("analysis job attempt failed", extra={"job_id": job_id, "error": code})


# ----------------------------------------------------------------------------- GET


def start_explanation(db: Session, row: Analysis, queue: explanations.ExplainQueue) -> None:
    prediction = _prediction(db, row)
    if prediction is None or prediction.status != "ready" or prediction.kind != "probability":
        raise ProblemError(
            409, "explanation_unavailable", "Only a ready placement outlook can be explained"
        )
    explanations.get_or_start(db, prediction, row.student_id, queue)


def _prediction(db: Session, row: Analysis) -> Prediction | None:
    pid = (row.stages.get("predict") or {}).get("prediction_id")
    return db.get(Prediction, uuid.UUID(pid)) if pid else None


def bundle(
    db: Session,
    row: Analysis,
    settings: Settings,
    recommend_queue: recommendations.RecommendQueue | None,
    explain_queue: explanations.ExplainQueue | None,
) -> dict[str, Any]:
    """The analysis with every stage's current status and payload."""
    stages = {k: dict(v) for k, v in (row.stages or {}).items() if k in STAGES}
    prediction = _prediction(db, row)
    if prediction is not None:
        out = predictions.response(prediction)
        stages["predict"] = {
            "status": out["status"],
            "prediction_id": str(prediction.id),
            "payload": out,
        }
        if out["status"] == "ready" and prediction.kind == "probability":
            explanation = db.scalar(
                select(Explanation).where(Explanation.prediction_id == prediction.id)
            )
            if explanation is None and settings.explain_auto and explain_queue is not None:
                explanations.get_or_start(db, prediction, row.student_id, explain_queue)
                explanation = db.scalar(
                    select(Explanation).where(Explanation.prediction_id == prediction.id)
                )
            if explanation is None:
                stages["explain"] = {
                    "status": "available",
                    "request": f"/api/v1/analyses/{row.id}/explain",
                }
            else:
                payload = explanations.response(explanation, prediction)
                stages["explain"] = {"status": payload["status"], "payload": payload}
        elif out["status"] == "ready":
            stages["explain"] = {
                "status": "not_available",
                "reason": "the readiness score has no explanation",
            }
        elif out["status"] == "failed":
            stages["explain"] = {"status": "not_available", "reason": "the prediction failed"}
    rec_id = (stages.get("recommend") or {}).get("recommendation_id")
    if rec_id and row.status == "ready":
        resume = db.get(Resume, row.resume_id)
        posting = db.get(JobPosting, row.posting_version_id)
        if resume is not None and posting is not None:
            rec = recommendations.get(db, resume, posting, row.student_id, recommend_queue)
            stages["recommend"] = {
                "status": rec["status"],
                "recommendation_id": rec["recommendation_id"],
                "payload": rec,
            }
    gate = (stages.get("gate") or {}).get("payload") or {}
    predict_payload = (stages.get("predict") or {}).get("payload") or {}
    return {
        "analysis_id": str(row.id),
        "status": row.status,
        "resume_id": str(row.resume_id),
        "posting_id": str(row.posting_id),
        "posting_version": row.posting_version,
        "resume_text_hash": row.resume_text_hash,
        "threshold_policy": row.threshold_policy,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        "job_id": str(row.job_id) if row.job_id else None,
        "error": (row.stages or {}).get("error"),
        "below_threshold": gate.get("passed") is False,
        "message": gate.get("message"),
        "model_version": predict_payload.get("model_version"),
        "data_provenance": predict_payload.get("data_provenance", "not_applicable"),
        "banner": predict_payload.get("banner"),
        "scope_note": predict_payload.get("scope_note"),
        "stages": {name: stages.get(name, {"status": "pending"}) for name in STAGES},
    }


def stage_statuses(b: dict[str, Any]) -> dict[str, str]:
    return {name: str(stage.get("status")) for name, stage in b["stages"].items()}
