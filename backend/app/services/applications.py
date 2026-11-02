"""Student applications (CLAUDE.md rule 12; docs/architecture.md, "Requirements update
2026-11-02").

A student applies to a published posting once. Applying creates the `student_applications` row
and starts an analysis of the student's latest parsed résumé against the posting's current
version, in one transaction: either both exist or neither does. Re-analysing adds a new
analysis to the same application and moves its latest_analysis_id; earlier analyses, failed
ones included, are kept unchanged. The latest analysis decides the qualification.

`applications` (verified placement outcomes, training labels) is never read or written here.
"""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.problems import ProblemError
from app.core.threshold import SIMILARITY_THRESHOLD, THRESHOLD_SOURCE, score_100
from app.db.models import Analysis, JobPosting, Prediction, Resume, StudentApplication
from app.services import analyses

QUALIFICATIONS = ("pending", "qualified", "below_threshold", "analysis_failed")


def latest_resume(db: Session, student_id: uuid.UUID) -> Resume:
    """The student's most recent parsed résumé (an application always uses the latest one)."""
    resume = db.scalar(
        select(Resume)
        .where(
            Resume.student_id == student_id,
            Resume.parse_status == "parsed",
            Resume.external_ref.is_(None),
        )
        .order_by(Resume.created_at.desc())
        .limit(1)
    )
    if resume is None:
        raise ProblemError(409, "resume_required", "Upload a résumé and let it parse first")
    return resume


def apply(
    db: Session, student_id: uuid.UUID, posting: JobPosting, queue: analyses.AnalysisQueue
) -> tuple[StudentApplication, Analysis, bool]:
    """Create the application and its first analysis together. `posting` must be the current,
    published version (the caller checks). Returns (application, analysis, analysis created)."""
    held = db.scalar(
        select(StudentApplication.id).where(
            StudentApplication.student_id == student_id,
            StudentApplication.posting_id == posting.posting_id,
        )
    )
    if held is not None:
        raise ProblemError(
            409,
            "already_applied",
            "You have already applied to this posting",
            application_id=str(held),
        )
    resume = latest_resume(db, student_id)
    application = StudentApplication(
        id=uuid.uuid4(),
        student_id=student_id,
        posting_id=posting.posting_id,
        posting_version_id=posting.id,
        resume_id=resume.id,
        status="submitted",
    )
    db.add(application)
    try:
        db.flush()
    except IntegrityError:  # a second request for the same posting at the same moment
        db.rollback()
        raise ProblemError(
            409, "already_applied", "You have already applied to this posting"
        ) from None
    try:
        row, created = analyses.create(db, resume, posting, student_id, queue, application)
    except Exception:
        db.rollback()  # no application without its analysis
        raise
    return application, row, created


def reanalyse(
    db: Session, application: StudentApplication, posting: JobPosting, queue: analyses.AnalysisQueue
) -> tuple[Analysis, bool]:
    """A new analysis of the latest résumé against the posting's current version. When nothing
    changed since the latest analysis (same résumé version, same posting version, not failed),
    there is nothing new to compute: 409 analysis_unchanged, pointing at that analysis."""
    if application.status != "submitted":
        raise ProblemError(409, "application_withdrawn", "This application was withdrawn")
    resume = latest_resume(db, application.student_id)
    latest = application.latest_analysis_id
    try:
        row, created = analyses.create(
            db, resume, posting, application.student_id, queue, application
        )
    except Exception:
        db.rollback()
        raise
    if not created and row.id == latest:
        raise ProblemError(
            409,
            "analysis_unchanged",
            "Nothing changed since the latest analysis",
            "Update your résumé, confirm the profile and analyse again.",
            analysis_id=str(row.id),
        )
    return row, created


def own(db: Session, student_id: uuid.UUID, application_id: uuid.UUID) -> StudentApplication:
    """The student's own application; someone else's is reported as missing."""
    row = db.get(StudentApplication, application_id)
    if row is None or row.student_id != student_id:
        raise ProblemError(404, "application_not_found", "Application not found")
    return row


def linked_analyses(db: Session, application: StudentApplication) -> list[Analysis]:
    """Every analysis of the application, newest first, failed ones included."""
    return list(
        db.scalars(
            select(Analysis)
            .where(Analysis.application_id == application.id)
            .order_by(Analysis.created_at.desc(), Analysis.id)
        )
    )


def qualification(row: Analysis | None) -> str:
    """From the latest analysis: pending, qualified, below_threshold or analysis_failed."""
    if row is None:
        return "pending"
    if row.status == "failed":
        return "analysis_failed"
    passed = (((row.stages or {}).get("gate") or {}).get("payload") or {}).get("passed")
    if passed is None:
        return "pending"
    return "qualified" if passed else "below_threshold"


def analysis_summary(db: Session, row: Analysis) -> dict[str, Any]:
    """One analysis in the application history: its status, the similarity against the fixed
    threshold and the outlook's kind. A readiness score is never shown as a probability."""
    stages = row.stages or {}
    gate = (stages.get("gate") or {}).get("payload") or {}
    predict = stages.get("predict") or {}
    prediction = (
        db.get(Prediction, uuid.UUID(predict["prediction_id"]))
        if predict.get("prediction_id")
        else None
    )
    return {
        "analysis_id": str(row.id),
        "status": row.status,
        "qualification": qualification(row),
        "resume_id": str(row.resume_id),
        "posting_version": row.posting_version,
        "threshold_policy": row.threshold_policy,
        "similarity": {
            "score": gate.get("score"),
            "score_100": gate.get("score_100"),
            "passed": gate.get("passed"),
        },
        "outlook": {
            "status": prediction.status if prediction else predict.get("status"),
            "kind": prediction.kind if prediction else None,  # probability or readiness
            "prediction_id": str(prediction.id) if prediction else None,
        },
        "error": stages.get("error"),  # a short code, never a trace
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
    }


def summary(db: Session, application: StudentApplication) -> dict[str, Any]:
    posting = db.get(JobPosting, application.posting_version_id)
    current = db.scalar(
        select(JobPosting).where(
            JobPosting.posting_id == application.posting_id, JobPosting.is_current
        )
    )
    latest = (
        db.get(Analysis, application.latest_analysis_id) if application.latest_analysis_id else None
    )
    shown = current or posting
    return {
        "application_id": str(application.id),
        "status": application.status,
        "posting_id": str(application.posting_id),
        "posting_version_applied": posting.version if posting else None,
        "title": shown.title if shown else None,
        "company": shown.company.name if shown else None,
        "resume_id": str(application.resume_id) if application.resume_id else None,
        "applied_at": application.applied_at.isoformat() if application.applied_at else None,
        "updated_at": application.updated_at.isoformat() if application.updated_at else None,
        "threshold": SIMILARITY_THRESHOLD,
        "threshold_100": score_100(SIMILARITY_THRESHOLD),
        "threshold_source": THRESHOLD_SOURCE,
        "qualification": qualification(latest),
        "latest_analysis_id": str(latest.id) if latest else None,
        "latest": analysis_summary(db, latest) if latest else None,
    }
