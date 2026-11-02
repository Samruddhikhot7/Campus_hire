"""Applicants for a posting: the students who applied in the app (`student_applications`,
CLAUDE.md rule 12). A student who only ran POST /analyses is never an applicant, and the
verified placement outcomes (`applications`) are never read here.

GET /admin/postings/{posting_id}/applicants
        the list, filtered by qualification (all, qualified, below_threshold, pending,
        analysis_failed); format=csv exports it (stated purpose, audited)
GET /admin/postings/{posting_id}/applicants/{application_id}
        one application: the student as the role allows, the latest analysis with the
        similarity out of 100, the skill categories and suggestions, the outlook (a probability
        only when the data gate passed, else the indicative readiness score), the explanation
        when one is ready, and every earlier analysis (stated purpose, audited)
GET /admin/postings/{posting_id}/applicants/{application_id}/resume
        the résumé information the role may see (stated purpose, audited)
GET /admin/postings/{posting_id}/applicants/{application_id}/resume/file
        the original PDF: admin editors only, stated purpose, the student's consent active,
        and only from a file store that encrypts at rest. Until one is in place it is refused
        (409 original_download_disabled), and the refusal is audited too.

Admin viewers read lists and details without personal text; admin editors also see the masked
résumé text and profile items. Every admin editor manages every posting (owner decision,
2026-11-02). An application is reached only through its own posting: another posting's id
answers 404.
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query, Response
from sqlalchemy import func, select

from app.api.admin import PurposeHeader, _outlook, _profile, require_purpose
from app.api.deps import AdminDep, DbDep, EditorDep, PageDep, SettingsDep, StoreDep, paginate
from app.api.postings import current_posting
from app.core import csv_safe
from app.core.problems import ProblemError
from app.core.threshold import SIMILARITY_THRESHOLD, THRESHOLD_SOURCE, score_100
from app.db.models import Analysis, JobPosting, Resume, ResumeText, StudentApplication
from app.services import applications as applications_svc
from app.services import audit, consent, recommendations
from app.services.admin_reports import BANNER as SIMULATION_BANNER

router = APIRouter(prefix="/admin/postings", tags=["admin"])

FILTERS = ("all", "qualified", "below_threshold", "pending", "analysis_failed")
FilterQuery = Annotated[str, Query(pattern=f"^({'|'.join(FILTERS)})$")]
CSV_FIELDS = [
    "application_id",
    "student_id",
    "applied_at",
    "application_status",
    "qualification",
    "similarity_score_100",
    "threshold_100",
    "outlook_kind",
    "placement_probability",
    "outlook_data_provenance",
    "n_analyses",
]
DOWNLOAD_DISABLED = (
    "Original résumés are stored without encryption at rest, so they cannot be downloaded yet. "
    "The masked text and the profile are available at .../resume."
)


def _applicant(db: DbDep, posting_id: uuid.UUID, application_id: uuid.UUID) -> StudentApplication:
    current_posting(db, posting_id, admin=True)  # 404 for an unknown posting
    row = db.get(StudentApplication, application_id)
    if row is None or row.posting_id != posting_id:  # never reached through another posting
        raise ProblemError(404, "application_not_found", "Application not found")
    return row


def _latest(db: DbDep, application: StudentApplication) -> Analysis | None:
    if application.latest_analysis_id is None:
        return None
    return db.get(Analysis, application.latest_analysis_id)


def outlook_fields(db: DbDep, analysis: Analysis | None) -> dict[str, Any]:
    """The outlook as an admin may read it. A probability only for a ready prediction whose data
    gate passed (rule 6), with its quality at the threshold (rule 9); otherwise the indicative
    readiness score, never labelled a probability; nothing below the threshold."""
    stage = ((analysis.stages or {}).get("predict") or {}) if analysis else {}
    outlook, _ = _outlook(db, analysis) if analysis else (None, None)
    if outlook is None:
        return {
            "status": stage.get("status"),
            "kind": None,
            "placement_probability": None,
            "readiness": None,
            "data_gate_status": None,
            "data_provenance": None,
        }
    ready = outlook.get("status") == "ready"
    gate = str(outlook.get("data_gate_status") or "")
    probability = ready and outlook.get("kind") == "probability" and gate.startswith("passed")
    out: dict[str, Any] = {
        "status": outlook.get("status"),
        "kind": outlook.get("kind"),
        "label": outlook.get("label"),
        "placement_probability": outlook.get("probability") if probability else None,
        "readiness": outlook.get("readiness") if ready and outlook["kind"] == "readiness" else None,
        "data_gate_status": outlook.get("data_gate_status"),
        "data_provenance": outlook.get("data_provenance"),
        "model_version": outlook.get("model_version"),
    }
    if probability:
        for k in (
            "interval",
            "band",
            "threshold",
            "precision_at_threshold",
            "recall_at_threshold",
            "placed_rate",
            "n_positives",
            "scope_note",
        ):
            out[k] = outlook.get(k)
    return out


def _row(db: DbDep, application: StudentApplication) -> dict[str, Any]:
    latest = _latest(db, application)
    gate = (((latest.stages or {}).get("gate") or {}).get("payload") or {}) if latest else {}
    outlook = outlook_fields(db, latest)
    n = db.scalar(
        select(func.count()).select_from(Analysis).where(Analysis.application_id == application.id)
    )
    return {
        "application_id": str(application.id),
        "student_id": str(application.student_id),  # pseudonymous: no name, e-mail or phone
        "applied_at": application.applied_at.isoformat() if application.applied_at else None,
        "application_status": application.status,
        "qualification": applications_svc.qualification(latest),
        "similarity_score": gate.get("score"),
        "similarity_score_100": gate.get("score_100"),
        "threshold_100": score_100(SIMILARITY_THRESHOLD),
        "passed_threshold": gate.get("passed"),
        "latest_analysis_id": str(latest.id) if latest else None,
        "outlook": outlook,
        "outlook_kind": outlook["kind"],
        "placement_probability": outlook["placement_probability"],
        "outlook_data_provenance": outlook["data_provenance"],
        "n_analyses": int(n or 0),
    }


def applicant_rows(db: DbDep, posting_id: uuid.UUID) -> list[dict[str, Any]]:
    """Every application to the posting (all its versions), ranked by the raw similarity score,
    then by date."""
    rows = [
        _row(db, a)
        for a in db.scalars(
            select(StudentApplication).where(StudentApplication.posting_id == posting_id)
        )
    ]
    rows.sort(
        key=lambda r: (
            -(r["similarity_score"] if r["similarity_score"] is not None else -1.0),
            r["applied_at"] or "",
            r["application_id"],
        )
    )
    return rows


@router.get("/{posting_id}/applicants", response_model=None)
def list_applicants(
    posting_id: uuid.UUID,
    db: DbDep,
    admin: AdminDep,
    response: Response,
    page: PageDep,
    qualification: FilterQuery = "all",
    format: Annotated[str, Query(pattern="^(json|csv)$")] = "json",
    purpose: PurposeHeader = None,
) -> Response | dict[str, Any]:
    posting = current_posting(db, posting_id, admin=True)
    every = applicant_rows(db, posting_id)
    rows = (
        every
        if qualification == "all"
        else [r for r in every if r["qualification"] == qualification]
    )
    synthetic = any(r["outlook_data_provenance"] == "synthetic" for r in rows)
    if format == "csv":
        why = require_purpose(purpose)  # an export leaves the system: say why
        audit.record(
            db,
            admin,
            "applicants.export",
            "posting",
            posting_id,
            purpose=why,
            detail={"qualification": qualification, "n": len(rows)},
        )
        db.commit()
        text = csv_safe.write(rows, CSV_FIELDS, "SIMULATION: synthetic data" if synthetic else None)
        return Response(
            text,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="applicants-{posting_id}.csv"',
                "Cache-Control": "no-store",
            },
        )
    counts = dict.fromkeys(FILTERS, 0)
    for r in every:
        counts["all"] += 1
        counts[r["qualification"]] += 1
    return {
        "posting_id": str(posting_id),
        "posting_version": posting.version,
        "title": posting.title,
        "company": posting.company.name,
        "qualification": qualification,
        "counts": counts,
        "threshold": SIMILARITY_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "n": len(rows),
        "applicants": paginate(response, rows, page),
        "data_provenance": "real",
        "outlook_data_provenance": "synthetic" if synthetic else None,
        "banner": SIMULATION_BANNER if synthetic else None,
        "note": "Only students who applied are listed. Qualified means a raw similarity score of "
        "at least 0.25; it is not a selection. Decisions are people's.",
    }


@router.get("/{posting_id}/applicants/{application_id}")
def applicant_detail(
    posting_id: uuid.UUID,
    application_id: uuid.UUID,
    db: DbDep,
    admin: AdminDep,
    purpose: PurposeHeader = None,
) -> dict[str, Any]:
    why = require_purpose(purpose)
    application = _applicant(db, posting_id, application_id)
    audit.record(db, admin, "application.view", "student_application", application.id, purpose=why)
    db.commit()
    editor = admin.role == "admin_editor"
    history = applications_svc.linked_analyses(db, application)
    latest = _latest(db, application)
    resume_id = latest.resume_id if latest else application.resume_id
    resume = db.get(Resume, resume_id) if resume_id else None
    version = db.get(JobPosting, latest.posting_version_id) if latest else None
    feedback: dict[str, Any] | None = None
    if resume is not None and version is not None and resume.parse_status == "parsed":
        try:
            feedback = recommendations.skill_feedback(db, resume, version)
        except ProblemError as exc:  # e.g. no taxonomy imported
            feedback = {"status": "not_available", "reason": exc.code}
    stages = (latest.stages or {}) if latest else {}
    outlook = outlook_fields(db, latest)
    _, explanation = _outlook(db, latest) if latest else (None, None)
    explained = (
        explanation
        if explanation is not None
        and outlook["placement_probability"] is not None
        and explanation.get("status") == "ready"
        else None
    )
    synthetic = outlook["data_provenance"] == "synthetic"
    return {
        **applications_svc.summary(db, application),
        "student": {
            "student_id": str(application.student_id),
            "personal_text": editor,
            "profile": _profile(db, resume, editor) if resume is not None else None,
        },
        "latest_analysis": {
            "analysis_id": str(latest.id),
            "status": latest.status,
            "threshold_policy": latest.threshold_policy,
            "match": (stages.get("match") or {}).get("payload"),
            "gate": (stages.get("gate") or {}).get("payload"),
            "error": stages.get("error"),
            "posting_version": latest.posting_version,
        }
        if latest
        else None,
        "skill_feedback": feedback,
        "outlook": outlook,
        "explanation": explained,
        "explanation_status": explanation.get("status") if explanation else "not_available",
        "history": [applications_svc.analysis_summary(db, a) for a in history],
        "data_provenance": "real",
        "outlook_data_provenance": outlook["data_provenance"],
        "banner": SIMULATION_BANNER if synthetic else None,
        "audit_note": "this view was written to the audit log with your stated purpose",
    }


def _consented(db: DbDep, settings: SettingsDep, application: StudentApplication) -> None:
    """The student's consent (which covers sharing with the placement office) must still be
    active for anyone to read their résumé."""
    if not consent.active(db, application.student_id, settings.consent_policy_version):
        raise ProblemError(
            409, "consent_not_active", "The student's consent is not active for this policy"
        )


@router.get("/{posting_id}/applicants/{application_id}/resume")
def applicant_resume(
    posting_id: uuid.UUID,
    application_id: uuid.UUID,
    db: DbDep,
    admin: AdminDep,
    settings: SettingsDep,
    store: StoreDep,
    purpose: PurposeHeader = None,
) -> dict[str, Any]:
    """The résumé information the role may see. Editors: the masked text (name, e-mail and
    phone removed) and the profile items. Viewers: academics and skills only."""
    why = require_purpose(purpose)
    application = _applicant(db, posting_id, application_id)
    _consented(db, settings, application)
    resume = db.get(Resume, application.resume_id) if application.resume_id else None
    if resume is None or resume.student_id != application.student_id:
        raise ProblemError(404, "resume_not_available", "The student deleted this résumé")
    audit.record(
        db, admin, "application.resume_view", "student_application", application.id, purpose=why
    )
    db.commit()
    editor = admin.role == "admin_editor"
    downloadable = editor and store.encrypted_at_rest and resume.file_type == "pdf"
    text = db.get(ResumeText, resume.id) if editor else None
    return {
        "application_id": str(application.id),
        "resume_id": str(resume.id),
        "file_type": resume.file_type,
        "parse_status": resume.parse_status,
        "uploaded_at": resume.created_at.isoformat() if resume.created_at else None,
        "personal_text": editor,
        "resume_text_masked": text.text_masked if text is not None else None,
        "profile": _profile(db, resume, editor),
        "original_file": {
            "available": downloadable,
            "reason": None
            if downloadable
            else DOWNLOAD_DISABLED
            if editor
            else "only admin editors may download original résumés",
        },
        "audit_note": "this view was written to the audit log with your stated purpose",
    }


@router.get("/{posting_id}/applicants/{application_id}/resume/file", response_model=None)
def applicant_resume_file(
    posting_id: uuid.UUID,
    application_id: uuid.UUID,
    db: DbDep,
    editor: EditorDep,  # admin viewers: 403
    settings: SettingsDep,
    store: StoreDep,
    purpose: PurposeHeader = None,
) -> Response:
    why = require_purpose(purpose)
    application = _applicant(db, posting_id, application_id)
    _consented(db, settings, application)
    resume = db.get(Resume, application.resume_id) if application.resume_id else None
    if (
        resume is None
        or resume.student_id != application.student_id
        or not resume.file_uri
        or resume.file_type != "pdf"
    ):
        raise ProblemError(404, "resume_not_available", "No original PDF is stored")
    if not store.encrypted_at_rest:
        audit.record(
            db,
            editor,
            "application.resume_download_refused",
            "student_application",
            application.id,
            purpose=why,
            detail={"reason": "store_not_encrypted"},
        )
        db.commit()
        raise ProblemError(
            409, "original_download_disabled", "Download disabled", DOWNLOAD_DISABLED
        )
    data = store.read(resume.file_uri)
    audit.record(
        db,
        editor,
        "application.resume_download",
        "student_application",
        application.id,
        purpose=why,
        detail={"resume_id": str(resume.id)},
    )
    db.commit()
    return Response(
        data,
        media_type="application/pdf",
        headers={
            # Not the uploaded file name: it often contains the student's name.
            "Content-Disposition": f'attachment; filename="resume-{application.id}.pdf"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
