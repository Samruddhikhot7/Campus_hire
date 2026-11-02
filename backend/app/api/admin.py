"""Admin routes for the placement office: overview, student drill-down, shortlist with an override
log, governance, the audit log and the dead-letter jobs. Admin viewers read; admin editors act.
Viewing one student's data needs a stated purpose (header X-Purpose) and is audited. No
sensitive attribute is collected, so none can be shown.
"""

import math
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select

from app.api.deps import AdminDep, DbDep, EditorDep, PageDep, SettingsDep, paginate
from app.api.postings import current_posting
from app.core import csv_safe
from app.core.problems import ProblemError
from app.core.redis import redis_from_settings
from app.core.threshold import SIMILARITY_THRESHOLD, THRESHOLD_POLICY, THRESHOLD_SOURCE, score_100
from app.db.models import (
    Analysis,
    Annotation,
    AuditLog,
    Company,
    Consent,
    DeletionRequest,
    Explanation,
    Job,
    JobPosting,
    Prediction,
    ProfileItem,
    Resume,
    ResumeText,
    ShortlistOverride,
    SimilarityResult,
    StudentApplication,
)
from app.services import analyses as analyses_svc
from app.services import audit, explanations, predictions, realcheck
from app.services.admin_reports import BANNER as SIMULATION_BANNER

router = APIRouter(prefix="/admin", tags=["admin"])

PurposeHeader = Annotated[str | None, Header(alias="X-Purpose")]
HISTOGRAM_BINS = 10


def require_purpose(purpose: str | None) -> str:
    if not purpose or not purpose.strip():
        raise ProblemError(
            428, "purpose_required", "State a purpose", "send the header X-Purpose: <why>"
        )
    return purpose.strip()


def histogram(values: list[float], bins: int = HISTOGRAM_BINS) -> list[dict[str, Any]]:
    counts = [0] * bins
    for v in values:
        counts[min(int(v * bins), bins - 1)] += 1
    return [{"from": i / bins, "to": (i + 1) / bins, "count": c} for i, c in enumerate(counts)]


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval of k out of n (None when n is 0)."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": wilson(k, n)}


def _stated_graduation_years(db: DbDep) -> dict[uuid.UUID, int]:
    """Each student's graduation year as stated on their latest parsed résumé (the latest year
    among its education entries)."""
    latest: dict[uuid.UUID, uuid.UUID] = {}
    for r in db.scalars(
        select(Resume).where(Resume.external_ref.is_(None)).order_by(Resume.created_at)
    ):
        latest[r.student_id] = r.id
    by_resume = {rid: student for student, rid in latest.items()}
    out: dict[uuid.UUID, int] = {}
    for item in db.scalars(
        select(ProfileItem).where(
            ProfileItem.item_type == "education", ProfileItem.resume_id.in_(list(by_resume))
        )
    ):
        value = _field(((item.data or {}).get("fields") or {}).get("graduation_year"))
        try:
            year = int(str(value))
        except ValueError:
            continue
        student = by_resume[item.resume_id]
        out[student] = max(year, out.get(student, year))
    return out


@router.get("/overview")
def overview(
    db: DbDep,
    _: AdminDep,
    batch: Annotated[int | None, Query(description="graduation year on the résumé")] = None,
    company_id: Annotated[uuid.UUID | None, Query()] = None,
) -> dict[str, Any]:
    """Cohort counts. Filters: batch (the graduation year as stated on the student's latest
    résumé: academic data is read only from the résumé) and company. No sensitive attribute is
    collected, so none can be a filter."""
    analyses = list(db.scalars(select(Analysis)))
    versions = {p.id: p for p in db.scalars(select(JobPosting))}
    years = _stated_graduation_years(db)
    in_batch: set[uuid.UUID] | None = None
    if batch is not None:
        in_batch = {student for student, year in years.items() if year == batch}
    if company_id is not None:
        analyses = [
            a
            for a in analyses
            if (v := versions.get(a.posting_version_id)) is not None and v.company_id == company_id
        ]
    if in_batch is not None:
        analyses = [a for a in analyses if a.student_id in in_batch]
    resumes = list(db.scalars(select(Resume).where(Resume.external_ref.is_(None))))
    if in_batch is not None:
        resumes = [r for r in resumes if r.student_id in in_batch]
    if company_id is not None:
        analysed = {a.student_id for a in analyses}
        resumes = [r for r in resumes if r.student_id in analysed]
    total = len(resumes)
    parsed = sum(r.parse_status == "parsed" for r in resumes)
    failed = sum(r.parse_status in ("failed", "rejected") for r in resumes)

    by_family: dict[str, list[float]] = {}
    shares: dict[uuid.UUID, dict[str, Any]] = {}
    prediction_ids: list[uuid.UUID] = []
    for a in analyses:
        gate = (a.stages.get("gate") or {}).get("payload") or {}
        v = versions.get(a.posting_version_id)
        if gate.get("score") is not None:
            by_family.setdefault((v.role_family if v else None) or "unspecified", []).append(
                float(gate["score"])
            )
        # Only analyses gated by the fixed threshold count: legacy ones used other thresholds.
        if v is not None and gate.get("passed") is not None:
            row = shares.setdefault(
                v.posting_id,
                {"posting_id": str(v.posting_id), "below": 0, "n": 0, "n_legacy": 0},
            )
            if a.threshold_policy == THRESHOLD_POLICY:
                row["n"] += 1
                row["below"] += gate.get("passed") is False
            else:
                row["n_legacy"] += 1
        pid = (a.stages.get("predict") or {}).get("prediction_id")
        if pid:
            prediction_ids.append(uuid.UUID(pid))
    current = {v.posting_id: v for v in versions.values() if v.is_current}
    companies = {c.id: c for c in db.scalars(select(Company))}
    below_threshold = []
    for posting_id, row in sorted(shares.items(), key=lambda kv: str(kv[0])):
        v = current.get(posting_id)
        company = companies.get(v.company_id) if v else None
        below_threshold.append(
            {
                **row,
                "title": v.title if v else None,
                "company": company.name if company else None,
                "threshold": SIMILARITY_THRESHOLD,
                "share_below": _rate(row["below"], row["n"]),
            }
        )
    outlooks = (
        list(
            db.scalars(
                select(Prediction).where(
                    Prediction.id.in_(prediction_ids), Prediction.status == "ready"
                )
            )
        )
        if prediction_ids
        else []
    )
    labels = Counter(str(predictions.response(p).get("label") or p.kind) for p in outlooks)
    provenances = sorted({p.data_provenance for p in outlooks})
    batches = sorted(set(years.values()))
    return {
        "filters": {
            "batch": batch,
            "company_id": str(company_id) if company_id else None,
            "batches": batches,
            "companies": [
                {"id": str(c.id), "name": c.name}
                for c in sorted(companies.values(), key=lambda c: c.name)
            ],
            "note": "batch is the graduation year as stated on the student's latest résumé; "
            "students whose résumé states none are left out when a batch is chosen",
        },
        "students": len({r.student_id for r in resumes}),
        "resumes": total,
        "resumes_parsed": parsed,
        "parse_failure_rate": (failed / total) if total else None,
        "parse_failure": _rate(failed, total),
        "n_parse_failures": failed,
        "analyses": len(analyses),
        "match_distribution": {
            family: {"n": len(v), "histogram": histogram(v)}
            for family, v in sorted(by_family.items())
        },
        "below_threshold": below_threshold,
        "outlook_labels": {
            "n": len(outlooks),
            "counts": dict(sorted(labels.items())),
            "shares": {k: _rate(v, len(outlooks)) for k, v in sorted(labels.items())},
            "model_data_provenance": provenances,
        },
        "data_provenance": "real",
        "banner": SIMULATION_BANNER if "synthetic" in provenances else None,
        "note": "Counts of this deployment's records. Outlook labels come from the serving model, "
        "trained on simulated data.",
    }


ACADEMICS_SOURCE = "as stated on the résumé"
# Profile fields that are numbers or codes, not personal text: what an admin viewer sees.
ACADEMIC_FIELDS = (
    "degree",
    "branch",
    "graduation_year",
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "entrance_percentile",
)


def _field(value: Any) -> Any:
    return value.get("value") if isinstance(value, dict) and "value" in value else value


def _profile(db: DbDep, resume: Resume, personal_text: bool) -> dict[str, Any]:
    """The parsed profile. Admin viewers get academics and skills only, never personal text."""
    prof = analyses_svc.profile(db, resume)
    academics = []
    for item in prof["items"]:
        if item["item_type"] != "education":
            continue
        fields = (item["data"] or {}).get("fields") or {}
        academics.append({k: _field(fields.get(k)) for k in ACADEMIC_FIELDS if k in fields})
    counts = Counter(i["item_type"] for i in prof["items"])
    out: dict[str, Any] = {
        "academics": academics,
        "academics_source": ACADEMICS_SOURCE,
        "skills": prof["skills"],
        "item_counts": dict(sorted(counts.items())),
    }
    if personal_text:
        out["items"] = prof["items"]
    return out


def _outlook(db: DbDep, a: Analysis) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    pid = (a.stages.get("predict") or {}).get("prediction_id")
    prediction = db.get(Prediction, uuid.UUID(pid)) if pid else None
    if prediction is None:
        return None, None
    explanation = db.scalar(select(Explanation).where(Explanation.prediction_id == prediction.id))
    return predictions.response(prediction), (
        explanations.response(explanation, prediction) if explanation is not None else None
    )


@router.get("/students/{student_id}")
def student_detail(
    student_id: uuid.UUID, db: DbDep, admin: AdminDep, purpose: PurposeHeader = None
) -> dict[str, Any]:
    """One student's case: profile, résumé, matches, outlooks, explanations and audit trail.
    Needs a stated purpose (audited). Admin viewers see no personal text: no masked résumé
    text and no profile items, only academics (as stated on the résumé) and skills.

    Only students who applied in the app (at least one `student_applications` row) can be
    viewed. A résumé upload, a plain analysis, a prediction or a recommendation is not an
    application: such a student answers 404, as an unknown one does."""
    why = require_purpose(purpose)
    applied = db.scalar(
        select(StudentApplication.id).where(StudentApplication.student_id == student_id).limit(1)
    )
    if applied is None:
        raise ProblemError(404, "student_not_found", "No application from this student")
    resumes = list(
        db.scalars(
            select(Resume).where(Resume.student_id == student_id).order_by(Resume.created_at.desc())
        )
    )
    if not resumes:
        raise ProblemError(404, "student_not_found", "No résumé for this student")
    personal_text = admin.role == "admin_editor"
    found = list(
        db.scalars(
            select(Analysis)
            .where(Analysis.student_id == student_id)
            .order_by(Analysis.created_at.desc())
        )
    )
    audit.record(db, admin, "student.view", "student", student_id, purpose=why)
    db.commit()
    versions = {
        p.id: p
        for p in db.scalars(
            select(JobPosting).where(JobPosting.id.in_([a.posting_version_id for a in found]))
        )
    }
    latest = resumes[0]
    text = db.get(ResumeText, latest.id) if personal_text else None
    analyses_out = []
    provenances: set[str] = set()
    for a in found:
        outlook, explanation = _outlook(db, a)
        if outlook is not None:
            provenances.add(str(outlook.get("data_provenance")))
        v = versions.get(a.posting_version_id)
        analyses_out.append(
            {
                "analysis_id": str(a.id),
                "posting_id": str(a.posting_id),
                "posting_version": a.posting_version,
                "posting_title": v.title if v else None,
                "company": v.company.name if v else None,
                "status": a.status,
                "match": (a.stages.get("match") or {}).get("payload"),
                "gate": (a.stages.get("gate") or {}).get("payload"),
                "outlook": outlook,
                "explanation": explanation,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
        )
    trail = list(
        db.scalars(
            select(AuditLog)
            .where(AuditLog.entity == "student", AuditLog.entity_id == str(student_id))
            .order_by(AuditLog.created_at.desc())
            .limit(100)
        )
    )
    return {
        "student_id": str(student_id),
        "personal_text": personal_text,
        "profile": _profile(db, latest, personal_text),
        "resumes": [
            {
                "resume_id": str(r.id),
                "parse_status": r.parse_status,
                "parse_error": r.parse_error,
                "file_type": r.file_type,
                "created_at": r.created_at.isoformat(),
            }
            for r in resumes
        ],
        "resume_text_masked": text.text_masked if text is not None else None,
        "analyses": analyses_out,
        "audit_trail": [
            {
                "at": e.created_at.isoformat(),
                "actor_id": str(e.actor_id),
                "actor_role": e.actor_role,
                "action": e.action,
                "purpose": e.purpose,
            }
            for e in trail
        ],
        "data_provenance": "real",
        "outlook_data_provenance": sorted(provenances),
        "banner": SIMULATION_BANNER if "synthetic" in provenances else None,
        "audit_note": "this view was written to the audit log with your stated purpose",
    }


# ----------------------------------------------------------------------------- shortlist


class OverrideIn(BaseModel):
    posting_id: uuid.UUID
    student_id: uuid.UUID
    action: str = Field(pattern="^(include|exclude)$")
    reason: str = Field(min_length=1, max_length=2000)

    @field_validator("reason")
    @classmethod
    def _reason(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a reason is required")
        return v.strip()


def reason(match: dict[str, Any], gate: dict[str, Any]) -> str:
    """One sentence from the stored match: the threshold and the mandatory skills."""

    def names(rows: list[dict[str, Any]] | None, kind: str) -> list[str]:
        return [str(r.get("skill")) for r in rows or [] if r.get("requirement_type") == kind]

    found = names(match.get("matched_skills"), "mandatory")
    missing = names(match.get("missing_skills"), "mandatory")
    score, threshold = gate.get("score"), gate.get("threshold")
    parts = []
    if score is not None and threshold is not None:
        # The stored decision for this analysis; score_100 rounds down, so it agrees with it.
        side = "at or above" if score >= threshold else "below"
        shown, cut = score_100(score), score_100(threshold)
        parts.append(f"match {shown}/100 is {side} the {cut}/100 threshold")
    if found:
        parts.append("has mandatory " + ", ".join(found[:4]))
    if missing:
        parts.append("missing mandatory " + ", ".join(missing[:4]))
    return "; ".join(parts) or "no match breakdown stored"


def _shortlist(db: DbDep, posting: JobPosting) -> list[dict[str, Any]]:
    """Students who applied to the posting (student_applications), by their newest ready
    analysis of its current version. A student who only ran an analysis is not listed."""
    applied = set(
        db.scalars(
            select(StudentApplication.student_id).where(
                StudentApplication.posting_id == posting.posting_id
            )
        )
    )
    latest: dict[uuid.UUID, Analysis] = {}
    for a in db.scalars(
        select(Analysis)
        .where(Analysis.posting_version_id == posting.id, Analysis.status == "ready")
        .order_by(Analysis.created_at)
    ):
        if a.student_id in applied:
            latest[a.student_id] = a  # the newest analysis per student
    overrides: dict[uuid.UUID, ShortlistOverride] = {}
    for o in db.scalars(
        select(ShortlistOverride)
        .where(ShortlistOverride.posting_id == posting.posting_id)
        .order_by(ShortlistOverride.created_at)
    ):
        overrides[o.student_id] = o
    rows: list[dict[str, Any]] = []
    for student, a in latest.items():
        gate = (a.stages.get("gate") or {}).get("payload") or {}
        match = (a.stages.get("match") or {}).get("payload") or {}
        pid = (a.stages.get("predict") or {}).get("prediction_id")
        prediction = db.get(Prediction, uuid.UUID(pid)) if pid else None
        served = prediction if prediction is not None and prediction.status == "ready" else None
        chosen = overrides.get(student)
        rows.append(
            {
                "student_id": str(student),
                "analysis_id": str(a.id),
                "match_score": gate.get("score"),
                "threshold": gate.get("threshold"),
                "passed_gate": gate.get("passed"),
                "breakdown": {k: match.get(k) for k in ("coverage", "lexical", "semantic")},
                "weights_status": match.get("weights_status"),
                "reason": reason(match, gate),
                "outlook_probability": served.probability if served else None,
                "outlook_interval": [served.ci_low, served.ci_high] if served else None,
                "outlook_label": (prediction.details or {}).get("label") if prediction else None,
                "outlook_data_provenance": served.data_provenance if served else None,
                # The call's quality at its threshold, shown wherever the call is (rule 9).
                "outlook_quality": {
                    k: (served.details or {}).get(k)
                    for k in (
                        "threshold",
                        "precision_at_threshold",
                        "recall_at_threshold",
                        "placed_rate",
                        "n_positives",
                    )
                }
                if served and served.kind == "probability"
                else None,
                "outlook_model_version": served.model_version if served else None,
                "override": {
                    "action": chosen.action,
                    "reason": chosen.reason,
                    "at": chosen.created_at.isoformat(),
                }
                if chosen
                else None,
            }
        )

    def key(r: dict[str, Any]) -> tuple[float, float]:
        score, outlook = r["match_score"], r["outlook_probability"]
        return (
            -(score if score is not None else -1.0),
            -(outlook if outlook is not None else -1.0),
        )

    rows.sort(key=key)
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows


@router.get("/shortlist", response_model=None)
def shortlist(
    db: DbDep,
    admin: AdminDep,
    response: Response,
    page: PageDep,
    posting_id: Annotated[uuid.UUID, Query()],
    format: Annotated[str, Query(pattern="^(json|csv)$")] = "json",
) -> Response | dict[str, Any]:
    """Applicants ranked for a posting by match score, then outlook. Decisions are people's."""
    posting = current_posting(db, posting_id, admin=True)
    rows = _shortlist(db, posting)
    synthetic = any(r["outlook_data_provenance"] == "synthetic" for r in rows)
    if format == "csv":
        fields = [
            "rank",
            "student_id",
            "match_score",
            "threshold",
            "passed_gate",
            "reason",
            "outlook_probability",
            "outlook_label",
            "outlook_data_provenance",
        ]
        # CLAUDE.md rule 1: synthetic tables say so in the export. Cells are made formula-safe.
        text = csv_safe.write(rows, fields, "SIMULATION: synthetic data" if synthetic else None)
        return Response(text, media_type="text/csv")
    return {
        "posting_id": str(posting.posting_id),
        "posting_version": posting.version,
        "threshold": SIMILARITY_THRESHOLD,
        "threshold_source": THRESHOLD_SOURCE,
        "n": len(rows),
        "students": paginate(response, rows, page),
        "model_version": None,
        "data_provenance": "real",
        "outlook_data_provenance": "synthetic" if synthetic else None,
        "banner": SIMULATION_BANNER if synthetic else None,
        "note": "Outlooks come from the serving model, trained on simulated data; the shortlist "
        "supports people's decisions and makes none.",
    }


@router.post("/shortlist/overrides", status_code=201)
def add_override(body: OverrideIn, db: DbDep, editor: EditorDep) -> dict[str, Any]:
    current_posting(db, body.posting_id, admin=True)
    row = ShortlistOverride(
        posting_id=body.posting_id,
        student_id=body.student_id,
        action=body.action,
        reason=body.reason,
        by=editor.id,
    )
    db.add(row)
    audit.record(
        db,
        editor,
        "shortlist.override",
        "posting",
        body.posting_id,
        detail={"student_id": str(body.student_id), "action": body.action, "reason": body.reason},
    )
    db.commit()
    return {"override_id": str(row.id), "action": row.action, "reason": row.reason}


@router.get("/shortlist/overrides")
def list_overrides(
    db: DbDep,
    _: AdminDep,
    response: Response,
    page: PageDep,
    posting_id: Annotated[uuid.UUID, Query()],
) -> list[dict[str, Any]]:
    rows = list(
        db.scalars(
            select(ShortlistOverride)
            .where(ShortlistOverride.posting_id == posting_id)
            .order_by(ShortlistOverride.created_at.desc())
        )
    )
    return [
        {
            "student_id": str(o.student_id),
            "action": o.action,
            "reason": o.reason,
            "by": str(o.by),
            "at": o.created_at.isoformat(),
        }
        for o in paginate(response, rows, page)
    ]


# ----------------------------------------------------------------------------- governance


@router.get("/governance")
def governance(db: DbDep, _: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    latest: dict[uuid.UUID, Consent] = {}
    for c in db.scalars(select(Consent).order_by(Consent.created_at, Consent.id)):
        latest[c.student_id] = c
    now = datetime.now(UTC)
    since = now - timedelta(days=30)
    requests = list(db.scalars(select(DeletionRequest).order_by(DeletionRequest.created_at)))
    pending = [d for d in requests if d.status == "requested"]
    by_task = db.execute(
        select(
            Annotation.task,
            func.count(),
            func.count(func.distinct(Annotation.resume_id)),
            func.count(func.distinct(Annotation.annotator_id)),
        ).group_by(Annotation.task)
    ).all()
    to_annotate = db.scalar(select(func.count()).where(Resume.external_ref.is_not(None))) or 0
    return {
        "consent": {
            "policy_version": settings.consent_policy_version,
            "active": sum(
                c.granted and c.policy_version == settings.consent_policy_version
                for c in latest.values()
            ),
            "withdrawn": sum(not c.granted for c in latest.values()),
            "older_policy": sum(
                c.granted and c.policy_version != settings.consent_policy_version
                for c in latest.values()
            ),
            "students_in_log": len(latest),
        },
        "deletion_requests": dict(
            db.execute(
                select(DeletionRequest.status, func.count()).group_by(DeletionRequest.status)
            ).all()
        ),
        "deletion_pending_oldest_days": (now - pending[0].created_at).days if pending else None,
        "retention": {
            "status": "not_configured",
            "note": "no scheduled retention job exists yet; deletion requests are recorded here "
            "and carried out by an operator",
        },
        "annotations": db.scalar(select(func.count()).select_from(Annotation)) or 0,
        "annotation_progress": {
            "resumes_loaded_for_annotation": to_annotate,
            "by_task": [
                {"task": t, "labels": n, "resumes": r, "annotators": k} for t, n, r, k in by_task
            ],
        },
        "audit_entries_last_30_days": db.scalar(
            select(func.count()).where(AuditLog.created_at >= since)
        )
        or 0,
        "data_provenance": "real",
    }


def _quantiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p50": None, "p90": None, "max": None}
    v = sorted(values)

    def pick(q: float) -> float:
        return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]

    return {"n": len(v), "p50": pick(0.5), "p90": pick(0.9), "max": v[-1]}


@router.get("/operations")
def operations(db: DbDep, _: AdminDep) -> dict[str, Any]:
    """Job queue, parser failures, job latency and drift indicators (ids and codes only)."""
    now = datetime.now(UTC)
    since = now - timedelta(days=30)
    queue = [
        {"type": t, "status": st, "count": n}
        for t, st, n in db.execute(
            select(Job.type, Job.status, func.count()).group_by(Job.type, Job.status)
        ).all()
    ]
    durations: dict[str, list[float]] = {}
    waits: dict[str, list[float]] = {}
    for j in db.scalars(select(Job).where(Job.finished_at >= since)):
        if j.started_at and j.finished_at:
            durations.setdefault(j.type, []).append((j.finished_at - j.started_at).total_seconds())
            waits.setdefault(j.type, []).append((j.started_at - j.queued_at).total_seconds())
    resumes = list(db.scalars(select(Resume).where(Resume.created_at >= now - timedelta(weeks=8))))
    failures = [r for r in resumes if r.parse_status in ("failed", "rejected")]
    weekly: dict[str, dict[str, int]] = {}
    for r in resumes:
        week = r.created_at.date().isocalendar()
        key = f"{week.year}-W{week.week:02d}"
        row = weekly.setdefault(key, {"k": 0, "n": 0})
        row["n"] += 1
        row["k"] += r.parse_status in ("failed", "rejected")
    match_weekly: dict[str, list[float]] = {}
    for created, score in db.execute(
        select(SimilarityResult.created_at, SimilarityResult.score).where(
            SimilarityResult.status == "succeeded",
            SimilarityResult.score.is_not(None),
            SimilarityResult.created_at >= now - timedelta(weeks=8),
        )
    ).all():
        if score is None:
            continue
        week = created.date().isocalendar()
        match_weekly.setdefault(f"{week.year}-W{week.week:02d}", []).append(float(score))
    check = realcheck.summary(db)  # the latest run; its coverage against the training reference
    return {
        "queue": queue,
        "latency_seconds": {
            t: {"run": _quantiles(v), "wait": _quantiles(waits.get(t, []))}
            for t, v in sorted(durations.items())
        },
        "latency_note": "job run and wait times over the last 30 days; request latency is in the "
        "API logs (request ids)",
        "parser_failures": {
            "by_code": dict(Counter(r.parse_error or r.parse_status for r in failures)),
            "recent": [
                {
                    "resume_id": str(r.id),
                    "code": r.parse_error or r.parse_status,
                    "at": r.created_at.isoformat(),
                }
                for r in sorted(failures, key=lambda r: r.created_at, reverse=True)[:20]
            ],
        },
        "drift": {
            "note": "indicators only: no alert limits are configured",
            "parse_failure_by_week": [
                {"week": w, **_rate(v["k"], v["n"])} for w, v in sorted(weekly.items())
            ],
            "match_score_by_week": [
                {"week": w, "n": len(v), "mean": sum(v) / len(v)}
                for w, v in sorted(match_weekly.items())
            ],
            "real_data_vocabulary": check.get("vocabulary_coverage"),
        },
        "data_provenance": "real",
    }


@router.get("/audit-log")
def audit_log(
    db: DbDep,
    _: AdminDep,
    response: Response,
    page: PageDep,
    action: Annotated[str | None, Query()] = None,
    entity: Annotated[str | None, Query()] = None,
) -> list[dict[str, Any]]:
    query = select(AuditLog).order_by(AuditLog.created_at.desc())
    if action:
        query = query.where(AuditLog.action == action)
    if entity:
        query = query.where(AuditLog.entity == entity)
    rows = list(db.scalars(query))
    return [
        {
            "id": str(r.id),
            "at": r.created_at.isoformat(),
            "actor_id": str(r.actor_id),
            "actor_role": r.actor_role,
            "action": r.action,
            "entity": r.entity,
            "entity_id": r.entity_id,
            "purpose": r.purpose,
            "detail": r.detail,
        }
        for r in paginate(response, rows, page)
    ]


@router.get("/jobs/dead-letter")
def dead_letter(
    db: DbDep, _: AdminDep, settings: SettingsDep, response: Response, page: PageDep
) -> dict[str, Any]:
    """Jobs that failed their last retry: the job status table, and RQ's failed registries."""
    rows = list(
        db.scalars(select(Job).where(Job.status == "failed").order_by(Job.finished_at.desc()))
    )
    registries: dict[str, int | None] = {}
    try:
        from rq import Queue
        from rq.registry import FailedJobRegistry

        connection = redis_from_settings(settings)
        for name in (
            settings.rq_queue,
            settings.rq_embeddings_queue,
            settings.rq_predict_queue,
            settings.rq_explain_queue,
            settings.rq_recommend_queue,
            settings.rq_realcheck_queue,
            settings.rq_study_queue,
        ):
            registries[name] = len(FailedJobRegistry(queue=Queue(name, connection=connection)))
    except Exception:
        registries = {}
    return {
        "jobs": [
            {
                "job_id": str(j.id),
                "type": j.type,
                "entity": j.entity,
                "error": j.error,
                "attempts": j.attempts,
                "finished_at": j.finished_at.isoformat() if j.finished_at else None,
            }
            for j in paginate(response, rows, page)
        ],
        "rq_failed_registries": registries,
    }
