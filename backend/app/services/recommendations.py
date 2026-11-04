"""GET /recommendations: the skills to focus on and to improve (docs/recommend.md).

Method 1, posting-based (ml/recommend/plan.py), whenever a posting is chosen: computed in the
request, it needs no model. Its inputs are the posting's current version, the skills the student
confirmed, the profile items, the open postings (demand), the curated catalogues loaded into
skills.prerequisites and skills.resources, and the academics the résumé states.

Method 2, the model-based what-if (ml/recommend/whatif.py), a second opinion, only while the
serving cell is in production with its data gate passed. Candidates: the posting skills the
student has not confirmed or, with no posting, the stored training-split skill lift (only
entries with a stored bootstrap interval; nothing is filled in). The
serving pipeline runs on the `recommend` queue (BERT is slow on a CPU), never in the request.
Results are cached per (model version, résumé record hash, skill) in what_if_results, so a later
request, or another posting with the same candidate, reuses them.

status: "below_threshold" when the résumé's match is below the fixed similarity threshold
(Method 1 is still shown, no what-if is run); "pending" while the what-if job runs; else "ready".
"""

import hashlib
import json
import math
import uuid
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.problems import ProblemError
from app.core.threshold import passes
from app.db.models import (
    Job,
    JobPosting,
    ModelRecord,
    PostingSkill,
    Recommendation,
    RecommendationProgress,
    Resume,
    ResumeSkill,
    Skill,
    WhatIfResult,
)
from app.services import catalogues, model_registry, skill_report
from app.services.admin_reports import BANNER
from app.services.match_job import match_stage
from app.services.placement_dataset import latest_match, profile_items, stated_academics
from app.services.predictions import scope_note, study_record, trained_for
from app.services.taxonomy import db_taxonomy
from ml.recommend import plan
from ml.recommend import whatif_inputs as whatif
from ml.similarity.coverage import PostingSkill as Requirement

JOB_TYPE = "recommend_what_if"
JOB_FUNCTION = "app.services.recommendation_job.run_recommend_job"
METHOD_WHAT_IF = "model_what_if"
POSTING_NOTE = (
    "Posting-based: from this posting's listed skills and the skills you confirmed. No model "
    "is used, so this is not a prediction."
)


class RecommendQueue(Protocol):
    def enqueue_recommendation(self, job_id: uuid.UUID) -> None: ...


def _sha(*parts: object) -> str:
    return hashlib.sha256("\0".join(str(p) for p in parts).encode()).hexdigest()


def record_sha256(record: dict[str, Any]) -> str:
    """Hash of the model record (masked text and the fields built from it): the what-if cache's
    'text hash'."""
    return hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()


def what_if_key(model_version: str, text_sha256: str, skill: str) -> str:
    return _sha(model_version, text_sha256, skill)


def confirmed_skills(db: Session, resume: Resume) -> set[str]:
    return set(
        db.scalars(
            select(Skill.canonical_name)
            .join(ResumeSkill, ResumeSkill.skill_id == Skill.id)
            .where(ResumeSkill.resume_id == resume.id, ResumeSkill.confirmed_by_student)
        )
    )


def serving_model(db: Session) -> ModelRecord | None:
    model = model_registry.production(db)
    if model and model.data_gate_status == "passed" and model_registry.is_serving_cell(model):
        return model
    return None


def _posting_method(
    db: Session, resume: Resume, posting: JobPosting, confirmed: set[str]
) -> dict[str, Any]:
    taxonomy = db_taxonomy(db)
    if taxonomy is None:
        raise ProblemError(409, "taxonomy_empty", "No skill taxonomy has been imported")
    open_postings = db.scalars(
        select(JobPosting)
        .options(selectinload(JobPosting.skills).selectinload(PostingSkill.skill))
        .where(JobPosting.is_current, JobPosting.status == "open")
    )
    items = profile_items(db, resume.id)
    return plan.recommend(
        [
            Requirement(ps.skill.canonical_name, ps.weight, ps.requirement_type)
            for ps in posting.skills
        ],
        confirmed,
        items,
        taxonomy,
        plan.demand([ps.skill.canonical_name for ps in p.skills] for p in open_postings),
        {ps.skill.canonical_name: list(ps.skill.resources or []) for ps in posting.skills}
        if catalogues.resources_active(db)
        else {},
        catalogues.prerequisites(db),
        posting.eligibility or {},
        stated_academics(items),
    )


def _found_in_text(db: Session, resume: Resume, posting: JobPosting) -> set[str] | None:
    """The posting skills the latest similarity result found in the résumé text (None: no
    match yet)."""
    match = latest_match(db, resume.id, posting.id)
    if match is None:
        return None
    return {str(r["skill"]) for r in match_stage(match)["matched_skills"]}


def skill_feedback(db: Session, resume: Resume, posting: JobPosting) -> dict[str, Any]:
    """Method 1 and the skill report for one résumé and posting version, read only: no
    recommendation row is stored and no job is started (the admin applicant views use it)."""
    method1 = _posting_method(db, resume, posting, confirmed_skills(db, resume))
    found = _found_in_text(db, resume, posting)
    return {
        "skill_categories": skill_report.skill_categories(method1["skills"], found),
        "job_suggestions": skill_report.job_suggestions(posting.title, method1["skills"], found),
        "focus_skills": method1["focus_skills"],
        "improve_skills": method1["improve_skills"],
        "eligibility": method1["eligibility"],
        "model_version": plan.VERSION,
        "note": method1["note"],
    }


def stored_lift(model: ModelRecord) -> dict[str, dict[str, Any]] | None:
    """skill -> its stored training-split lift, only for entries whose lift and bootstrap
    interval are both present and finite. None when the model stores no lift at all."""
    lift = (model.metrics or {}).get("skill_lift")
    if not lift:
        return None
    out: dict[str, dict[str, Any]] = {}
    for t in lift.get("top", []):
        value, interval = t.get("lift"), t.get("interval")
        if (
            isinstance(value, int | float)
            and math.isfinite(value)
            and isinstance(interval, list | tuple)
            and len(interval) == 2
            and all(isinstance(v, int | float) and math.isfinite(v) for v in interval)
            and interval[0] <= interval[1]
        ):
            out[str(t["skill"])] = {
                "lift": float(value),
                "interval": [float(interval[0]), float(interval[1])],
                "support": t.get("support"),
                "split": lift.get("split", "train"),
            }
    return out


def lift_candidates(
    lift: dict[str, dict[str, Any]], known: set[str], confirmed: set[str]
) -> list[str]:
    """The stored lift's skills (in stored order) that exist in the taxonomy and the student has
    not confirmed, at most 15."""
    names = [n for n in lift if n in known and n not in confirmed]
    return names[: whatif.CANDIDATES_WITHOUT_POSTING]


def _lift_candidates(db: Session, model: ModelRecord, confirmed: set[str]) -> list[str] | None:
    """None when the model stores no lift."""
    lift = stored_lift(model)
    if lift is None:
        return None
    return lift_candidates(lift, set(db.scalars(select(Skill.canonical_name))), confirmed)


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "not_available", "reason": reason, "results": []}


def _cached(db: Session, model_version: str, text_sha: str, names: list[str]) -> dict[str, Any]:
    keys = {what_if_key(model_version, text_sha, n): n for n in names}
    rows = db.scalars(select(WhatIfResult).where(WhatIfResult.cache_key.in_(list(keys))))
    return {keys[r.cache_key]: r for r in rows}


def _what_if_rows(found: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "skill": name,
            "delta": r.delta,
            "interval": [r.ci_low, r.ci_high],
            "probability_with": r.probability_with,
            "probability_base": r.probability_base,
        }
        for name, r in found.items()
    ]
    return sorted(rows, key=lambda r: (-r["delta"], r["skill"]))


def get(
    db: Session,
    resume: Resume,
    posting: JobPosting | None,
    requested_by: uuid.UUID,
    queue: RecommendQueue | None,
) -> dict[str, Any]:
    confirmed = confirmed_skills(db, resume)
    method1 = _posting_method(db, resume, posting, confirmed) if posting else None
    below = False
    model = serving_model(db)
    candidates: list[str] = []
    what_if: dict[str, Any]
    match = None
    if posting is not None:
        match = latest_match(db, resume.id, posting.id)
        below = bool(match and not passes(match.score))
    if model is None:
        what_if = _unavailable("no serving model in production with its data gate passed")
    elif posting is not None and match is None:
        what_if = _unavailable("compute the match first (POST /api/v1/matches)")
    elif below:
        what_if = _unavailable("the match is below the similarity threshold")
    else:
        if posting is not None:
            names = {s.canonical_name for s in (ps.skill for ps in posting.skills)}
            candidates = sorted(names - confirmed)
            lift = None
        else:
            lift = _lift_candidates(db, model, confirmed)
            candidates = lift or []
        if posting is None and lift is None:
            what_if = _unavailable("this model stores no skill lift (make placement-study-lift)")
        else:
            what_if = {"status": "ready", "results": []}
    row = _recommendation(db, resume, posting, requested_by, model, candidates, method1)
    if model is not None and what_if["status"] == "ready" and candidates:
        found = _cached(db, str(model.version), str(row.text_sha256), candidates)
        if len(found) == len(candidates):
            row.what_if_status, row.error = "ready", None
            what_if = {"status": "ready", "results": _what_if_rows(found), "cache_hit": True}
        else:
            what_if = _start(db, row, requested_by, queue)
    elif what_if["status"] == "not_available":
        row.what_if_status = "not_available"
    db.commit()
    return response(db, row, resume, posting, method1, model, what_if, below)


def _recommendation(
    db: Session,
    resume: Resume,
    posting: JobPosting | None,
    requested_by: uuid.UUID,
    model: ModelRecord | None,
    candidates: list[str],
    method1: dict[str, Any] | None,
) -> Recommendation:
    text_sha = record_sha256(study_record(db, resume)) if model is not None else None
    version = str(model.version) if model is not None else None
    listed = sorted(
        {r["skill"] for r in (method1 or {}).get("focus_skills", [])}
        | {r["skill"] for r in (method1 or {}).get("improve_skills", [])}
        | (set(candidates) if posting is None else set())
    )
    key = _sha(resume.id, posting.id if posting else "-", version, text_sha, ",".join(candidates))
    row = db.scalar(select(Recommendation).where(Recommendation.request_key == key))
    if row is None:
        row = Recommendation(
            id=uuid.uuid4(),
            resume_id=resume.id,
            posting_version_id=posting.id if posting else None,
            request_key=key,
            requested_by=requested_by,
            model_version=version,
            text_sha256=text_sha,
            candidates=candidates,
            listed_skills=listed,
            what_if_status="not_available",
        )
        db.add(row)
        db.flush()
    else:
        row.listed_skills = listed
    return row


def _start(
    db: Session, row: Recommendation, requested_by: uuid.UUID, queue: RecommendQueue | None
) -> dict[str, Any]:
    pending = row.what_if_status == "pending" and row.job_id is not None
    if not pending:
        if queue is None:
            raise ProblemError(503, "recommend_queue_unavailable", "Recommend queue unavailable")
        job = Job(
            id=uuid.uuid4(),
            type=JOB_TYPE,
            entity="recommendation",
            entity_id=row.id,
            owner_id=requested_by,
            status="queued",
        )
        db.add(job)
        db.flush()
        row.what_if_status, row.job_id, row.error = "pending", job.id, None
        db.commit()
        queue.enqueue_recommendation(job.id)
    return {"status": "pending", "job_id": str(row.job_id), "results": []}


def _done(db: Session, row: Recommendation) -> set[str]:
    return set(
        db.scalars(
            select(RecommendationProgress.skill).where(
                RecommendationProgress.recommendation_id == row.id, RecommendationProgress.done
            )
        )
    )


def response(
    db: Session,
    row: Recommendation,
    resume: Resume,
    posting: JobPosting | None,
    method1: dict[str, Any] | None,
    model: ModelRecord | None,
    what_if: dict[str, Any],
    below: bool,
) -> dict[str, Any]:
    done = _done(db, row)
    by_skill = {r["skill"]: r for r in what_if.get("results", [])}

    def rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in items:
            change = by_skill.get(r["skill"])
            out.append(
                {
                    **r,
                    "done": r["skill"] in done,
                    "what_if": {"delta": change["delta"], "interval": change["interval"]}
                    if change
                    else None,
                }
            )
        return out

    if method1 is not None:
        focus, improve = rows(method1["focus_skills"]), rows(method1["improve_skills"])
    else:
        lift = (stored_lift(model) if model is not None else None) or {}
        focus, improve = _what_if_focus(db, what_if, done, lift), []
    uses_model = model is not None and what_if["status"] != "not_available"
    provenance = str(model.data_provenance) if uses_model and model else "not_applicable"
    if uses_model and model is not None:
        what_if = {**what_if, "label": whatif.label(provenance), "method": METHOD_WHAT_IF}
    company = posting.company.name if posting is not None else None
    status = (
        "below_threshold" if below else "pending" if what_if["status"] == "pending" else "ready"
    )
    out: dict[str, Any] = {
        "recommendation_id": str(row.id),
        "status": status,
        "resume_id": str(resume.id),
        "posting_id": str(posting.posting_id) if posting else None,
        "posting_version": posting.version if posting else None,
        "company": company,
        "method": [
            m
            for m in (plan.METHOD if method1 else None, METHOD_WHAT_IF if uses_model else None)
            if m
        ],
        "focus_skills": focus,
        "improve_skills": improve,
        "what_if": what_if,
        "model_version": f"{plan.VERSION}+{model.version}"
        if uses_model and model
        else plan.VERSION,
        "data_gate_status": (
            ((model.metrics or {}).get("gate") or {}).get("display_status", "passed")
            if uses_model and model
            else "not_applicable"
        ),
        "data_provenance": provenance,
        "scope_note": scope_note(company, trained_for(model)) if uses_model else POSTING_NOTE,
    }
    if method1 is not None and posting is not None:
        found = _found_in_text(db, resume, posting)
        out["skill_categories"] = skill_report.skill_categories(method1["skills"], found)
        out["job_suggestions"] = skill_report.job_suggestions(
            posting.title, method1["skills"], found
        )
    if method1 is not None:
        for key in (
            "eligibility",
            "ordering",
            "ordering_note",
            "prerequisite_cycle",
            "demand_note",
            "rules",
            "note",
            "n_focus",
            "n_improve",
        ):
            out[key] = method1[key]
    if provenance == "synthetic" and model is not None:
        # The record's simulation banner; the canonical text if an older record lacks it.
        out["banner"] = (model.metrics or {}).get("banner") or BANNER
    return out


def _what_if_focus(
    db: Session, what_if: dict[str, Any], done: set[str], lift: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """With no posting: the lift candidates ranked by the what-if change (once it is ready), each
    with its stored training-split lift and interval."""
    results = what_if.get("results", [])
    active = catalogues.resources_active(db)
    resources = {
        s.canonical_name: list(s.resources or [])
        for s in db.scalars(
            select(Skill).where(Skill.canonical_name.in_([r["skill"] for r in results]))
        )
        if active
    }
    return [
        {
            "skill": r["skill"],
            "reason": f"what-if: adding it changes the estimate by {100 * r['delta']:+.1f} points",
            "evidence_level": 0,
            "priority": r["delta"],
            "order": i + 1,
            "resource": resources.get(r["skill"]) or None,
            "resource_note": None if resources.get(r["skill"]) else plan.NO_RESOURCE,
            "done": r["skill"] in done,
            "what_if": {"delta": r["delta"], "interval": r["interval"]},
            "lift": lift.get(r["skill"]),
        }
        for i, r in enumerate(results[: plan.SHOW])
    ]


def mark_progress(db: Session, row: Recommendation, skill: str, done: bool) -> dict[str, Any]:
    if skill not in (row.listed_skills or []):
        raise ProblemError(
            422, "skill_not_listed", "This skill is not on this recommendation", skill=skill
        )
    progress = db.get(RecommendationProgress, (row.id, skill))
    if progress is None:
        progress = RecommendationProgress(recommendation_id=row.id, skill=skill, done=done)
        db.add(progress)
    progress.done = done
    db.commit()
    return {"recommendation_id": str(row.id), "skill": skill, "done": done}
