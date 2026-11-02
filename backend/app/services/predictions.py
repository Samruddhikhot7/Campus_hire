"""Placement outputs for POST /predictions. Serving only: nothing here fits a model.

With a promoted (production) model that passed the data gate: the application's feature row
is built exactly as in training (ml/placement/features.py) and scored by ml-service, giving a
probability, a 95% interval from bootstrap replicates, and a band. Otherwise the readiness
score: hard eligibility rules plus skill coverage, fixed published weights, labelled
"indicative, not a prediction". Every response carries model_version, data_gate_status and
data_provenance.

A promoted placement-study model (ml/placement_study, trained on the SIMULATED UBS data) is
scored from a study record built from the parsed résumé (ml/placement_study/real_record.py):
masked text, résumé-stated academics (unverified), skills and counts. It has no posting
features, so the posting is recorded but not used. Its answer is a likely/unlikely call at the
validation-chosen threshold with the precision and recall there, the placed rate, the number
of positives, data_provenance "synthetic", the gate status "passed (synthetic: not evidence for
real students)" and the simulation banner (CLAUDE.md rules 1, 6 and 9).

A study model with the frozen BERT step needs the résumé text's embedding, which takes seconds
on a CPU. If ml-service has it cached (by text hash) the answer is immediate; otherwise the
prediction is stored as "pending", an embedding job goes on the embeddings queue
(app/services/prediction_job.py) and POST /predictions answers 202 with the job id. The worker
computes the embedding once, scores the résumé and marks the prediction "ready".

Screening comes first: a prediction (of either kind) is made only when the résumé's latest
match against the posting's current version scores at or above the fixed similarity threshold
of 0.25 (app/core/threshold.py, CLAUDE.md rule 11), compared on the raw score. Below it
POST /predictions refuses with 409 and the student is shown the match breakdown and the
recommendations instead. The posting's old match_threshold column is no longer read.

The study model was trained on a simulated outcome for one company (registry field
trained_for_company, "ubs_simulated") and has no company features: an answer for a posting of
any other company carries scope_note SCOPE_NOTE.
"""

import uuid
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.problems import ProblemError
from app.core.threshold import (
    SIMILARITY_THRESHOLD,
    THRESHOLD_POLICY,
    THRESHOLD_SOURCE,
    passes,
    score_100,
)
from app.db.models import (
    Job,
    JobPosting,
    ModelRecord,
    Prediction,
    ProfileItem,
    Resume,
    ResumeSkill,
    ResumeText,
    Skill,
)
from app.services import model_registry, skill_report
from app.services.match_job import match_stage
from app.services.ml_client import MlClient, MlServiceError
from app.services.placement_dataset import latest_match, latest_similarity, stated_academics
from app.services.taxonomy import db_taxonomy
from ml.placement.features import feature_row
from ml.placement.readiness import ACADEMICS_LABEL, LABEL, readiness
from ml.placement_study import real_record
from ml.similarity.coverage import PostingSkill

EMBEDDING_JOB_TYPE = "prediction_embedding"


class EmbeddingQueue(Protocol):
    def enqueue_embedding(self, job_id: uuid.UUID) -> None: ...


def _readiness(db: Session, resume: Resume, posting: JobPosting) -> dict[str, Any]:
    names = set(
        db.scalars(
            select(Skill.canonical_name)
            .join(ResumeSkill, ResumeSkill.skill_id == Skill.id)
            .where(ResumeSkill.resume_id == resume.id)
        )
    )
    skills = [
        PostingSkill(ps.skill.canonical_name, ps.weight, ps.requirement_type)
        for ps in posting.skills
    ]
    taxonomy = db_taxonomy(db)
    stated = stated_academics(_items(db, resume))  # as stated on the résumé (unverified)
    return readiness(
        posting.eligibility or {}, stated, names, skills, taxonomy.version if taxonomy else None
    )


def _items(db: Session, resume: Resume) -> list[dict[str, Any]]:
    return [
        {"item_type": i.item_type, "data": i.data}
        for i in db.scalars(select(ProfileItem).where(ProfileItem.resume_id == resume.id))
    ]


SCOPE_NOTE = (
    "This outlook was trained on simulated outcomes for one company. For this company it "
    "describes overall profile strength, not this company's decision."
)
DEFAULT_TRAINED_FOR = "ubs_simulated"


def scope_note(company: str | None, trained_for: str | None = DEFAULT_TRAINED_FOR) -> str | None:
    """SCOPE_NOTE when the posting's company is not the company the model was trained for
    (registry metrics.trained_for_company, e.g. "ubs_simulated" for UBS), or is unknown."""
    if company is None or not trained_for:
        return SCOPE_NOTE
    trained = trained_for.removesuffix("_simulated").replace("_", " ").casefold().strip()
    return None if company.casefold().strip() == trained else SCOPE_NOTE


def trained_for(model: ModelRecord | None) -> str | None:
    return (model.metrics or {}).get("trained_for_company", DEFAULT_TRAINED_FOR) if model else None


def threshold() -> tuple[float, str]:
    """The similarity threshold and where it comes from: fixed for every posting (rule 11)."""
    return SIMILARITY_THRESHOLD, THRESHOLD_SOURCE


def screen(db: Session, resume: Resume, posting: JobPosting) -> None:
    """Refuse (409) unless the latest match for the posting's current version reaches the fixed
    threshold. Nothing is stored: below the threshold no prediction is made."""
    match = latest_match(db, resume.id, posting.id)
    if match is None:
        raise ProblemError(409, "match_required", "Compute the match first (POST /api/v1/matches)")
    value, source = threshold()
    if not passes(match.score):
        raise ProblemError(
            409,
            "below_match_threshold",
            "The match is below the similarity threshold, so no prediction is made",
            "See the match breakdown and the recommended skills for this posting.",
            match_id=str(match.id),
            score=match.score,
            score_100=score_100(match.score),
            threshold=value,
            threshold_source=source,
            threshold_policy=THRESHOLD_POLICY,
            reasons=skill_report.low_score_reasons(match_stage(match)),
            recommendations_url=(
                f"/api/v1/recommendations?resume_id={resume.id}&posting_id={posting.posting_id}"
            ),
        )


def predict(
    db: Session,
    resume: Resume,
    posting: JobPosting,
    requested_by: uuid.UUID,
    ml: MlClient,
    queue: EmbeddingQueue | None = None,
) -> Prediction:
    screen(db, resume, posting)
    model = model_registry.production(db)
    row = Prediction(
        id=uuid.uuid4(),
        resume_id=resume.id,
        posting_version_id=posting.id,
        requested_by=requested_by,
        status="ready",
    )
    job: Job | None = None
    if model is not None and model.data_gate_status == "passed" and _is_study(model):
        job = _study_prediction(
            db, resume, model, row, ml, scope_note(posting.company.name, trained_for(model))
        )
    elif model is None or model.data_gate_status != "passed" or model.synthetic:
        result = _readiness(db, resume, posting)
        gate = model_registry.latest_gate(db)
        result["data_gate"] = (
            {
                "status": gate["status"],
                "more_positives_needed": gate["more_positives_needed"],
                "reasons": gate["reasons"],
            }
            if gate
            else {"status": "failed", "reasons": ["no placement model has been trained"]}
        )
        row.kind, row.model_version, row.data_gate_status = (
            "readiness",
            result["model_version"],
            "failed",
        )
        row.readiness = result
    else:
        similarity = latest_similarity(db, resume.id, posting.id)
        if similarity is None:
            raise ProblemError(
                409, "match_required", "Compute the match first (POST /api/v1/matches)"
            )
        text = db.get(ResumeText, resume.id)
        items = _items(db, resume)
        features = feature_row(
            stated_academics(items),
            items,
            text.text_masked if text else "",
            similarity,
            {"role_family": posting.role_family},
            resume.snapshot_date,
        )
        try:
            out = ml.predict_placement(
                str(model.artifact_uri), str(model.metrics["artifact_sha256"]), features
            )
        except MlServiceError as exc:
            raise ProblemError(503, exc.code, "ML service unavailable") from None
        row.kind, row.model_id = "probability", model.id
        row.model_version, row.data_gate_status = model.version, "passed"
        row.probability, row.ci_low, row.ci_high = out["probability"], out["ci_low"], out["ci_high"]
        row.band = out["band"]
    if job is not None:
        db.add(job)
        db.flush()  # the job row first: predictions.job_id references it
    db.add(row)
    db.commit()
    if job is not None:
        if queue is None:
            raise ProblemError(503, "embedding_queue_unavailable", "Embedding queue unavailable")
        queue.enqueue_embedding(job.id)
    return row


def _is_study(model: ModelRecord) -> bool:
    return str(model.version).startswith("placement-study-")


def study_inputs(
    db: Session, resume: Resume
) -> tuple[str, list[dict[str, Any]], list[tuple[str, str]]]:
    """What a study record is built from: masked text, profile items, (skill, category) pairs."""
    text = db.get(ResumeText, resume.id)
    skills = db.execute(
        select(Skill.canonical_name, Skill.category)
        .join(ResumeSkill, ResumeSkill.skill_id == Skill.id)
        .where(ResumeSkill.resume_id == resume.id)
        .order_by(Skill.canonical_name)
    ).all()
    return (
        text.text_masked if text else "",
        _items(db, resume),
        [(str(n), str(c)) for n, c in skills],
    )


def study_record(db: Session, resume: Resume) -> dict[str, Any]:
    text, items, skills = study_inputs(db, resume)
    return real_record.build(text, items, skills, resume.snapshot_date)


def _study_prediction(
    db: Session,
    resume: Resume,
    model: ModelRecord,
    row: Prediction,
    ml: MlClient,
    note: str | None,
) -> Job | None:
    """Score now if the embedding is cached (or not needed); else mark the row pending and
    return the embedding job to enqueue."""
    record = study_record(db, resume)
    uri, sha = str(model.artifact_uri), str(model.metrics["artifact_sha256"])
    gate = model.metrics.get("gate") or {}
    row.kind, row.model_id = "probability", model.id
    row.model_version, row.data_gate_status = model.version, "passed"
    row.data_provenance = model.data_provenance
    row.details = {
        "data_gate_display": gate.get("display_status", "passed"),
        "gate_criteria_unmet": gate.get("criteria_unmet", []),
        "banner": model.metrics.get("banner"),  # the registry record's simulation banner
        "scope_note": note,
    }
    try:
        embedding = ml.placement_embedding(uri, sha, record)
        if embedding["needed"] and not embedding["cached"]:
            job = Job(
                id=uuid.uuid4(),
                type=EMBEDDING_JOB_TYPE,
                entity="prediction",
                entity_id=row.id,
                owner_id=row.requested_by,
                status="queued",
            )
            row.status, row.job_id = "pending", job.id
            return job
        out = ml.predict_placement(uri, sha, record=record)
    except MlServiceError as exc:
        raise ProblemError(503, exc.code, "ML service unavailable") from None
    fill_study(row, model, out)
    return None


def fill_study(row: Prediction, model: ModelRecord, out: dict[str, Any]) -> None:
    """Store a study model's answer (from POST /predictions or the embeddings worker)."""
    gate = model.metrics.get("gate") or {}
    note = (row.details or {}).get("scope_note")  # set when the prediction was requested
    row.status, row.error = "ready", None
    row.probability = out["probability"]
    row.ci_low, row.ci_high = out["interval"]
    row.band = out["band"]
    row.details = {
        **out,
        "data_gate_display": gate.get("display_status", "passed"),
        "gate_criteria_unmet": gate.get("criteria_unmet", []),
        "approximations": [
            f"{name} is not parsed from résumés; the training imputer fills it"
            for name in real_record.NOT_PARSED
        ],
        "scope_note": note,
    }


def response(row: Prediction) -> dict[str, Any]:
    base = {
        "prediction_id": str(row.id),
        "status": row.status,
        "kind": row.kind,
        "model_version": row.model_version,
        "data_gate_status": row.data_gate_status,
        "data_provenance": row.data_provenance,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
    if row.status in ("pending", "failed"):
        d = row.details or {}
        out = {
            **base,
            "data_gate_status": d.get("data_gate_display", row.data_gate_status),
            "job_id": str(row.job_id) if row.job_id else None,
        }
        if row.status == "pending":
            out["note"] = "the résumé's text embedding is being computed; poll this prediction"
        else:
            out["error"] = row.error
        if d.get("banner"):
            out["banner"] = d["banner"]
        if d.get("scope_note"):
            out["scope_note"] = d["scope_note"]
        return out
    if row.kind == "probability" and row.details is not None:
        d = row.details
        out = {
            **base,
            "data_gate_status": d["data_gate_display"],
            "label": d["label"],
            "probability": d["probability"],
            "interval": d["interval"],
            "interval_note": d["interval_note"],
            "band": d["band"],
            "threshold": d["threshold"],
            "precision_at_threshold": d["precision_at_threshold"],
            "recall_at_threshold": d["recall_at_threshold"],
            "placed_rate": d["placed_rate"],
            "n_positives": d["n_positives"],
            "academics_used": d["academics_used"],
            "academics_source": ACADEMICS_LABEL,
            "gate_criteria_unmet": d["gate_criteria_unmet"],
            "approximations": d["approximations"],
            "posting_used": False,
            "scope_note": d.get("scope_note"),
        }
        if d.get("banner"):
            out["banner"] = d["banner"]
        return out
    if row.kind == "probability":
        return {
            **base,
            "probability": row.probability,
            "interval": [row.ci_low, row.ci_high],
            "band": row.band,
            "meaning": (
                "Among past students with a similar profile applying to similar postings, this "
                "share were selected. Not a guarantee."
            ),
        }
    return {**base, "label": LABEL, "readiness": row.readiness}
