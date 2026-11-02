"""Model registry for admins: list records (with the gate result) and promote a candidate."""

import uuid
from typing import Any

from fastapi import APIRouter
from sqlalchemy import select

from app.api.deps import AdminDep, DbDep, EditorDep
from app.core.problems import ProblemError
from app.db.models import ModelApproval, ModelRecord
from app.services import audit, model_registry

router = APIRouter(prefix="/admin/models", tags=["models"])


def _out(r: ModelRecord) -> dict[str, Any]:
    return {
        "id": str(r.id),
        "name": r.name,
        "task": r.task,
        "version": r.version,
        "algorithm": r.algorithm,
        "representation": r.representation,
        "status": r.status,
        "data_gate_status": r.data_gate_status,
        "synthetic": r.synthetic,
        "dataset_name": r.dataset_name,
        "data_fingerprint": r.data_fingerprint,
        "gate": r.metrics.get("gate"),
        "data_provenance": r.data_provenance,
        # The serving cell (the only placement-study record, CLAUDE.md rule 10): validation and
        # test scores, its rank among the 12 cells and the reference arms, and its statement.
        "selection": r.metrics.get("selection"),
        "arm": r.metrics.get("arm"),
        "validation_pr_auc": r.metrics.get("validation_pr_auc"),
        "validation_pr_auc_se": r.metrics.get("validation_pr_auc_se"),
        "test_a": r.metrics.get("test_a"),
        "chosen_model": r.metrics.get("chosen_model"),
        "retirement": r.metrics.get("retirement"),
        "embedding_model": r.metrics.get("embedding_model"),
        "explanation": r.metrics.get("explanation"),
        "promotion_checklist": model_registry.checklist(r)
        if model_registry.is_serving_cell(r)
        else None,
        "trained_for_company": r.metrics.get("trained_for_company"),
        "model_version": r.version,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "promoted_at": r.promoted_at.isoformat() if r.promoted_at else None,
    }


@router.get("")
def list_models(db: DbDep, _: AdminDep) -> list[dict[str, Any]]:
    rows = db.scalars(select(ModelRecord).order_by(ModelRecord.created_at.desc()).limit(50))
    return [_out(r) for r in rows]


@router.get("/candidates")
def list_candidates(db: DbDep, _: AdminDep) -> list[dict[str, Any]]:
    """The "Chosen model" panel: only the serving cell (candidate or production), newest first."""
    rows = db.scalars(
        select(ModelRecord)
        .where(
            ModelRecord.name == model_registry.SERVING_NAME,
            ModelRecord.version.startswith(model_registry.STUDY_VERSION_PREFIX),
            ModelRecord.status.in_(("candidate", "production")),
        )
        .order_by(ModelRecord.created_at.desc())
    )
    out = []
    for r in rows:
        approvals = db.scalars(select(ModelApproval).where(ModelApproval.model_id == r.id))
        out.append(
            {
                **_out(r),
                "metrics": r.metrics,
                # The second approver: an admin editor other than the one who promotes.
                "approvals": [
                    {"by": str(a.approved_by), "at": a.created_at.isoformat()} for a in approvals
                ],
            }
        )
    return out


@router.get("/{model_id}")
def get_model(model_id: uuid.UUID, db: DbDep, _: AdminDep) -> dict[str, Any]:
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise ProblemError(404, "model_not_found", "Model not found")
    return {**_out(row), "metrics": row.metrics, "model_card": row.model_card}


@router.post("/{model_id}/approve")
def approve_model(model_id: uuid.UUID, db: DbDep, editor: EditorDep) -> dict[str, Any]:
    """The second approver: an admin editor other than the one who will promote."""
    try:
        model_registry.approve(db, model_id, editor.id)
    except model_registry.PromotionRefusedError as exc:
        db.rollback()
        raise ProblemError(409, "approval_refused", "Model cannot be approved", str(exc)) from None
    audit.record(db, editor, "model.approve", "model", model_id)
    db.commit()
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise ProblemError(404, "model_not_found", "Model not found")
    return _out(row)


@router.post("/{model_id}/promote")
def promote_model(model_id: uuid.UUID, db: DbDep, editor: EditorDep) -> dict[str, Any]:
    """Needs the passing checklist and an approval by another admin editor."""
    try:
        row = model_registry.promote(db, model_id, editor.id)
    except model_registry.PromotionRefusedError as exc:
        db.rollback()
        raise ProblemError(409, "promotion_refused", "Model cannot be promoted", str(exc)) from None
    audit.record(db, editor, "model.promote", "model", model_id)
    db.commit()
    return _out(row)
