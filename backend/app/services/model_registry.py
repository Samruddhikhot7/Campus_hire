"""model_registry: import training records and promote candidates.

    python -m app.services.model_registry import < results/placement/<run>/registry.json

A record with status gate_failed is stored with the gate result in metrics, so the admin screen
and the readiness responses can say how many more positives are needed. Promotion is a
separate admin action (POST /api/v1/admin/models/{id}/promote).

The project serves ONE model, the serving cell (record name "serving_choice", CLAUDE.md rule 10):
no other placement-study record is imported, and only the serving cell is promoted, when it is
a candidate that passes the promotion checklist: data gate, calibration, leakage audit and
explanation fidelity. The former candidates "rule_winner", "best_of_12" (and "overall") are
retired by migration 0008, not deleted. A synthetic record (data_provenance "synthetic",
from ml/placement_study) may be promoted when its gate passed; everything it serves then carries
data_provenance "synthetic" and the simulation banner (CLAUDE.md rules 1 and 6). Nothing is
ever promoted automatically.
"""

import json
import sys
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ModelApproval, ModelRecord
from app.db.session import get_sessionmaker

PLACEMENT_TASK = "placement_selection"
SERVING_NAME = "serving_choice"
STUDY_VERSION_PREFIX = "placement-study-"
ONLY_SERVING_CELL = (
    "only the serving cell (serving_choice) is registered and promoted (project decision)"
)


class PromotionRefusedError(ValueError):
    pass


def is_serving_cell(row: ModelRecord) -> bool:
    return row.name == SERVING_NAME and str(row.version).startswith(STUDY_VERSION_PREFIX)


def checklist(row: ModelRecord) -> list[dict[str, Any]]:
    """The promotion checklist of the serving cell; every item must pass."""
    metrics = row.metrics or {}
    calibration = metrics.get("calibration") or {}
    if isinstance(calibration, str):  # ml/placement records store the method name
        calibration = {"method": calibration}
    leakage = metrics.get("leakage_audit") or {}
    fidelity = (metrics.get("explanation") or {}).get("fidelity") or {}
    if fidelity.get("kind") == "exact":
        fidelity_ok, fidelity_detail = True, "exact: the served model is explained itself"
    elif fidelity.get("spearman") is not None:
        fidelity_ok = True
        fidelity_detail = (
            f"companion model: Spearman {fidelity['spearman']:.2f}, label agreement "
            f"{fidelity['label_agreement']:.2f} on {fidelity.get('split', 'validation')}"
        )
    else:
        fidelity_ok, fidelity_detail = False, "no explanation built (make placement-study-explain)"
    return [
        {
            "item": "data gate",
            "passed": row.data_gate_status == "passed",
            "detail": row.data_gate_status,
        },
        {
            "item": "calibration",
            "passed": bool(calibration.get("method")),
            "detail": calibration.get("method") or "not recorded",
        },
        {
            "item": "leakage audit",
            "passed": leakage.get("passed") is True,
            "detail": "passed" if leakage.get("passed") is True else "not passed or not run",
        },
        {"item": "explanation fidelity", "passed": fidelity_ok, "detail": fidelity_detail},
    ]


def import_record(db: Session, record: dict[str, Any]) -> ModelRecord:
    if record["status"] not in ("gate_failed", "candidate"):
        raise ValueError("only gate_failed or candidate records can be imported")
    if str(record["version"]).startswith(STUDY_VERSION_PREFIX) and record["name"] != SERVING_NAME:
        raise ValueError(ONLY_SERVING_CELL)
    row = db.get(ModelRecord, uuid.UUID(record["id"])) or ModelRecord(id=uuid.UUID(record["id"]))
    row.name = record["name"]
    row.task = record["task"]
    row.version = record["version"]
    row.algorithm = record.get("algorithm")
    row.representation = record.get("representation")
    row.hyperparams = record.get("hyperparams") or {}
    row.artifact_uri = record.get("artifact_uri")
    row.dataset_name = record["dataset_name"]
    row.data_fingerprint = record["data_fingerprint"]
    row.synthetic = bool(record["synthetic"])
    row.data_provenance = record.get("data_provenance") or (
        "synthetic" if row.synthetic else "real"
    )
    if row.synthetic != (row.data_provenance == "synthetic"):
        raise ValueError("the record's synthetic flag and data_provenance disagree")
    row.data_gate_status = record["data_gate_status"]
    row.metrics = {**record["metrics"], "artifact_sha256": record.get("artifact_sha256")}
    row.model_card = record.get("model_card")
    row.status = record["status"]
    db.add(row)
    db.commit()
    return row


def promote(db: Session, model_id: uuid.UUID, by: uuid.UUID) -> ModelRecord:
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise PromotionRefusedError("model not found")
    reasons = []
    if row.status != "candidate":
        reasons.append(f"status is {row.status}, not candidate")
    if not is_serving_cell(row):
        reasons.append(ONLY_SERVING_CELL)
    else:
        reasons += [f"{c['item']}: {c['detail']}" for c in checklist(row) if not c["passed"]]
    if row.synthetic and not str(row.version).startswith("placement-study-"):
        reasons.append("synthetic records are served only from the simulation study")
    if not row.artifact_uri or not row.metrics.get("artifact_sha256"):
        reasons.append("no model artifact")
    approvers = set(
        db.scalars(select(ModelApproval.approved_by).where(ModelApproval.model_id == row.id))
    )
    if not approvers - {by}:
        reasons.append("a second admin editor must approve first (POST /admin/models/{id}/approve)")
    if reasons:
        raise PromotionRefusedError("; ".join(reasons))
    for current in db.scalars(
        select(ModelRecord).where(ModelRecord.task == row.task, ModelRecord.status == "production")
    ):
        current.status = "retired"
    db.flush()
    row.status, row.promoted_at, row.promoted_by = "production", datetime.now(UTC), by
    db.commit()
    return row


def approve(db: Session, model_id: uuid.UUID, by: uuid.UUID) -> ModelApproval:
    """The second approver of a promotion. The checklist must already pass."""
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise PromotionRefusedError("model not found")
    if not is_serving_cell(row):
        raise PromotionRefusedError(ONLY_SERVING_CELL)
    failed = [f"{c['item']}: {c['detail']}" for c in checklist(row) if not c["passed"]]
    if failed:
        raise PromotionRefusedError("; ".join(failed))
    existing = db.scalar(
        select(ModelApproval).where(
            ModelApproval.model_id == model_id, ModelApproval.approved_by == by
        )
    )
    if existing is not None:
        return existing
    approval = ModelApproval(model_id=model_id, approved_by=by)
    db.add(approval)
    db.commit()
    return approval


def production(db: Session, task: str = PLACEMENT_TASK) -> ModelRecord | None:
    return db.scalar(
        select(ModelRecord).where(ModelRecord.task == task, ModelRecord.status == "production")
    )


def latest_gate(db: Session, task: str = PLACEMENT_TASK) -> dict[str, Any] | None:
    row = db.scalar(
        select(ModelRecord).where(ModelRecord.task == task).order_by(ModelRecord.created_at.desc())
    )
    return row.metrics.get("gate") if row else None


def main(argv: list[str] | None = None) -> int:
    if (argv or sys.argv[1:]) != ["import"]:
        print(
            "usage: python -m app.services.model_registry import < registry.json", file=sys.stderr
        )
        return 2
    record = json.load(sys.stdin)
    with get_sessionmaker()() as session:
        row = import_record(session, record)
        print({"id": str(row.id), "status": row.status, "data_gate_status": row.data_gate_status})
    return 0


if __name__ == "__main__":
    sys.exit(main())
