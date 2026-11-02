"""The real-data check, admin only (app/services/realcheck.py).

POST /admin/real-data-check/run              admin editor, header X-Purpose required: queue a run
GET  /admin/real-data-check                  the latest run's summary, with the DEMONSTRATION banner
GET  /admin/real-data-check/resumes/{ref}    one résumé: id and masked text only; X-Purpose
                                             required, and the view is audited
"""

from typing import Any

from fastapi import APIRouter

from app.api.admin import PurposeHeader, require_purpose
from app.api.deps import AdminDep, DbDep, EditorDep, RealCheckQueueDep, SettingsDep
from app.services import audit
from app.services import realcheck as svc

router = APIRouter(prefix="/admin/real-data-check", tags=["real data check"])


@router.post("/run", status_code=202)
def run_check(
    db: DbDep,
    editor: EditorDep,
    settings: SettingsDep,
    queue: RealCheckQueueDep,
    purpose: PurposeHeader = None,
) -> dict[str, Any]:
    why = require_purpose(purpose)
    run = svc.start(db, editor.id, why, settings, queue)
    audit.record(db, editor, "realcheck.run", "real_data_check", run.id, purpose=why)
    db.commit()
    return {
        "run_id": str(run.id),
        "job_id": str(run.job_id),
        "status": run.status,
        "dataset_sha256": run.dataset_sha256,
        "model_version": run.model_version,
        "data_provenance": "real",
    }


@router.get("")
def get_check(db: DbDep, _: AdminDep) -> dict[str, Any]:
    return svc.summary(db)


@router.get("/resumes/{record_ref}")
def get_resume(
    record_ref: str, db: DbDep, admin: AdminDep, purpose: PurposeHeader = None
) -> dict[str, Any]:
    why = require_purpose(purpose)
    out = svc.resume_view(db, record_ref)
    audit.record(db, admin, "realcheck.view_resume", "real_data_check", record_ref, purpose=why)
    db.commit()
    return out
