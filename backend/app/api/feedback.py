"""Feedback analytics, admin only: POST /admin/feedback/import (editor), GET
/admin/feedback/analytics. app/services/feedback.py."""

from typing import Annotated, Any

from fastapi import APIRouter, Header, UploadFile

from app.api.deps import AdminDep, DbDep, EditorDep, SettingsDep
from app.core.problems import ProblemError
from app.services import audit, idempotency
from app.services import feedback as svc
from ml.feedback.importer import FeedbackImportError

router = APIRouter(prefix="/admin/feedback", tags=["feedback"])


@router.post("/import")
def import_feedback(
    file: UploadFile,
    db: DbDep,
    editor: EditorDep,
    settings: SettingsDep,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> dict[str, Any]:
    path = "/admin/feedback/import"
    if (seen := idempotency.replay(db, editor.id, idempotency_key, path)) is not None:
        return dict(seen.response)
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise ProblemError(413, "too_large", "File too large")
    try:
        out = svc.import_csv(db, data, editor.id)
    except FeedbackImportError as exc:
        raise ProblemError(
            422, "invalid_feedback_file", "Invalid feedback file", str(exc)
        ) from None
    audit.record(db, editor, "feedback.import", "feedback_import", out["import_id"])
    db.commit()
    idempotency.remember(db, editor.id, idempotency_key, path, 200, out)
    return out


@router.get("/analytics")
def feedback_analytics(db: DbDep, admin: AdminDep) -> dict[str, Any]:
    """Counts for every admin; consented sample comments for admin editors only."""
    return svc.analytics(db, samples=admin.role == "admin_editor")
