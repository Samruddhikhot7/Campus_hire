"""Feedback analytics, admin only (app/services/feedback.py):

POST /admin/feedback/import      admin editor, audited
GET  /admin/feedback/analytics   any admin; counts only
GET  /admin/feedback/aspects     any admin
PUT  /admin/feedback/aspects     admin editor, audited; re-analyses the stored texts
"""

from typing import Annotated, Any

from fastapi import APIRouter, Header, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from app.api.deps import AdminDep, DbDep, EditorDep, SettingsDep
from app.core.problems import ProblemError
from app.services import audit, idempotency
from app.services import feedback as svc
from ml.feedback.aspects import MAX_ASPECTS, AspectConfigError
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
    """Aspect x sentiment counts per drive or company. No feedback text, for any role."""
    return svc.analytics(db)


class AspectsIn(BaseModel):
    aspects: dict[str, list[str]] = Field(min_length=1, max_length=MAX_ASPECTS)
    fallback_aspect: str = Field(min_length=1, max_length=40)


@router.get("/aspects")
def get_aspects(db: DbDep, admin: AdminDep) -> dict[str, Any]:
    return svc.aspects(db)


@router.put("/aspects")
def put_aspects(body: AspectsIn, db: DbDep, editor: EditorDep) -> dict[str, Any]:
    try:
        out = svc.save_aspects(db, body.aspects, body.fallback_aspect, editor.id)
    except AspectConfigError as exc:
        db.rollback()
        raise ProblemError(
            422, "invalid_feedback_aspects", "Invalid feedback aspects", str(exc)
        ) from None
    except IntegrityError:  # another editor saved a version at the same moment
        db.rollback()
        raise ProblemError(
            409, "feedback_aspects_changed", "The aspects were changed meanwhile; reload"
        ) from None
    audit.record(
        db,
        editor,
        "feedback.aspects_update",
        "feedback_aspect_config",
        out["version"],
        detail={"aspects": list(out["aspects"]), "reanalysed": out["reanalysed"]},
    )
    db.commit()
    return out
