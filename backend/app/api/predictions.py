"""POST /predictions: placement probability (gate passed) or the indicative readiness score.

When the promoted model needs the résumé's BERT embedding and it is not cached, POST answers
202 with the prediction id and the embedding job id; GET /predictions/{id} answers with
status "pending" until the embeddings worker has scored it, then "ready" (or "failed").

GET /predictions/{id}/explanation: the explanation of a ready probability (ml/explain), computed
on demand by the explain worker (202 while pending) and cached by model version and text hash.
"""

import uuid
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.deps import DbDep, EmbeddingQueueDep, ExplainQueueDep, MlClientDep, PrincipalDep
from app.api.postings import current_posting
from app.core.problems import ProblemError
from app.db.models import Prediction, Resume
from app.services import explanations
from app.services import predictions as svc

router = APIRouter(prefix="/predictions", tags=["predictions"])


class PredictionIn(BaseModel):
    resume_id: uuid.UUID
    posting_id: uuid.UUID


def _resume(db: DbDep, principal: PrincipalDep, resume_id: uuid.UUID) -> Resume:
    resume = db.get(Resume, resume_id)
    if resume is None or (not principal.is_admin and resume.student_id != principal.id):
        raise ProblemError(404, "resume_not_found", "Résumé not found")
    return resume


@router.post("", response_model=None, responses={202: {"description": "pending"}})
def create_prediction(
    body: PredictionIn,
    db: DbDep,
    principal: PrincipalDep,
    ml: MlClientDep,
    queue: EmbeddingQueueDep,
) -> JSONResponse | dict[str, Any]:
    resume = _resume(db, principal, body.resume_id)
    if resume.parse_status != "parsed":
        raise ProblemError(409, "resume_not_parsed", "The résumé has not been parsed")
    posting = current_posting(db, body.posting_id, admin=principal.is_admin)
    out = svc.response(svc.predict(db, resume, posting, principal.id, ml, queue))
    if out["status"] == "pending":
        location = f"/api/v1/predictions/{out['prediction_id']}"
        return JSONResponse(status_code=202, content=out, headers={"Location": location})
    return out


@router.get("/{prediction_id}")
def get_prediction(prediction_id: uuid.UUID, db: DbDep, principal: PrincipalDep) -> dict[str, Any]:
    row = db.get(Prediction, prediction_id)
    if row is None:
        raise ProblemError(404, "prediction_not_found", "Prediction not found")
    _resume(db, principal, row.resume_id)
    return svc.response(row)


@router.get(
    "/{prediction_id}/explanation", response_model=None, responses={202: {"description": "pending"}}
)
def get_explanation(
    prediction_id: uuid.UUID, db: DbDep, principal: PrincipalDep, queue: ExplainQueueDep
) -> JSONResponse | dict[str, Any]:
    row = db.get(Prediction, prediction_id)
    if row is None:
        raise ProblemError(404, "prediction_not_found", "Prediction not found")
    _resume(db, principal, row.resume_id)
    explanation = explanations.get_or_start(db, row, principal.id, queue)
    out = explanations.response(explanation, row)
    return JSONResponse(status_code=202, content=out) if out["status"] == "pending" else out
