"""Skill recommendations (app/services/recommendations.py, docs/recommend.md).

GET  /recommendations?resume_id=&posting_id=   focus and improve skills; posting_id optional
                                               (without it, only the model what-if over the
                                               stored skill lift)
POST /recommendations/{id}/progress            mark a listed skill done (or not done)

A student sees only their own résumé; an admin any.
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from app.api.deps import DbDep, PrincipalDep, RecommendQueueDep
from app.api.postings import current_posting
from app.api.predictions import _resume
from app.core.problems import ProblemError
from app.db.models import Recommendation
from app.services import recommendations as svc

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


class ProgressIn(BaseModel):
    skill: str = Field(min_length=1, max_length=80)
    done: bool = True


@router.get("")
def get_recommendations(
    resume_id: Annotated[uuid.UUID, Query()],
    db: DbDep,
    principal: PrincipalDep,
    queue: RecommendQueueDep,
    posting_id: Annotated[uuid.UUID | None, Query()] = None,
) -> dict[str, Any]:
    resume = _resume(db, principal, resume_id)
    if resume.parse_status != "parsed":
        raise ProblemError(409, "resume_not_parsed", "The résumé has not been parsed")
    posting = current_posting(db, posting_id, admin=principal.is_admin) if posting_id else None
    return svc.get(db, resume, posting, principal.id, queue)


@router.post("/{recommendation_id}/progress")
def mark_progress(
    recommendation_id: uuid.UUID, body: ProgressIn, db: DbDep, principal: PrincipalDep
) -> dict[str, Any]:
    row = db.get(Recommendation, recommendation_id)
    if row is None:
        raise ProblemError(404, "recommendation_not_found", "Recommendation not found")
    _resume(db, principal, row.resume_id)  # a student marks only their own
    return svc.mark_progress(db, row, body.skill, body.done)
