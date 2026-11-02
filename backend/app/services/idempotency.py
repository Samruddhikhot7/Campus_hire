"""Idempotency keys on uploads: a request repeated with the same Idempotency-Key header (same
user, same path) gets the first answer again instead of a second upload."""

import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.core.problems import ProblemError
from app.db.models import IdempotencyKey

MAX_KEY = 128


def replay(
    db: Session, principal_id: uuid.UUID, key: str | None, path: str
) -> IdempotencyKey | None:
    if not key:
        return None
    if len(key) > MAX_KEY:
        raise ProblemError(422, "idempotency_key_too_long", "Idempotency-Key is too long")
    row = db.get(IdempotencyKey, (principal_id, key))
    if row is not None and row.path != path:
        raise ProblemError(422, "idempotency_key_reused", "This key was used for another request")
    return row


def remember(
    db: Session,
    principal_id: uuid.UUID,
    key: str | None,
    path: str,
    status_code: int,
    body: dict[str, Any],
) -> None:
    if key:
        db.add(
            IdempotencyKey(
                principal_id=principal_id,
                key=key,
                path=path,
                status_code=status_code,
                response=body,
            )
        )
        db.commit()
