"""The audit log: every write, and every view of one person's data with its stated purpose.
Rows are added to the caller's session; the caller commits with its own change."""

import uuid
from typing import Any, Protocol

from sqlalchemy.orm import Session

from app.db.models import AuditLog


class Actor(Protocol):
    @property
    def id(self) -> uuid.UUID: ...

    @property
    def role(self) -> str: ...


def record(
    db: Session,
    principal: Actor,
    action: str,
    entity: str,
    entity_id: object = None,
    *,
    purpose: str | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    db.add(
        AuditLog(
            actor_id=principal.id,
            actor_role=principal.role,
            action=action,
            entity=entity,
            entity_id=None if entity_id is None else str(entity_id),
            purpose=purpose,
            detail=detail or {},
        )
    )
