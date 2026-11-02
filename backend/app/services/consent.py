"""Student consent: the latest row of the consent log decides (grant or withdrawal)."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Consent


def latest(db: Session, student_id: uuid.UUID) -> Consent | None:
    return db.scalar(
        select(Consent)
        .where(Consent.student_id == student_id)
        .order_by(Consent.created_at.desc(), Consent.id.desc())
        .limit(1)
    )


def active(db: Session, student_id: uuid.UUID, policy_version: str) -> bool:
    row = latest(db, student_id)
    return row is not None and row.granted and row.policy_version == policy_version
