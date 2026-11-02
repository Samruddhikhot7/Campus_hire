"""Asynchronous predictions: status (pending, ready, failed), the embedding job, an error code.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "predictions",
        sa.Column("status", sa.String(16), server_default="ready", nullable=False),
    )
    op.create_check_constraint(
        "ck_predictions_status", "predictions", "status IN ('pending', 'ready', 'failed')"
    )
    op.add_column(
        "predictions",
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("jobs.id", ondelete="SET NULL")),
    )
    op.add_column("predictions", sa.Column("error", sa.String(64)))


def downgrade() -> None:
    op.drop_column("predictions", "error")
    op.drop_column("predictions", "job_id")
    op.drop_constraint("ck_predictions_status", "predictions", type_="check")
    op.drop_column("predictions", "status")
