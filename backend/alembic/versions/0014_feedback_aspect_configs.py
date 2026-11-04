"""Admin-configured feedback aspects: one append-only row per saved configuration. Additive: no
existing table or row is changed.

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "feedback_aspect_configs",
        sa.Column("version", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("aspects", postgresql.JSONB(), nullable=False),
        sa.Column("fallback_aspect", sa.String(40), nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
    )


def downgrade() -> None:
    op.drop_table("feedback_aspect_configs")
