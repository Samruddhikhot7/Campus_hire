"""Explanations of predictions (ml/explain): status, cache key, result.

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "explanations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "prediction_id",
            sa.Uuid(),
            sa.ForeignKey("predictions.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("jobs.id", ondelete="SET NULL")),
        sa.Column("cache_key", sa.String(64), nullable=False),
        sa.Column("text_sha256", sa.String(64), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("method", sa.String(32)),
        sa.Column("data_provenance", sa.String(16), nullable=False),
        sa.Column("result", postgresql.JSONB()),
        sa.Column("cache_hit", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("error", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"),
                  nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('pending', 'ready', 'failed')",
                           name="ck_explanations_status"),
        sa.CheckConstraint("data_provenance IN ('real', 'synthetic')",
                           name="ck_explanations_provenance"),
    )
    op.create_index("ix_explanations_cache_key", "explanations", ["cache_key"])


def downgrade() -> None:
    op.drop_table("explanations")
