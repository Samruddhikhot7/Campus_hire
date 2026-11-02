"""Datasets registry with provenance; data_provenance on model_registry and predictions.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PROVENANCE = "data_provenance IN ('real', 'synthetic')"


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False, unique=True),
        sa.Column("provenance", sa.String(16), nullable=False),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("label_definition", sa.Text(), nullable=False),
        sa.Column("n_rows", sa.Integer(), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("consent_basis", sa.Text(), nullable=False),
        sa.Column("details", postgresql.JSONB(), nullable=False),
        sa.Column("registered_at", sa.DateTime(timezone=True), server_default=sa.text("now()"),
                  nullable=False),
        sa.CheckConstraint("provenance IN ('real', 'synthetic')", name="ck_datasets_provenance"),
    )
    op.add_column("model_registry", sa.Column("data_provenance", sa.String(16),
                                              server_default="real", nullable=False))
    op.create_check_constraint("ck_model_registry_provenance", "model_registry", PROVENANCE)
    op.add_column("predictions", sa.Column("data_provenance", sa.String(16),
                                           server_default="real", nullable=False))
    op.create_check_constraint("ck_predictions_provenance", "predictions", PROVENANCE)
    op.add_column("predictions", sa.Column("details", postgresql.JSONB()))


def downgrade() -> None:
    op.drop_column("predictions", "details")
    op.drop_constraint("ck_predictions_provenance", "predictions", type_="check")
    op.drop_column("predictions", "data_provenance")
    op.drop_constraint("ck_model_registry_provenance", "model_registry", type_="check")
    op.drop_column("model_registry", "data_provenance")
    op.drop_table("datasets")
