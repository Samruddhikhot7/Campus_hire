"""Postings get the admin-set match threshold that screens a résumé before any prediction.

A combined match score (0 to 1) at or above job_postings.match_threshold lets POST /predictions
run; below it, no prediction is made. NULL means the placement office has not set one yet, and
predictions for that posting are refused until it does: there is no default.

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("job_postings", sa.Column("match_threshold", sa.Float(), nullable=True))
    op.create_check_constraint(
        "ck_job_postings_match_threshold",
        "job_postings",
        "match_threshold IS NULL OR (match_threshold >= 0 AND match_threshold <= 1)",
    )


def downgrade() -> None:
    op.drop_constraint("ck_job_postings_match_threshold", "job_postings", type_="check")
    op.drop_column("job_postings", "match_threshold")
