"""Keep failed analyses: a retry adds a new row instead of deleting the failed one. The unique key
on analyses becomes a partial unique index that leaves failed rows out. Additive: no row is
deleted or rewritten.

Revision ID: 0013
Revises: 0012
Create Date: 2026-11-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KEY = ["student_id", "resume_text_hash", "posting_version_id", "threshold_policy"]


def upgrade() -> None:
    op.drop_constraint("uq_analyses_version_policy", "analyses", type_="unique")
    op.create_index(
        "uq_analyses_version_active",
        "analyses",
        KEY,
        unique=True,
        postgresql_where=sa.text("status <> 'failed'"),
    )


def downgrade() -> None:
    duplicates = op.get_bind().scalar(
        sa.text(
            f"SELECT count(*) FROM (SELECT 1 FROM analyses GROUP BY {', '.join(KEY)} "  # noqa: S608 - constant column names
            "HAVING count(*) > 1) d"
        )
    )
    if duplicates:
        # Going back would mean deleting kept failed analyses: refuse instead.
        raise RuntimeError(
            f"refusing to downgrade 0013: {duplicates} analyses have earlier failed attempts "
            "that the old unique key cannot hold. Export them first."
        )
    op.drop_index("uq_analyses_version_active", table_name="analyses")
    op.create_unique_constraint("uq_analyses_version_policy", "analyses", KEY)
