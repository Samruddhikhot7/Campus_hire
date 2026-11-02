"""Retire the placement-study candidates removed by project decision (rows are kept).

The project serves one model, the serving cell (CLAUDE.md rule 10). Records named
"rule_winner", "best_of_12" or "overall" (the rule winner's earlier name) become status
"retired" with metrics.retirement.reason "removed by project decision". Nothing is deleted.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-01
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

REMOVED = "('rule_winner', 'best_of_12', 'overall')"


def upgrade() -> None:
    op.execute(
        f"""
        UPDATE model_registry
        SET status = 'retired',
            metrics = metrics || jsonb_build_object(
                'retirement',
                jsonb_build_object(
                    'reason', 'removed by project decision',
                    'previous_status', status,
                    'at', now()
                )
            )
        WHERE name IN {REMOVED}
          AND version LIKE 'placement-study-%'
          AND status <> 'retired'
        """  # noqa: S608 - constant text, no input
    )


def downgrade() -> None:
    # Retirement is a decision, not a schema change: the rows stay retired.
    pass
