"""Recommendations (confirmed skills, curated catalogues, what-if cache, progress) and feedback
analytics.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def upgrade() -> None:
    op.add_column(
        "resume_skills",
        sa.Column("confirmed_by_student", sa.Boolean(), nullable=False, server_default="false"),
    )
    op.add_column("resume_skills", sa.Column("confirmed_at", sa.DateTime(timezone=True)))
    op.create_table(
        "catalogue_imports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("kind", sa.String(16), nullable=False, index=True),
        sa.Column("file_sha256", sa.String(64), nullable=False),
        sa.Column("rows", sa.Integer(), nullable=False),
        sa.Column("content", postgresql.JSONB(), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint("kind IN ('prerequisites', 'resources')", name="ck_catalogue_kind"),
    )
    op.create_table(
        "recommendations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "resume_id",
            sa.Uuid(),
            sa.ForeignKey("resumes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id", ondelete="CASCADE")
        ),
        sa.Column("request_key", sa.String(64), nullable=False, unique=True),
        sa.Column("requested_by", sa.Uuid(), nullable=False),
        sa.Column("model_version", sa.Text()),
        sa.Column("text_sha256", sa.String(64)),
        sa.Column("candidates", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("listed_skills", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("what_if_status", sa.String(16), nullable=False),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("jobs.id", ondelete="SET NULL")),
        sa.Column("error", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint(
            "what_if_status IN ('pending', 'ready', 'failed', 'not_available')",
            name="ck_recommendations_wi",
        ),
    )
    op.create_table(
        "what_if_results",
        sa.Column("cache_key", sa.String(64), primary_key=True),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("text_sha256", sa.String(64), nullable=False, index=True),
        sa.Column("skill", sa.String(80), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("ci_low", sa.Float()),
        sa.Column("ci_high", sa.Float()),
        sa.Column("probability_base", sa.Float(), nullable=False),
        sa.Column("probability_with", sa.Float(), nullable=False),
        sa.Column("data_provenance", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
    )
    op.create_table(
        "recommendation_progress",
        sa.Column(
            "recommendation_id",
            sa.Uuid(),
            sa.ForeignKey("recommendations.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("skill", sa.String(80), primary_key=True),
        sa.Column("done", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
    )
    op.create_table(
        "feedback_imports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("file_sha256", sa.String(64), nullable=False),
        sa.Column("rows_total", sa.Integer(), nullable=False),
        sa.Column("rows_imported", sa.Integer(), nullable=False),
        sa.Column("rows_dropped_no_consent", sa.Integer(), nullable=False),
        sa.Column("rows_dropped_invalid", sa.Integer(), nullable=False),
        sa.Column("method_version", sa.String(64), nullable=False),
        sa.Column("imported_by", sa.Uuid(), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
    )
    op.create_table(
        "feedback_entries",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "import_id",
            sa.Uuid(),
            sa.ForeignKey("feedback_imports.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("drive_or_company", sa.String(200), nullable=False, index=True),
        sa.Column("date", sa.Date()),
        sa.Column("text_masked", sa.Text(), nullable=False),
        sa.Column("aspects", postgresql.JSONB(), nullable=False),
        sa.Column("method_version", sa.String(64), nullable=False),
    )


def downgrade() -> None:
    for table in (
        "feedback_entries",
        "feedback_imports",
        "recommendation_progress",
        "what_if_results",
        "recommendations",
        "catalogue_imports",
    ):
        op.drop_table(table)
    op.drop_column("resume_skills", "confirmed_at")
    op.drop_column("resume_skills", "confirmed_by_student")
