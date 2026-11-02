"""Analyses, consent, audit log, shortlist overrides, model approvals, idempotency keys, the real
data check; company active flag and posting visibility. Additive only.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def _ts(name: str = "created_at", *, nullable: bool = False) -> sa.Column:  # type: ignore[type-arg]
    return sa.Column(
        name, sa.DateTime(timezone=True), server_default=None if nullable else NOW, nullable=nullable
    )


def upgrade() -> None:
    op.add_column(
        "companies", sa.Column("active", sa.Boolean(), nullable=False, server_default="true")
    )
    op.add_column(
        "job_postings",
        sa.Column("visible_to_students", sa.Boolean(), nullable=False, server_default="true"),
    )
    op.add_column("job_postings", sa.Column("valid_until", sa.Date()))
    op.create_table(
        "consents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("student_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("policy_version", sa.String(32), nullable=False),
        sa.Column("granted", sa.Boolean(), nullable=False),
        _ts(),
    )
    op.create_table(
        "deletion_requests",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("student_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("status", sa.String(16), nullable=False),
        _ts(),
    )
    op.create_table(
        "audit_log",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("actor_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("actor_role", sa.String(16), nullable=False),
        sa.Column("action", sa.String(64), nullable=False, index=True),
        sa.Column("entity", sa.String(32), nullable=False),
        sa.Column("entity_id", sa.String(64)),
        sa.Column("purpose", sa.Text()),
        sa.Column("detail", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False, index=True),
    )
    op.create_table(
        "analyses",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("student_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("posting_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id"), nullable=False),
        sa.Column("posting_version", sa.Integer(), nullable=False),
        sa.Column("resume_text_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("stages", postgresql.JSONB(), nullable=False),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("jobs.id", ondelete="SET NULL")),
        _ts(),
        _ts("finished_at", nullable=True),
        sa.CheckConstraint("status IN ('queued', 'running', 'ready', 'failed')", name="ck_analyses_status"),
        sa.UniqueConstraint("student_id", "resume_text_hash", "posting_version_id", name="uq_analyses_version"),
    )
    op.create_table(
        "shortlist_overrides",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("posting_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("student_id", sa.Uuid(), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("by", sa.Uuid(), nullable=False),
        _ts(),
        sa.CheckConstraint("action IN ('include', 'exclude')", name="ck_overrides_action"),
        sa.CheckConstraint("length(trim(reason)) > 0", name="ck_overrides_reason"),
    )
    op.create_table(
        "model_approvals",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("model_id", sa.Uuid(), sa.ForeignKey("model_registry.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("approved_by", sa.Uuid(), nullable=False),
        _ts(),
        sa.UniqueConstraint("model_id", "approved_by", name="uq_model_approval"),
    )
    op.create_table(
        "idempotency_keys",
        sa.Column("principal_id", sa.Uuid(), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("path", sa.String(200), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("response", postgresql.JSONB(), nullable=False),
        _ts(),
    )
    op.create_table(
        "real_data_check_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_name", sa.String(128), nullable=False),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("summary", postgresql.JSONB(), nullable=False),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("jobs.id", ondelete="SET NULL")),
        sa.Column("requested_by", sa.Uuid(), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("error", sa.String(64)),
        _ts(),
        _ts("finished_at", nullable=True),
    )
    op.create_table(
        "real_data_check_results",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("real_data_check_runs.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column("record_ref", sa.String(64), nullable=False),
        sa.Column("parse_ok", sa.Boolean(), nullable=False),
        sa.Column("text_masked", sa.Text(), nullable=False),
        sa.Column("probability", sa.Float()),
        sa.Column("flagged", sa.Boolean()),
        sa.Column("labelled_placed", sa.Boolean()),
        sa.Column("vocabulary_coverage", sa.Float()),
    )


def downgrade() -> None:
    for table in (
        "real_data_check_results",
        "real_data_check_runs",
        "idempotency_keys",
        "model_approvals",
        "shortlist_overrides",
        "analyses",
        "audit_log",
        "deletion_requests",
        "consents",
    ):
        op.drop_table(table)
    op.drop_column("job_postings", "valid_until")
    op.drop_column("job_postings", "visible_to_students")
    op.drop_column("companies", "active")
