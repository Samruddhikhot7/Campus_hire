"""Placement: students (verified academics), applications, model registry, predictions,
posting eligibility rules.

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def upgrade() -> None:
    op.add_column(
        "job_postings",
        sa.Column("eligibility", postgresql.JSONB(), server_default="{}", nullable=False),
    )
    op.create_table(
        "students",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("enrollment_ref", sa.String(64), unique=True),
        sa.Column("branch", sa.String(64)),
        sa.Column("graduation_year", sa.Integer()),
        sa.Column("cgpa", sa.Float()),
        sa.Column("tenth_pct", sa.Float()),
        sa.Column("twelfth_pct", sa.Float()),
        sa.Column("backlogs", sa.Integer()),
        sa.Column("verified_by", sa.String(128)),
        sa.Column("verified_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
    )
    op.create_table(
        "applications",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("student_id", sa.Uuid(), sa.ForeignKey("students.id"), nullable=False),
        sa.Column("posting_id", sa.Uuid(), nullable=False),
        sa.Column(
            "posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id"), nullable=False
        ),
        sa.Column("resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="SET NULL")),
        sa.Column("applied_at", sa.Date()),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("stage", sa.String(64)),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("verified_by", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint(
            "outcome IN ('selected', 'rejected', 'withdrawn', 'unknown')",
            name="ck_applications_outcome",
        ),
        sa.UniqueConstraint(
            "student_id", "posting_version_id", name="uq_applications_student_post"
        ),
    )
    op.create_index("ix_applications_student_id", "applications", ["student_id"])
    op.create_index("ix_applications_posting_id", "applications", ["posting_id"])
    op.create_index(
        "ix_applications_resume_posting", "applications", ["resume_id", "posting_version_id"]
    )
    op.create_table(
        "model_registry",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("task", sa.String(64), nullable=False),
        sa.Column("version", sa.String(64), nullable=False),
        sa.Column("algorithm", sa.String(64)),
        sa.Column("representation", sa.String(64)),
        sa.Column("hyperparams", postgresql.JSONB(), nullable=False),
        sa.Column("artifact_uri", sa.Text()),
        sa.Column("dataset_name", sa.String(128), nullable=False),
        sa.Column("data_fingerprint", sa.String(64), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("data_gate_status", sa.String(16), nullable=False),
        sa.Column("metrics", postgresql.JSONB(), nullable=False),
        sa.Column("model_card", sa.Text()),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.Column("promoted_at", sa.DateTime(timezone=True)),
        sa.Column("promoted_by", sa.Uuid()),
        sa.CheckConstraint(
            "status IN ('gate_failed', 'candidate', 'production', 'retired')",
            name="ck_model_registry_status",
        ),
    )
    op.create_index("ix_model_registry_task", "model_registry", ["task"])
    op.create_index(
        "uq_model_registry_production",
        "model_registry",
        ["task"],
        unique=True,
        postgresql_where=sa.text("status = 'production'"),
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column(
            "posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id"), nullable=False
        ),
        sa.Column("application_id", sa.Uuid(), sa.ForeignKey("applications.id")),
        sa.Column("model_id", sa.Uuid(), sa.ForeignKey("model_registry.id")),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("data_gate_status", sa.String(16), nullable=False),
        sa.Column("probability", sa.Float()),
        sa.Column("ci_low", sa.Float()),
        sa.Column("ci_high", sa.Float()),
        sa.Column("band", sa.String(16)),
        sa.Column("readiness", postgresql.JSONB()),
        sa.Column("requested_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint("kind IN ('probability', 'readiness')", name="ck_predictions_kind"),
    )
    op.create_index("ix_predictions_resume_id", "predictions", ["resume_id"])


def downgrade() -> None:
    op.drop_table("predictions")
    op.drop_table("model_registry")
    op.drop_table("applications")
    op.drop_table("students")
    op.drop_column("job_postings", "eligibility")
