"""Résumé tables (resumes, resume_text, resume_sections, profile_items) and jobs.

Revision ID: 0001
Revises:
Create Date: 2026-10-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def upgrade() -> None:
    op.create_table(
        "resumes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("student_id", sa.Uuid(), nullable=False),
        sa.Column("file_uri", sa.Text()),
        sa.Column("file_type", sa.String(8), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("snapshot_date", sa.Date(), server_default=sa.text("CURRENT_DATE"), nullable=False),
        sa.Column("parse_status", sa.String(16), nullable=False),
        sa.Column("parse_error", sa.String(64)),
        sa.Column("parse_warnings", postgresql.JSONB(), nullable=False),
        sa.Column("parser_version", sa.String(32)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.UniqueConstraint("student_id", "sha256", name="uq_resumes_student_sha256"),
        sa.CheckConstraint(
            "parse_status IN ('queued', 'processing', 'parsed', 'rejected', 'failed')",
            name="ck_resumes_parse_status",
        ),
    )
    op.create_index("ix_resumes_student_id", "resumes", ["student_id"])

    op.create_table(
        "resume_text",
        sa.Column(
            "resume_id",
            sa.Uuid(),
            sa.ForeignKey("resumes.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("text_raw", sa.Text(), nullable=False),
        sa.Column("text_masked", sa.Text(), nullable=False),
        sa.Column("language", sa.String(8), nullable=False),
        sa.Column("extraction_method", sa.String(32), nullable=False),
    )

    op.create_table(
        "resume_sections",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section_type", sa.String(32), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("span_start", sa.Integer(), nullable=False),
        sa.Column("span_end", sa.Integer(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("method", sa.String(16), nullable=False),
        sa.Column("heading", sa.Text()),
        sa.CheckConstraint(
            "section_type IN ('header', 'summary', 'education', 'skills', 'projects', "
            "'experience', 'internships', 'certifications', 'achievements', 'other')",
            name="ck_resume_sections_type",
        ),
    )
    op.create_index("ix_resume_sections_resume_id", "resume_sections", ["resume_id"])

    op.create_table(
        "profile_items",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("item_type", sa.String(16), nullable=False),
        sa.Column("data", postgresql.JSONB(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("flagged", sa.Boolean(), nullable=False),
        sa.Column(
            "confirmed_by_student", sa.Boolean(), server_default=sa.false(), nullable=False
        ),
        sa.Column("confirmed_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint(
            "item_type IN ('education', 'project', 'internship', 'certification', 'achievement')",
            name="ck_profile_items_type",
        ),
    )
    op.create_index("ix_profile_items_resume_id", "profile_items", ["resume_id"])
    op.create_index("ix_profile_items_data", "profile_items", ["data"], postgresql_using="gin")

    op.create_table(
        "jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("entity", sa.String(32), nullable=False),
        sa.Column("entity_id", sa.Uuid()),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("error", sa.String(64)),
        sa.Column("queued_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'retrying', 'succeeded', 'failed')",
            name="ck_jobs_status",
        ),
    )
    op.create_index("ix_jobs_entity_id", "jobs", ["entity_id"])
    op.create_index("ix_jobs_owner_id", "jobs", ["owner_id"])


def downgrade() -> None:
    op.drop_table("jobs")
    op.drop_table("profile_items")
    op.drop_table("resume_sections")
    op.drop_table("resume_text")
    op.drop_table("resumes")
