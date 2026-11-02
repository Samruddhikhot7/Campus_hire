"""Skills, companies, versioned job postings, posting skills, résumé skills, similarity results.

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def upgrade() -> None:
    op.create_table(
        "skills",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("canonical_name", sa.String(80), nullable=False, unique=True),
        sa.Column("category", sa.String(64), nullable=False),
        sa.Column("aliases", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("case_sensitive", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("prerequisites", postgresql.ARRAY(sa.Uuid()), nullable=False),
        sa.Column("taxonomy_ref", sa.String(32)),
        sa.Column("resources", postgresql.JSONB(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
    )
    op.create_index("ix_skills_aliases", "skills", ["aliases"], postgresql_using="gin")

    op.create_table(
        "companies",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False, unique=True),
        sa.Column("sector", sa.String(100)),
    )

    op.create_table(
        "job_postings",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("posting_id", sa.Uuid(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("is_current", sa.Boolean(), nullable=False),
        sa.Column("company_id", sa.Uuid(), sa.ForeignKey("companies.id"), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("role_family", sa.String(64)),
        sa.Column("drive_date", sa.Date()),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.UniqueConstraint("posting_id", "version", name="uq_job_postings_posting_version"),
        sa.CheckConstraint(
            "status IN ('open', 'closed', 'archived')", name="ck_job_postings_status"
        ),
    )
    op.create_index("ix_job_postings_posting_id", "job_postings", ["posting_id"])
    op.create_index("ix_job_postings_company_id", "job_postings", ["company_id"])
    op.create_index(
        "uq_job_postings_current",
        "job_postings",
        ["posting_id"],
        unique=True,
        postgresql_where=sa.text("is_current"),
    )

    op.create_table(
        "posting_skills",
        sa.Column(
            "posting_version_id",
            sa.Uuid(),
            sa.ForeignKey("job_postings.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("skill_id", sa.Uuid(), sa.ForeignKey("skills.id"), primary_key=True),
        sa.Column("requirement_type", sa.String(16), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False),
        sa.CheckConstraint(
            "requirement_type IN ('mandatory', 'preferred')", name="ck_posting_skills_type"
        ),
        sa.CheckConstraint("weight >= 0", name="ck_posting_skills_weight"),
    )

    op.create_table(
        "resume_skills",
        sa.Column(
            "resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column(
            "skill_id", sa.Uuid(), sa.ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("evidence_span", sa.Text(), nullable=False),
        sa.Column("surface", sa.String(120), nullable=False),
        sa.Column("match_type", sa.String(16), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.CheckConstraint("source IN ('parsed', 'student')", name="ck_resume_skills_source"),
    )

    op.create_table(
        "similarity_results",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("posting_id", sa.Uuid(), nullable=False),
        sa.Column(
            "posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id"), nullable=False
        ),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("method", sa.String(64)),
        sa.Column("score", sa.Float()),
        sa.Column("subscores", postgresql.JSONB(), nullable=False),
        sa.Column("model_version", sa.Text()),
        sa.Column("weights_validated", sa.Boolean()),
        sa.Column("taxonomy_version", sa.String(32)),
        sa.Column("error", sa.String(64)),
        sa.Column("requested_by", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_similarity_results_status",
        ),
    )
    op.create_index("ix_similarity_results_resume_id", "similarity_results", ["resume_id"])
    op.create_index("ix_similarity_results_posting_id", "similarity_results", ["posting_id"])
    op.create_index(
        "ix_similarity_results_pair", "similarity_results", ["resume_id", "posting_version_id"]
    )
    op.create_index(
        "ix_similarity_results_subscores",
        "similarity_results",
        ["subscores"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_table("similarity_results")
    op.drop_table("resume_skills")
    op.drop_table("posting_skills")
    op.drop_table("job_postings")
    op.drop_table("companies")
    op.drop_table("skills")
