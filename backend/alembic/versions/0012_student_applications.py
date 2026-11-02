"""Student applications (CLAUDE.md rule 12); analyses tagged with their threshold policy; new
postings unpublished by default. Additive: no existing row is deleted or rewritten except the
backfill of analyses.threshold_policy to 'legacy'.

`student_applications` holds a student applying in the app. It is not `applications`, which
holds verified placement outcomes (training labels) and is not touched here.

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-02
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def upgrade() -> None:
    op.create_table(
        "student_applications",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("student_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("posting_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id"), nullable=False),
        sa.Column("resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="SET NULL")),
        sa.Column("status", sa.String(16), nullable=False, server_default="submitted"),
        sa.Column("applied_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint("status IN ('submitted', 'withdrawn')", name="ck_student_applications_status"),
        sa.UniqueConstraint("student_id", "posting_id", name="uq_student_applications_student_posting"),
    )
    op.add_column(
        "analyses",
        sa.Column(
            "application_id",
            sa.Uuid(),
            sa.ForeignKey("student_applications.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.create_index("ix_analyses_application_id", "analyses", ["application_id"])
    # The pointer is added after analyses.application_id: the two tables refer to each other.
    op.add_column(
        "student_applications",
        sa.Column("latest_analysis_id", sa.Uuid(), sa.ForeignKey("analyses.id", ondelete="SET NULL")),
    )

    # Every analysis that exists now was gated by the per-posting or 0.5 default threshold.
    op.add_column(
        "analyses",
        sa.Column("threshold_policy", sa.String(16), nullable=False, server_default="legacy"),
    )
    op.alter_column("analyses", "threshold_policy", server_default=None)
    op.create_check_constraint(
        "ck_analyses_threshold_policy", "analyses", "threshold_policy IN ('legacy', 'fixed_0.25')"
    )
    op.drop_constraint("uq_analyses_version", "analyses", type_="unique")
    op.create_unique_constraint(
        "uq_analyses_version_policy",
        "analyses",
        ["student_id", "resume_text_hash", "posting_version_id", "threshold_policy"],
    )

    # New postings start unpublished. Existing rows keep their value: SET DEFAULT changes no row.
    op.alter_column("job_postings", "visible_to_students", server_default="false")


def downgrade() -> None:
    conn = op.get_bind()
    duplicates = conn.scalar(
        sa.text(
            "SELECT count(*) FROM (SELECT 1 FROM analyses "
            "GROUP BY student_id, resume_text_hash, posting_version_id HAVING count(*) > 1) d"
        )
    )
    applications = conn.scalar(sa.text("SELECT count(*) FROM student_applications"))
    if duplicates or applications:
        # Going back would mean deleting analyses or student applications: refuse instead.
        raise RuntimeError(
            f"refusing to downgrade 0012: {applications} student applications and {duplicates} "
            "analyses that differ only by threshold_policy would be lost. Export them first."
        )
    op.alter_column("job_postings", "visible_to_students", server_default="true")
    op.drop_constraint("uq_analyses_version_policy", "analyses", type_="unique")
    op.create_unique_constraint(
        "uq_analyses_version", "analyses", ["student_id", "resume_text_hash", "posting_version_id"]
    )
    op.drop_constraint("ck_analyses_threshold_policy", "analyses", type_="check")
    op.drop_column("analyses", "threshold_policy")
    op.drop_column("student_applications", "latest_analysis_id")
    op.drop_index("ix_analyses_application_id", table_name="analyses")
    op.drop_column("analyses", "application_id")
    op.drop_table("student_applications")
