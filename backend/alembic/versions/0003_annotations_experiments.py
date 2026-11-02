"""Annotations (role labels, fit ratings), experiment runs and scores, résumé external_ref.

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NOW = sa.text("now()")


def upgrade() -> None:
    op.add_column("resumes", sa.Column("external_ref", sa.String(128)))
    op.create_unique_constraint("uq_resumes_external_ref", "resumes", ["external_ref"])

    op.create_table(
        "annotations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "resume_id", sa.Uuid(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("posting_version_id", sa.Uuid(), sa.ForeignKey("job_postings.id")),
        sa.Column("annotator_id", sa.Uuid(), nullable=False),
        sa.Column("task", sa.String(16), nullable=False),
        sa.Column("label", postgresql.JSONB(), nullable=False),
        sa.Column("guidelines_version", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
        sa.CheckConstraint("task IN ('role_labels', 'fit_rating')", name="ck_annotations_task"),
        sa.CheckConstraint(
            "(task = 'fit_rating') = (posting_version_id IS NOT NULL)",
            name="ck_annotations_posting_iff_rating",
        ),
    )
    op.create_index("ix_annotations_resume_id", "annotations", ["resume_id"])
    op.create_index("ix_annotations_annotator_id", "annotations", ["annotator_id"])
    op.create_index(
        "uq_annotations_roles",
        "annotations",
        ["resume_id", "annotator_id"],
        unique=True,
        postgresql_where=sa.text("task = 'role_labels'"),
    )
    op.create_index(
        "uq_annotations_ratings",
        "annotations",
        ["resume_id", "posting_version_id", "annotator_id"],
        unique=True,
        postgresql_where=sa.text("task = 'fit_rating'"),
    )

    op.create_table(
        "experiment_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("study", sa.String(64), nullable=False),
        sa.Column("dataset_name", sa.String(128), nullable=False),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column("n_samples", sa.Integer(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("config", postgresql.JSONB(), nullable=False),
        sa.Column("summary", postgresql.JSONB(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=NOW, nullable=False),
    )
    op.create_index("ix_experiment_runs_study", "experiment_runs", ["study"])

    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "run_id",
            sa.Uuid(),
            sa.ForeignKey("experiment_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("task", sa.String(32), nullable=False),
        sa.Column("representation", sa.String(48), nullable=False),
        sa.Column("algorithm", sa.String(48), nullable=False),
        sa.Column("arm", sa.String(16), nullable=False),
        sa.Column("fold_scheme", sa.String(64), nullable=False),
        sa.Column("metric", sa.String(48), nullable=False),
        sa.Column("repeat", sa.Integer()),
        sa.Column("fold", sa.Integer()),
        sa.Column("value", sa.Float()),
        sa.Column("sd", sa.Float()),
        sa.Column("ci_low", sa.Float()),
        sa.Column("ci_high", sa.Float()),
        sa.Column("n", sa.Integer()),
        sa.CheckConstraint("kind IN ('fold', 'summary')", name="ck_experiments_kind"),
    )
    op.create_index("ix_experiments_run_id", "experiments", ["run_id"])
    op.create_index(
        "ix_experiments_cell",
        "experiments",
        ["run_id", "task", "representation", "algorithm", "metric"],
    )


def downgrade() -> None:
    op.drop_table("experiments")
    op.drop_table("experiment_runs")
    op.drop_table("annotations")
    op.drop_constraint("uq_resumes_external_ref", "resumes", type_="unique")
    op.drop_column("resumes", "external_ref")
