"""ORM models (docs/architecture.md, Database design): résumés, jobs, skills, postings, matches."""

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from ml.parsing.profile_fields import ITEM_TYPES

PARSE_STATUSES = ("queued", "processing", "parsed", "rejected", "failed")
SECTION_TYPES = (
    "header",
    "summary",
    "education",
    "skills",
    "projects",
    "experience",
    "internships",
    "certifications",
    "achievements",
    "other",
)
JOB_STATUSES = ("queued", "running", "retrying", "succeeded", "failed")
TERMINAL_JOB_STATUSES = frozenset({"succeeded", "failed"})


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Resume(Base):
    __tablename__ = "resumes"
    __table_args__ = (
        UniqueConstraint("student_id", "sha256", name="uq_resumes_student_sha256"),
        CheckConstraint(_in("parse_status", PARSE_STATUSES), name="ck_resumes_parse_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # No foreign key yet: the students table arrives with authentication.
    student_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    file_uri: Mapped[str | None] = mapped_column(Text)
    file_type: Mapped[str] = mapped_column(String(8))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    snapshot_date: Mapped[date] = mapped_column(Date, server_default=func.current_date())
    parse_status: Mapped[str] = mapped_column(String(16), default="queued")
    parse_error: Mapped[str | None] = mapped_column(String(64))
    parse_warnings: Mapped[list[str]] = mapped_column(JSONB, default=list)
    parser_version: Mapped[str | None] = mapped_column(String(32))
    # Set for résumés loaded from a registered dataset ("<dataset name>:<record id>").
    external_ref: Mapped[str | None] = mapped_column(String(128), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    text: Mapped["ResumeText | None"] = relationship(
        back_populates="resume", cascade="all, delete-orphan", passive_deletes=True
    )
    sections: Mapped[list["ResumeSection"]] = relationship(
        back_populates="resume",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ResumeSection.ordinal",
    )
    items: Mapped[list["ProfileItem"]] = relationship(
        back_populates="resume",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ProfileItem.ordinal",
    )


class ResumeText(Base):
    __tablename__ = "resume_text"

    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), primary_key=True
    )
    text_raw: Mapped[str] = mapped_column(Text)
    # Name, e-mail and phone removed. The only text any model may read.
    text_masked: Mapped[str] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(8))
    extraction_method: Mapped[str] = mapped_column(String(32))

    resume: Mapped[Resume] = relationship(back_populates="text")


class ResumeSection(Base):
    __tablename__ = "resume_sections"
    __table_args__ = (
        CheckConstraint(_in("section_type", SECTION_TYPES), name="ck_resume_sections_type"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    section_type: Mapped[str] = mapped_column(String(32))
    text: Mapped[str] = mapped_column(Text)  # masked
    span_start: Mapped[int] = mapped_column(Integer)  # offsets into resume_text.text_masked
    span_end: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float)
    method: Mapped[str] = mapped_column(String(16))
    heading: Mapped[str | None] = mapped_column(Text)

    resume: Mapped[Resume] = relationship(back_populates="sections")


class ProfileItem(Base):
    __tablename__ = "profile_items"
    __table_args__ = (
        CheckConstraint(_in("item_type", ITEM_TYPES), name="ck_profile_items_type"),
        Index("ix_profile_items_data", "data", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    item_type: Mapped[str] = mapped_column(String(16))
    data: Mapped[dict[str, Any]] = mapped_column(JSONB)
    confidence: Mapped[float] = mapped_column(Float)
    flagged: Mapped[bool] = mapped_column(Boolean, default=False)
    confirmed_by_student: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    resume: Mapped[Resume] = relationship(back_populates="items")


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (CheckConstraint(_in("status", JOB_STATUSES), name="ck_jobs_status"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    type: Mapped[str] = mapped_column(String(32))
    entity: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, index=True)
    owner_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    # A stable error code only, never a message: messages can carry résumé text.
    error: Mapped[str | None] = mapped_column(String(64))
    queued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# ----------------------------------------------------------------------------- skills and jobs

REQUIREMENT_TYPES = ("mandatory", "preferred")
POSTING_STATUSES = ("open", "closed", "archived")
SKILL_SOURCES = ("parsed", "student")
MATCH_STATUSES = ("queued", "running", "succeeded", "failed")


class Skill(Base):
    """One canonical skill of the taxonomy (ml/skills/taxonomy.py)."""

    __tablename__ = "skills"
    __table_args__ = (Index("ix_skills_aliases", "aliases", postgresql_using="gin"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    canonical_name: Mapped[str] = mapped_column(String(80), unique=True)
    category: Mapped[str] = mapped_column(String(64))
    aliases: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    case_sensitive: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    prerequisites: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(Uuid), default=list)
    taxonomy_ref: Mapped[str | None] = mapped_column(String(32))  # taxonomy version imported
    # Curated learning links (skill recommendation); never generated by a model.
    resources: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Company(Base):
    __tablename__ = "companies"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    sector: Mapped[str | None] = mapped_column(String(100))
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")


class JobPosting(Base):
    """One version of a posting. `posting_id` is stable across versions; edits add a row."""

    __tablename__ = "job_postings"
    __table_args__ = (
        UniqueConstraint("posting_id", "version", name="uq_job_postings_posting_version"),
        CheckConstraint(_in("status", POSTING_STATUSES), name="ck_job_postings_status"),
        CheckConstraint(
            "match_threshold IS NULL OR (match_threshold >= 0 AND match_threshold <= 1)",
            name="ck_job_postings_match_threshold",
        ),
        Index(
            "uq_job_postings_current",
            "posting_id",
            unique=True,
            postgresql_where="is_current",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    posting_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    version: Mapped[int] = mapped_column(Integer)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    role_family: Mapped[str | None] = mapped_column(String(64))
    drive_date: Mapped[date | None] = mapped_column(Date)
    # Hard eligibility rules (ml/placement/readiness.py): min_cgpa, max_backlogs, branches,
    # graduation_years. Applied as rules, never learned.
    eligibility: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    # Set by the placement office: a combined match score at or above it lets a prediction run.
    # NULL: not set yet, so predictions are refused (there is no default).
    match_threshold: Mapped[float | None] = mapped_column(Float)
    # Students see a posting only when it is open, visible, not past valid_until and its company
    # is active. New postings start unpublished (migration 0012 kept existing rows as they were).
    visible_to_students: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    valid_until: Mapped[date | None] = mapped_column(Date)
    status: Mapped[str] = mapped_column(String(16), default="open")
    created_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    company: Mapped[Company] = relationship()
    skills: Mapped[list["PostingSkill"]] = relationship(
        back_populates="posting", cascade="all, delete-orphan", passive_deletes=True
    )


class PostingSkill(Base):
    __tablename__ = "posting_skills"
    __table_args__ = (
        CheckConstraint(_in("requirement_type", REQUIREMENT_TYPES), name="ck_posting_skills_type"),
        CheckConstraint("weight >= 0", name="ck_posting_skills_weight"),
    )

    posting_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("job_postings.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("skills.id"), primary_key=True)
    requirement_type: Mapped[str] = mapped_column(String(16))
    weight: Mapped[float] = mapped_column(Float)

    posting: Mapped[JobPosting] = relationship(back_populates="skills")
    skill: Mapped[Skill] = relationship()


class ResumeSkill(Base):
    __tablename__ = "resume_skills"
    __table_args__ = (
        CheckConstraint(_in("source", SKILL_SOURCES), name="ck_resume_skills_source"),
    )

    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    evidence_span: Mapped[str] = mapped_column(Text)  # the masked sentence
    surface: Mapped[str] = mapped_column(String(120))
    match_type: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16), default="parsed")
    # Recommendations count only skills the student confirmed on the profile screen.
    confirmed_by_student: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SimilarityResult(Base):
    """One computed match. Rows are kept as history: a recompute adds a row."""

    __tablename__ = "similarity_results"
    __table_args__ = (
        CheckConstraint(_in("status", MATCH_STATUSES), name="ck_similarity_results_status"),
        Index("ix_similarity_results_pair", "resume_id", "posting_version_id"),
        Index("ix_similarity_results_subscores", "subscores", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), index=True
    )
    posting_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    posting_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_postings.id"))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    method: Mapped[str | None] = mapped_column(String(64))
    score: Mapped[float | None] = mapped_column(Float)
    subscores: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    model_version: Mapped[str | None] = mapped_column(Text)
    weights_validated: Mapped[bool | None] = mapped_column(Boolean)
    taxonomy_version: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(String(64))
    requested_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


ANNOTATION_TASKS = ("role_labels", "fit_rating")


class Annotation(Base):
    """One annotator's label for a résumé (role_labels) or a résumé-posting pair (fit_rating).

    label: role_labels -> {"roles": [...], "primary": role | null}; fit_rating -> {"rating": 1-5}.
    An annotator has at most one current label per item; saving again replaces it.
    """

    __tablename__ = "annotations"
    __table_args__ = (
        CheckConstraint(_in("task", ANNOTATION_TASKS), name="ck_annotations_task"),
        CheckConstraint(
            "(task = 'fit_rating') = (posting_version_id IS NOT NULL)",
            name="ck_annotations_posting_iff_rating",
        ),
        Index(
            "uq_annotations_roles",
            "resume_id",
            "annotator_id",
            unique=True,
            postgresql_where="task = 'role_labels'",
        ),
        Index(
            "uq_annotations_ratings",
            "resume_id",
            "posting_version_id",
            "annotator_id",
            unique=True,
            postgresql_where="task = 'fit_rating'",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), index=True
    )
    posting_version_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("job_postings.id"))
    annotator_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    task: Mapped[str] = mapped_column(String(16))
    label: Mapped[dict[str, Any]] = mapped_column(JSONB)
    guidelines_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ExperimentRun(Base):
    """One run of a study (e.g. the 12-combination role study) with its provenance."""

    __tablename__ = "experiment_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    study: Mapped[str] = mapped_column(String(64), index=True)
    dataset_name: Mapped[str] = mapped_column(String(128))
    dataset_sha256: Mapped[str] = mapped_column(String(64))
    n_samples: Mapped[int] = mapped_column(Integer)
    synthetic: Mapped[bool] = mapped_column(Boolean)
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB)  # statistics, verdict, agreement
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    rows: Mapped[list["Experiment"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", passive_deletes=True
    )


class Experiment(Base):
    """A score: one outer fold (kind 'fold') or a summary with its interval (kind 'summary')."""

    __tablename__ = "experiments"
    __table_args__ = (
        CheckConstraint("kind IN ('fold', 'summary')", name="ck_experiments_kind"),
        Index("ix_experiments_cell", "run_id", "task", "representation", "algorithm", "metric"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("experiment_runs.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(8))
    task: Mapped[str] = mapped_column(String(32))
    representation: Mapped[str] = mapped_column(String(48))
    algorithm: Mapped[str] = mapped_column(String(48))
    arm: Mapped[str] = mapped_column(String(16))  # main | control | extra
    fold_scheme: Mapped[str] = mapped_column(String(64))
    metric: Mapped[str] = mapped_column(String(48))
    repeat: Mapped[int | None] = mapped_column(Integer)
    fold: Mapped[int | None] = mapped_column(Integer)
    value: Mapped[float | None] = mapped_column(Float)
    sd: Mapped[float | None] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)
    n: Mapped[int | None] = mapped_column(Integer)

    run: Mapped[ExperimentRun] = relationship(back_populates="rows")


APPLICATION_OUTCOMES = ("selected", "rejected", "withdrawn", "unknown")
MODEL_STATUSES = ("gate_failed", "candidate", "production", "retired")


class Student(Base):
    """Verified academic record (from the college, not the résumé). id = resumes.student_id.

    No user link yet: the users table arrives with authentication (module M9).
    """

    __tablename__ = "students"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    enrollment_ref: Mapped[str | None] = mapped_column(String(64), unique=True)  # pseudonymous
    branch: Mapped[str | None] = mapped_column(String(64))
    graduation_year: Mapped[int | None] = mapped_column(Integer)
    cgpa: Mapped[float | None] = mapped_column(Float)
    tenth_pct: Mapped[float | None] = mapped_column(Float)
    twelfth_pct: Mapped[float | None] = mapped_column(Float)
    backlogs: Mapped[int | None] = mapped_column(Integer)
    verified_by: Mapped[str | None] = mapped_column(String(128))
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Application(Base):
    """Ground truth: one student applying to one posting version, with the outcome."""

    __tablename__ = "applications"
    __table_args__ = (
        CheckConstraint(_in("outcome", APPLICATION_OUTCOMES), name="ck_applications_outcome"),
        UniqueConstraint("student_id", "posting_version_id", name="uq_applications_student_post"),
        Index("ix_applications_resume_posting", "resume_id", "posting_version_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("students.id"), index=True)
    posting_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    posting_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_postings.id"))
    # The résumé snapshot used: must be dated before the drive (checked by the dataset builder).
    resume_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("resumes.id", ondelete="SET NULL")
    )
    applied_at: Mapped[date | None] = mapped_column(Date)
    outcome: Mapped[str] = mapped_column(String(16), default="unknown")
    stage: Mapped[str | None] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(64))
    verified_by: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ModelRecord(Base):
    """model_registry: every training run, including the ones the data gate refused."""

    __tablename__ = "model_registry"
    __table_args__ = (
        CheckConstraint(_in("status", MODEL_STATUSES), name="ck_model_registry_status"),
        Index(
            "uq_model_registry_production",
            "task",
            unique=True,
            postgresql_where="status = 'production'",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    task: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[str] = mapped_column(String(64))
    algorithm: Mapped[str | None] = mapped_column(String(64))
    representation: Mapped[str | None] = mapped_column(String(64))
    hyperparams: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    artifact_uri: Mapped[str | None] = mapped_column(Text)
    dataset_name: Mapped[str] = mapped_column(String(128))
    data_fingerprint: Mapped[str] = mapped_column(String(64))
    synthetic: Mapped[bool] = mapped_column(Boolean)
    data_gate_status: Mapped[str] = mapped_column(String(16))
    data_provenance: Mapped[str] = mapped_column(String(16), default="real")
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB)  # includes the gate result
    model_card: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    promoted_by: Mapped[uuid.UUID | None] = mapped_column(Uuid)


PREDICTION_STATUSES = ("pending", "ready", "failed")


class Prediction(Base):
    """A served placement output: a probability (gate passed) or the indicative readiness score.

    status is "pending" while the embeddings worker computes the résumé's BERT embedding (job_id
    names that job), then "ready", or "failed" with a stable error code."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("kind IN ('probability', 'readiness')", name="ck_predictions_kind"),
        CheckConstraint(_in("status", PREDICTION_STATUSES), name="ck_predictions_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), index=True
    )
    posting_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_postings.id"))
    application_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("applications.id"))
    model_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_registry.id"))
    kind: Mapped[str] = mapped_column(String(16))
    model_version: Mapped[str] = mapped_column(Text)
    data_gate_status: Mapped[str] = mapped_column(String(16))
    probability: Mapped[float | None] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)
    band: Mapped[str | None] = mapped_column(String(16))
    readiness: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    data_provenance: Mapped[str] = mapped_column(String(16), default="real")
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # the study model's answer
    status: Mapped[str] = mapped_column(String(16), default="ready", server_default="ready")
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    error: Mapped[str | None] = mapped_column(String(64))
    requested_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


EXPLANATION_STATUSES = ("pending", "ready", "failed")


class Explanation(Base):
    """The explanation of one prediction (ml/explain), computed on demand by the explain worker.

    cache_key is SHA-256 of (model version, model_text hash): a second prediction of the same
    résumé text by the same model reuses a ready explanation instead of recomputing it."""

    __tablename__ = "explanations"
    __table_args__ = (
        CheckConstraint(_in("status", EXPLANATION_STATUSES), name="ck_explanations_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), unique=True
    )
    status: Mapped[str] = mapped_column(String(16), default="pending")
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    cache_key: Mapped[str] = mapped_column(String(64), index=True)
    text_sha256: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(Text)
    method: Mapped[str | None] = mapped_column(String(32))
    data_provenance: Mapped[str] = mapped_column(String(16))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    error: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Dataset(Base):
    """A registered dataset: provenance "real" or "synthetic" (CLAUDE.md rule 1)."""

    __tablename__ = "datasets"
    __table_args__ = (
        CheckConstraint("provenance IN ('real', 'synthetic')", name="ck_datasets_provenance"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    provenance: Mapped[str] = mapped_column(String(16))
    task: Mapped[str] = mapped_column(String(64))
    label_definition: Mapped[str] = mapped_column(Text)
    n_rows: Mapped[int] = mapped_column(Integer)
    fingerprint: Mapped[str] = mapped_column(String(64))
    consent_basis: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ----------------------------------------------------------------------------- recommendations

CATALOGUE_KINDS = ("prerequisites", "resources")
WHAT_IF_STATUSES = ("pending", "ready", "failed", "not_available")


class CatalogueImport(Base):
    """One load of data/taxonomy/prerequisites.csv or resources.csv (ml/recommend/catalogues.py).
    The latest row of a kind is what skills.prerequisites or skills.resources hold."""

    __tablename__ = "catalogue_imports"
    __table_args__ = (CheckConstraint(_in("kind", CATALOGUE_KINDS), name="ck_catalogue_kind"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(16), index=True)
    file_sha256: Mapped[str] = mapped_column(String(64))
    rows: Mapped[int] = mapped_column(Integer)
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Recommendation(Base):
    """One recommendation request: a résumé, a posting version (or none) and the serving model's
    what-if state. Reused while the résumé text, the posting version and the model are the same."""

    __tablename__ = "recommendations"
    __table_args__ = (
        CheckConstraint(_in("what_if_status", WHAT_IF_STATUSES), name="ck_recommendations_wi"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("resumes.id", ondelete="CASCADE"), index=True
    )
    posting_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("job_postings.id", ondelete="CASCADE")
    )
    request_key: Mapped[str] = mapped_column(String(64), unique=True)
    requested_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    model_version: Mapped[str | None] = mapped_column(Text)
    text_sha256: Mapped[str | None] = mapped_column(String(64))
    candidates: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    # The skills listed (focus and improve), so progress can only mark a listed skill.
    listed_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    what_if_status: Mapped[str] = mapped_column(String(16), default="not_available")
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    error: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class WhatIfResult(Base):
    """Cache of what-if changes: key SHA-256 of (model version, résumé text hash, skill)."""

    __tablename__ = "what_if_results"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_version: Mapped[str] = mapped_column(Text)
    text_sha256: Mapped[str] = mapped_column(String(64), index=True)
    skill: Mapped[str] = mapped_column(String(80))
    delta: Mapped[float] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)
    probability_base: Mapped[float] = mapped_column(Float)
    probability_with: Mapped[float] = mapped_column(Float)
    data_provenance: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RecommendationProgress(Base):
    """A skill the student marked done on a recommendation (POST /recommendations/{id}/progress)."""

    __tablename__ = "recommendation_progress"

    recommendation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("recommendations.id", ondelete="CASCADE"), primary_key=True
    )
    skill: Mapped[str] = mapped_column(String(80), primary_key=True)
    done: Mapped[bool] = mapped_column(Boolean, default=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


# ----------------------------------------------------------------------------- feedback


class FeedbackImport(Base):
    """One feedback CSV import (ml/feedback/importer.py). Counts only; no student identifier."""

    __tablename__ = "feedback_imports"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    file_sha256: Mapped[str] = mapped_column(String(64))
    rows_total: Mapped[int] = mapped_column(Integer)
    rows_imported: Mapped[int] = mapped_column(Integer)
    rows_dropped_no_consent: Mapped[int] = mapped_column(Integer)
    rows_dropped_invalid: Mapped[int] = mapped_column(Integer)
    method_version: Mapped[str] = mapped_column(String(64))
    imported_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class FeedbackEntry(Base):
    """One consented feedback text, masked, with its aspect sentiments."""

    __tablename__ = "feedback_entries"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    import_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("feedback_imports.id", ondelete="CASCADE"), index=True
    )
    drive_or_company: Mapped[str] = mapped_column(String(200), index=True)
    feedback_date: Mapped[date | None] = mapped_column("date", Date)
    text_masked: Mapped[str] = mapped_column(Text)
    aspects: Mapped[list[dict[str, str]]] = mapped_column(JSONB, default=list)
    method_version: Mapped[str] = mapped_column(String(64))


class FeedbackAspectConfig(Base):
    """One saved feedback aspect configuration (ml/feedback/aspects.py). Append-only: the latest
    version is active; with none, configs/feedback.json applies."""

    __tablename__ = "feedback_aspect_configs"

    version: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    # [{"aspect": name, "keywords": [...]}, ...]: a list, because JSONB does not keep key order.
    aspects: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    fallback_aspect: Mapped[str] = mapped_column(String(40))
    created_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# ----------------------------------------------------------------------------- governance

ANALYSIS_STATUSES = ("queued", "running", "ready", "failed")
# The threshold an analysis was gated by: "legacy" for the per-posting or 0.5 default threshold
# used before 2026-11-02, "fixed_0.25" for the fixed similarity threshold (CLAUDE.md rule 11).
THRESHOLD_POLICIES = ("legacy", "fixed_0.25")
STUDENT_APPLICATION_STATUSES = ("submitted", "withdrawn")


class Consent(Base):
    """The consent log: one row per grant or withdrawal. The latest row per student decides."""

    __tablename__ = "consents"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    policy_version: Mapped[str] = mapped_column(String(32))
    granted: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DeletionRequest(Base):
    __tablename__ = "deletion_requests"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    status: Mapped[str] = mapped_column(String(16), default="requested")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuditLog(Base):
    """Every write, and every view of one person's data, with who, what and why."""

    __tablename__ = "audit_log"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    actor_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    actor_role: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(64), index=True)
    entity: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[str | None] = mapped_column(String(64))
    purpose: Mapped[str | None] = mapped_column(Text)
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )


class Analysis(Base):
    """One run of the workflow for a résumé version and a posting version (POST /analyses)."""

    __tablename__ = "analyses"
    __table_args__ = (
        CheckConstraint(_in("status", ANALYSIS_STATUSES), name="ck_analyses_status"),
        CheckConstraint(
            _in("threshold_policy", THRESHOLD_POLICIES), name="ck_analyses_threshold_policy"
        ),
        # A legacy analysis is never rewritten: one under the fixed threshold is a new row.
        # Failed rows are left out, so a retry adds a row and the failed one is kept (0013).
        Index(
            "uq_analyses_version_active",
            "student_id",
            "resume_text_hash",
            "posting_version_id",
            "threshold_policy",
            unique=True,
            postgresql_where="status <> 'failed'",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    resume_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("resumes.id", ondelete="CASCADE"))
    posting_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    posting_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_postings.id"))
    posting_version: Mapped[int] = mapped_column(Integer)
    resume_text_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    stages: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    # Set only when the analysis was started by applying or re-analysing an application; a plain
    # POST /analyses never links one (CLAUDE.md rule 12).
    application_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("student_applications.id", ondelete="SET NULL"), index=True
    )
    threshold_policy: Mapped[str] = mapped_column(String(16), default="fixed_0.25")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class StudentApplication(Base):
    """A student applying in the app to a published posting. Never an outcome or a training
    label: verified outcomes live in `applications` (CLAUDE.md rule 12). Analyses are
    append-only; latest_analysis_id says which one decides the current qualification."""

    __tablename__ = "student_applications"
    __table_args__ = (
        CheckConstraint(
            _in("status", STUDENT_APPLICATION_STATUSES), name="ck_student_applications_status"
        ),
        UniqueConstraint(
            "student_id", "posting_id", name="uq_student_applications_student_posting"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    student_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    posting_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)  # stable across versions
    posting_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("job_postings.id"))
    resume_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("resumes.id", ondelete="SET NULL")
    )
    latest_analysis_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("analyses.id", ondelete="SET NULL", use_alter=True)
    )
    status: Mapped[str] = mapped_column(String(16), default="submitted")
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ShortlistOverride(Base):
    """A person's decision on the shortlist, with the reason (never empty)."""

    __tablename__ = "shortlist_overrides"
    __table_args__ = (
        CheckConstraint("action IN ('include', 'exclude')", name="ck_overrides_action"),
        CheckConstraint("length(trim(reason)) > 0", name="ck_overrides_reason"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    posting_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    student_id: Mapped[uuid.UUID] = mapped_column(Uuid)
    action: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(Text)
    by: Mapped[uuid.UUID] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ModelApproval(Base):
    """The second approver of a promotion: an admin editor other than the one who promotes."""

    __tablename__ = "model_approvals"
    __table_args__ = (UniqueConstraint("model_id", "approved_by", name="uq_model_approval"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("model_registry.id", ondelete="CASCADE"), index=True
    )
    approved_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class IdempotencyKey(Base):
    """A replayed upload with the same Idempotency-Key returns the first answer."""

    __tablename__ = "idempotency_keys"

    principal_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    path: Mapped[str] = mapped_column(String(200))
    status_code: Mapped[int] = mapped_column(Integer)
    response: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RealDataCheckRun(Base):
    """One demonstration run of the serving model on the real college dataset (never training)."""

    __tablename__ = "real_data_check_runs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    dataset_name: Mapped[str] = mapped_column(String(128))
    dataset_sha256: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default="queued")
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    requested_by: Mapped[uuid.UUID] = mapped_column(Uuid)
    purpose: Mapped[str] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RealDataCheckResult(Base):
    """One real résumé's score in a run, with the dataset fingerprint. Masked text only."""

    __tablename__ = "real_data_check_results"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("real_data_check_runs.id", ondelete="CASCADE"), index=True
    )
    dataset_sha256: Mapped[str] = mapped_column(String(64))
    record_ref: Mapped[str] = mapped_column(String(64))
    parse_ok: Mapped[bool] = mapped_column(Boolean)
    text_masked: Mapped[str] = mapped_column(Text)
    probability: Mapped[float | None] = mapped_column(Float)
    flagged: Mapped[bool | None] = mapped_column(Boolean)
    labelled_placed: Mapped[bool | None] = mapped_column(Boolean)
    vocabulary_coverage: Mapped[float | None] = mapped_column(Float)
