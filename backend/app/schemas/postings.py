import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.threshold import SIMILARITY_THRESHOLD, THRESHOLD_SOURCE

RequirementType = Literal["mandatory", "preferred"]
PostingStatus = Literal["open", "closed", "archived"]


class SkillOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    canonical_name: str
    category: str
    aliases: list[str]
    case_sensitive: bool
    prerequisites: list[str] = []  # canonical names


class TaxonomyImportOut(BaseModel):
    version: str
    skills: int
    created: int
    updated: int
    unchanged: int
    kept_not_in_file: list[str]


class PostingSkillIn(BaseModel):
    skill: str = Field(min_length=1, description="canonical skill name")
    requirement_type: RequirementType = "mandatory"
    weight: float = Field(ge=0, le=100)


class PostingSkillOut(PostingSkillIn):
    category: str


class Eligibility(BaseModel):
    """Hard eligibility rules, applied as rules (never learned), against the academic values as
    stated on the résumé (unverified). A rule the résumé gives no value for is "cannot check"."""

    min_cgpa: float | None = Field(default=None, ge=0, le=10, description="10-point scale")
    branches: list[str] | None = None
    graduation_years: list[int] | None = None


class PostingIn(BaseModel):
    company: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, description="the real job description, as supplied")
    role_family: str | None = Field(default=None, max_length=64)
    drive_date: date | None = None
    status: PostingStatus = "open"
    skills: list[PostingSkillIn] = []
    eligibility: Eligibility = Eligibility()
    match_threshold: float | None = Field(
        default=None,
        description="read-only: the similarity threshold is fixed at 0.25 for every posting "
        "(CLAUDE.md rule 11). Leave it out; any other value is refused with 422 threshold_fixed",
    )
    visible_to_students: bool | None = Field(
        default=None,
        description="omitted: a new posting starts unpublished and an edit keeps the current "
        "state. Publish and unpublish with POST /postings/{id}/publish and /unpublish",
    )
    valid_until: date | None = None


class PostingUpdate(PostingIn):
    base_version: int | None = Field(
        default=None, description="version being edited; 409 if it is no longer current"
    )


class PostingOut(BaseModel):
    posting_id: uuid.UUID
    version_id: uuid.UUID
    version: int
    is_current: bool
    company: str
    title: str
    description: str
    role_family: str | None
    drive_date: date | None
    eligibility: dict[str, Any] = {}
    match_threshold: float = SIMILARITY_THRESHOLD  # fixed, read-only (rule 11)
    threshold_source: str = THRESHOLD_SOURCE
    visible_to_students: bool = True
    valid_until: date | None = None
    status: str
    created_by: uuid.UUID
    created_at: datetime
    skills: list[PostingSkillOut]


class PostingSummary(BaseModel):
    posting_id: uuid.UUID
    version: int
    company: str
    title: str
    role_family: str | None
    drive_date: date | None
    match_threshold: float = SIMILARITY_THRESHOLD  # fixed, read-only (rule 11)
    threshold_source: str = THRESHOLD_SOURCE
    visible_to_students: bool = True
    valid_until: date | None = None
    status: str
    n_skills: int
    created_at: datetime | None = None  # set in the version history


class SkillProposal(BaseModel):
    skill: str
    requirement_type: RequirementType
    weight: float
    evidence: str
    surface: str
    match_type: str
    confidence: float
    section: str


class ExtractSkillsIn(BaseModel):
    text: str | None = Field(
        default=None, description="text to extract from; defaults to the current description"
    )


class ExtractSkillsOut(BaseModel):
    posting_id: uuid.UUID
    version: int
    taxonomy_version: str
    matcher_version: str
    proposals: list[SkillProposal]
    note: str = "Proposals only: review and edit, then save them with PUT /postings/{id}."


class MatchIn(BaseModel):
    resume_id: uuid.UUID
    posting_id: uuid.UUID


class MatchAccepted(BaseModel):
    match_id: uuid.UUID
    job_id: uuid.UUID
    status: str
    match_url: str
    job_url: str


class MatchOut(BaseModel):
    match_id: uuid.UUID
    resume_id: uuid.UUID
    posting_id: uuid.UUID
    posting_version_id: uuid.UUID
    status: str
    error: str | None
    method: str | None
    model_version: str | None
    weights_validated: bool | None
    data_gate_status: str = "not_applicable"  # a similarity score, not a placement prediction
    # Pretrained BERT and TF-IDF with no outcome labels: no training provenance applies.
    data_provenance: str = "not_applicable"
    score: float | None
    signals: dict[str, Any] | None
    weights: dict[str, Any] | None
    taxonomy_version: str | None
    created_at: datetime
    finished_at: datetime | None
