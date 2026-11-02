import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ItemType = Literal["education", "project", "internship", "certification", "achievement"]


class UploadAccepted(BaseModel):
    resume_id: uuid.UUID
    job_id: uuid.UUID
    status: str
    job_url: str
    events_url: str


class SectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    section_type: str
    text: str  # masked
    span_start: int
    span_end: int
    confidence: float
    method: str


class ResumeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    file_type: str
    size_bytes: int
    sha256: str
    snapshot_date: date
    parse_status: str
    parse_error: str | None
    parse_warnings: list[str]
    parser_version: str | None
    created_at: datetime


class ResumeDetail(ResumeOut):
    language: str | None = None
    extraction_method: str | None = None
    text_masked: str | None = None
    sections: list[SectionOut] = []


class ProfileItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    item_type: str
    data: dict[str, Any]
    confidence: float
    flagged: bool
    confirmed_by_student: bool
    confirmed_at: datetime | None


class ProfileSkillOut(BaseModel):
    skill: str  # canonical taxonomy name
    category: str
    source: str  # parsed, or student (added by the student)
    evidence_span: str  # the masked sentence it was found in
    confirmed_by_student: bool
    confirmed_at: datetime | None


class ProfileOut(BaseModel):
    resume_id: uuid.UUID
    parse_status: str
    items: list[ProfileItemOut]
    skills: list[ProfileSkillOut] = []


class ProfileItemPatch(BaseModel):
    """Confirm or edit one item. Listing an item, even with no field changes, confirms it.

    `id` omitted: a new item the student adds (item_type and fields required).
    `fields`: field name -> new value; null removes the field.
    """

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID | None = None
    item_type: ItemType | None = None
    fields: dict[str, Any] = Field(default_factory=dict)
    remove: bool = False


class ProfilePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ProfileItemPatch] = Field(default_factory=list, max_length=200)
    skills: list["ProfileSkillPatch"] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _not_empty(self) -> "ProfilePatch":
        if not self.items and not self.skills:
            raise ValueError("list at least one item or skill")
        return self


class ProfileSkillPatch(BaseModel):
    """Confirm, add or remove one skill. Listing a skill confirms it; a canonical taxonomy skill
    the résumé does not show is added (source "student") and confirmed."""

    model_config = ConfigDict(extra="forbid")

    skill: str = Field(min_length=1, max_length=80, description="canonical taxonomy name")
    remove: bool = False


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    type: str
    entity: str
    entity_id: uuid.UUID | None
    status: str
    attempts: int
    error: str | None
    queued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


ProfilePatch.model_rebuild()
