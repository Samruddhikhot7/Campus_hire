import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AnnotationConfig(BaseModel):
    roles: list[str]
    guidelines_version: str
    rating_scale: dict[str, str]


class AnnotationIn(BaseModel):
    task: Literal["role_labels", "fit_rating"]
    resume_id: uuid.UUID
    posting_id: uuid.UUID | None = Field(
        default=None, description="fit_rating only: the posting (its current version is rated)"
    )
    label: dict[str, Any] = Field(
        description=(
            'role_labels: {"roles": [...], "primary": role|null}; fit_rating: {"rating": 1-5}'
        )
    )


class AnnotationOut(BaseModel):
    id: uuid.UUID
    task: str
    resume_id: uuid.UUID
    posting_version_id: uuid.UUID | None
    annotator_id: uuid.UUID
    label: dict[str, Any]
    guidelines_version: str
    updated_at: datetime


class AnnotationItem(BaseModel):
    resume_id: uuid.UUID
    external_ref: str | None
    created_at: datetime
    n_annotators: int  # how many annotators labelled it; never their labels
    mine: dict[str, Any] | None


class AnnotationResume(BaseModel):
    resume_id: uuid.UUID
    external_ref: str | None
    text_masked: str
    mine: dict[str, Any] | None


class ExperimentCell(BaseModel):
    task: str
    representation: str
    algorithm: str
    arm: str
    metric: str
    mean: float | None
    sd: float | None
    ci_low: float | None
    ci_high: float | None
    n_folds: int | None


class ExperimentRunOut(BaseModel):
    run_id: uuid.UUID
    study: str
    dataset_name: str
    dataset_sha256: str
    n_samples: int
    fold_scheme: str | None
    started_at: datetime
    finished_at: datetime
    summary: dict[str, Any]
    cells: list[ExperimentCell]
