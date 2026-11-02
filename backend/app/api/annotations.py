"""Annotation tool API (docs/annotation.md): role-family labels and 1-5 fit ratings.

Annotators work independently: listings show how many people labelled an item, never their
labels, and the fit-rating screen shows no system score. Saving is for admin_editor; any admin
may read the agreement report, which flags résumés and pairs where annotators disagree.
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.api.deps import AdminDep, DbDep, EditorDep, SettingsDep
from app.core.problems import ProblemError
from app.db.models import Annotation, Resume, ResumeText
from app.schemas.annotations import (
    AnnotationConfig,
    AnnotationIn,
    AnnotationItem,
    AnnotationOut,
    AnnotationResume,
)
from app.services import annotations as svc

router = APIRouter(prefix="/admin/annotations", tags=["annotations"])


def _out(a: Annotation) -> AnnotationOut:
    return AnnotationOut(
        id=a.id,
        task=a.task,
        resume_id=a.resume_id,
        posting_version_id=a.posting_version_id,
        annotator_id=a.annotator_id,
        label=a.label,
        guidelines_version=a.guidelines_version,
        updated_at=a.updated_at,
    )


@router.get("/config")
def annotation_config(settings: SettingsDep, _: AdminDep) -> AnnotationConfig:
    return AnnotationConfig(
        roles=list(settings.annotation_role_families),
        guidelines_version=settings.annotation_guidelines_version,
        rating_scale=svc.RATING_ANCHORS,
    )


@router.get("/resumes")
def list_items(
    db: DbDep,
    admin: AdminDep,
    task: Annotated[str, Query(pattern="^(role_labels|fit_rating)$")] = "role_labels",
    posting_id: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AnnotationItem]:
    """Parsed résumés to annotate, with the caller's own label (if any)."""
    version_id = None
    if task == "fit_rating":
        if posting_id is None:
            raise ProblemError(422, "posting_required", "posting_id is required for fit_rating")
        version_id = svc.posting_version(db, posting_id).id
    scope = [Annotation.task == task]
    if version_id is not None:
        scope.append(Annotation.posting_version_id == version_id)
    counts = dict(
        db.execute(
            select(Annotation.resume_id, func.count(func.distinct(Annotation.annotator_id)))
            .where(*scope)
            .group_by(Annotation.resume_id)
        ).all()
    )
    mine = {
        a.resume_id: a.label
        for a in db.scalars(select(Annotation).where(*scope, Annotation.annotator_id == admin.id))
    }
    resumes = db.scalars(
        select(Resume)
        .where(Resume.parse_status == "parsed")
        .order_by(Resume.external_ref.nulls_last(), Resume.created_at)
        .limit(limit)
        .offset(offset)
    )
    return [
        AnnotationItem(
            resume_id=r.id,
            external_ref=r.external_ref,
            created_at=r.created_at,
            n_annotators=counts.get(r.id, 0),
            mine=mine.get(r.id),
        )
        for r in resumes
    ]


@router.get("/resumes/{resume_id}")
def get_item(
    resume_id: uuid.UUID,
    db: DbDep,
    admin: AdminDep,
    task: Annotated[str, Query(pattern="^(role_labels|fit_rating)$")] = "role_labels",
    posting_id: uuid.UUID | None = None,
) -> AnnotationResume:
    resume = db.get(Resume, resume_id)
    text = db.get(ResumeText, resume_id)
    if resume is None or text is None:
        raise ProblemError(404, "resume_not_found", "Résumé not found")
    query = select(Annotation).where(
        Annotation.task == task,
        Annotation.resume_id == resume_id,
        Annotation.annotator_id == admin.id,
    )
    if task == "fit_rating" and posting_id is not None:
        query = query.where(Annotation.posting_version_id == svc.posting_version(db, posting_id).id)
    mine = db.scalar(query)
    return AnnotationResume(
        resume_id=resume.id,
        external_ref=resume.external_ref,
        text_masked=text.text_masked,  # masked: name, e-mail and phone removed
        mine=mine.label if mine else None,
    )


@router.post("")
def save_annotation(
    body: AnnotationIn, db: DbDep, editor: EditorDep, settings: SettingsDep
) -> AnnotationOut:
    resume = db.get(Resume, body.resume_id)
    if resume is None or resume.parse_status != "parsed":
        raise ProblemError(404, "resume_not_found", "Parsed résumé not found")
    version_id = None
    if body.task == "role_labels":
        if body.posting_id is not None:
            raise ProblemError(422, "invalid_label", "role_labels takes no posting_id")
        label = svc.validate_role_label(body.label, list(settings.annotation_role_families))
    else:
        if body.posting_id is None:
            raise ProblemError(422, "posting_required", "posting_id is required for fit_rating")
        version_id = svc.posting_version(db, body.posting_id).id
        label = svc.validate_rating(body.label)
    row = svc.upsert(
        db,
        task=body.task,
        resume_id=body.resume_id,
        posting_version_id=version_id,
        annotator_id=editor.id,
        label=label,
        guidelines_version=settings.annotation_guidelines_version,
    )
    db.commit()
    return _out(row)


@router.get("/agreement")
def agreement(db: DbDep, settings: SettingsDep, _: AdminDep) -> dict[str, Any]:
    """Cohen's kappa per role, Krippendorff's alpha for ratings, and the disagreement flags."""
    return svc.agreement_report(db, settings)
