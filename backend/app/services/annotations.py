"""Annotations: save, agreement report and dataset exports (docs/annotation.md).

    python -m app.services.annotations agreement        # JSON report on stdout
    python -m app.services.annotations export-roles     # role-label bundle on stdout
    python -m app.services.annotations export-ratings   # fit ratings (docs/ratings_schema.json)

Exports carry masked text only, and ids rather than names: annotator and rater ids are the
pseudonymous principal ids. `make role-labels-export` / `make fit-ratings-export` register the
output as datasets under data/datasets/ (ml/role_study/register.py).
"""

import argparse
import json
import sys
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.problems import ProblemError
from app.db.models import Annotation, JobPosting, ProfileItem, Resume, ResumeText
from app.db.session import get_sessionmaker
from ml.role_study.agreement import (
    Rating,
    RoleLabel,
    consensus,
    rating_agreement,
    role_agreement,
)

ROLE_TASK = "role_labels"
RATING_TASK = "fit_rating"
RATING_ANCHORS = {
    "1": "clearly unsuitable",
    "2": "weak fit",
    "3": "possible fit",
    "4": "good fit",
    "5": "strong fit",
}
MIN_ANNOTATORS_FOR_EXPORT = 2


def validate_role_label(label: dict[str, Any], roles: list[str]) -> dict[str, Any]:
    chosen = label.get("roles")
    primary = label.get("primary")
    if not isinstance(chosen, list) or not all(isinstance(r, str) for r in chosen):
        raise ProblemError(422, "invalid_label", "roles must be a list of role names")
    unknown = sorted(set(chosen) - set(roles))
    if unknown:
        raise ProblemError(422, "unknown_role", "Unknown role family", unknown=unknown)
    if len(set(chosen)) != len(chosen):
        raise ProblemError(422, "invalid_label", "A role is listed twice")
    if primary is not None and primary not in chosen:
        raise ProblemError(422, "invalid_label", "The primary role must be one of the roles")
    return {"roles": [r for r in roles if r in chosen], "primary": primary}


def validate_rating(label: dict[str, Any]) -> dict[str, Any]:
    rating = label.get("rating")
    if not isinstance(rating, int) or isinstance(rating, bool) or not 1 <= rating <= 5:
        raise ProblemError(422, "invalid_label", "rating must be an integer from 1 to 5")
    return {"rating": rating}


def upsert(
    db: Session,
    *,
    task: str,
    resume_id: uuid.UUID,
    posting_version_id: uuid.UUID | None,
    annotator_id: uuid.UUID,
    label: dict[str, Any],
    guidelines_version: str,
) -> Annotation:
    query = select(Annotation).where(
        Annotation.task == task,
        Annotation.resume_id == resume_id,
        Annotation.annotator_id == annotator_id,
    )
    if posting_version_id is not None:
        query = query.where(Annotation.posting_version_id == posting_version_id)
    row = db.scalar(query)
    if row is None:
        row = Annotation(
            id=uuid.uuid4(),
            task=task,
            resume_id=resume_id,
            posting_version_id=posting_version_id,
            annotator_id=annotator_id,
        )
        db.add(row)
    row.label = label
    row.guidelines_version = guidelines_version
    row.updated_at = datetime.now(UTC)
    db.flush()
    return row


def _role_labels(db: Session) -> list[RoleLabel]:
    rows = db.scalars(select(Annotation).where(Annotation.task == ROLE_TASK))
    return [
        RoleLabel(
            item_id=str(r.resume_id),
            annotator_id=str(r.annotator_id),
            roles=frozenset(r.label.get("roles", [])),
            primary=r.label.get("primary"),
        )
        for r in rows
    ]


def _ratings(db: Session) -> list[tuple[Annotation, Rating]]:
    rows = db.scalars(select(Annotation).where(Annotation.task == RATING_TASK))
    return [
        (
            r,
            Rating(
                item_id=f"{r.resume_id}|{r.posting_version_id}",
                rater_id=str(r.annotator_id),
                rating=int(r.label["rating"]),
            ),
        )
        for r in rows
    ]


def agreement_report(db: Session, settings: Settings) -> dict[str, Any]:
    roles = list(settings.annotation_role_families)
    refs = dict(db.execute(select(Resume.id, Resume.external_ref)).all())
    report_roles = role_agreement(_role_labels(db), roles)
    for flag in report_roles["flagged"]:
        flag["external_ref"] = refs.get(uuid.UUID(flag["resume_id"]))
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "guidelines_version": settings.annotation_guidelines_version,
        "role_labels": report_roles,
        "fit_ratings": rating_agreement([r for _, r in _ratings(db)]),
    }


def export_roles(db: Session, settings: Settings) -> dict[str, Any]:
    """Consensus role labels with masked text, for résumés with >= 2 annotators."""
    roles = list(settings.annotation_role_families)
    labels = _role_labels(db)
    by_item: dict[str, dict[str, RoleLabel]] = {}
    for label in labels:
        by_item.setdefault(label.item_id, {})[label.annotator_id] = label
    records = []
    for item_id, per in sorted(by_item.items()):
        if len(per) < MIN_ANNOTATORS_FOR_EXPORT:
            continue
        resume = db.get(Resume, uuid.UUID(item_id))
        text = db.get(ResumeText, uuid.UUID(item_id))
        if resume is None or text is None:
            continue
        projects = db.scalars(
            select(ProfileItem).where(
                ProfileItem.resume_id == resume.id, ProfileItem.item_type == "project"
            )
        )
        records.append(
            {
                "resume_id": resume.external_ref or str(resume.id),
                "text_masked": text.text_masked,
                "project_names": [  # profile items store the project name as "title"
                    str(p.data.get("title") or p.data.get("name"))
                    for p in projects
                    if p.data.get("title") or p.data.get("name")
                ],
                **consensus(per, roles),
                "annotations": {a: sorted(lab.roles) for a, lab in sorted(per.items())},
            }
        )
    return {
        "kind": "role_labels",
        "roles": roles,
        "guidelines_version": settings.annotation_guidelines_version,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "agreement": role_agreement(labels, roles),
        "consensus_rule": (
            "a role is positive when a strict majority of the résumé's annotators chose it "
            "(two annotators: both); primary_role is the majority primary, null on a tie"
        ),
        "records": records,
    }


def export_ratings(db: Session, settings: Settings) -> dict[str, Any]:
    """Fit ratings in the format of docs/ratings_schema.json (ids match similarity_results)."""
    return {
        "synthetic": False,
        "scale": {"min": 1, "max": 5, "labels": RATING_ANCHORS},
        "guidelines_version": settings.annotation_guidelines_version,
        "ratings": [
            {
                "resume_id": str(row.resume_id),
                "posting_id": str(row.posting_version_id),
                "rater_id": str(row.annotator_id),
                "rating": rating.rating,
                "rated_at": row.updated_at.date().isoformat(),
            }
            for row, rating in sorted(_ratings(db), key=lambda x: (x[1].item_id, x[1].rater_id))
        ],
    }


def posting_version(db: Session, posting_id: uuid.UUID) -> JobPosting:
    row = db.scalar(
        select(JobPosting).where(JobPosting.posting_id == posting_id, JobPosting.is_current)
    )
    if row is None:
        raise ProblemError(404, "posting_not_found", "Posting not found")
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotation reports and exports")
    parser.add_argument("command", choices=["agreement", "export-roles", "export-ratings"])
    args = parser.parse_args(argv)
    settings = get_settings()
    with get_sessionmaker()() as session:
        if args.command == "agreement":
            out = agreement_report(session, settings)
        elif args.command == "export-roles":
            out = export_roles(session, settings)
            if not out["records"]:
                print("no résumé has two or more role annotations yet", file=sys.stderr)
                return 2
        else:
            out = export_ratings(session, settings)
            if not out["ratings"]:
                print("no fit ratings yet", file=sys.stderr)
                return 2
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
