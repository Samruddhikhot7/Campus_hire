"""Export the placement dataset from `applications`: one row per student and posting version.

    python -m app.services.placement_dataset export > bundle.json

For each application with a verified outcome (selected = 1, rejected = 0; withdrawn and
unknown are left out): the résumé snapshot dated before the drive (the application's own
resume_id if set, else the student's latest parsed résumé with snapshot_date < drive_date),
its profile items and masked text, and the latest similarity result of that snapshot against
that posting version. Academic values are read only from that résumé's education items, as
stated on the résumé (unverified); the students table's academic columns are never read. The
time hold-out batch is the résumé's stated graduation year. Rows that cannot meet these
conditions are listed under "excluded" with the reason. Ids are pseudonymous.
"""

import json
import sys
import uuid
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Application,
    Company,
    JobPosting,
    ProfileItem,
    Resume,
    ResumeText,
    SimilarityResult,
    Student,
)
from app.db.session import get_sessionmaker
from ml.parsing.academics import from_profile_items
from ml.placement.features import feature_row, project_titles

LABELS = {"selected": 1, "rejected": 0}


def stated_academics(items: list[dict[str, Any]]) -> dict[str, Any]:
    """The résumé's academic values, as stated on the résumé (unverified)."""
    return from_profile_items(items)


def snapshot_for(db: Session, app: Application, drive: date) -> Resume | None:
    if app.resume_id is not None:
        resume = db.get(Resume, app.resume_id)
        return resume if resume and resume.snapshot_date < drive else None
    return db.scalar(
        select(Resume)
        .where(
            Resume.student_id == app.student_id,
            Resume.parse_status == "parsed",
            Resume.snapshot_date < drive,
        )
        .order_by(Resume.snapshot_date.desc(), Resume.created_at.desc())
        .limit(1)
    )


def latest_match(
    db: Session, resume_id: uuid.UUID, version_id: uuid.UUID
) -> SimilarityResult | None:
    return db.scalar(
        select(SimilarityResult)
        .where(
            SimilarityResult.resume_id == resume_id,
            SimilarityResult.posting_version_id == version_id,
            SimilarityResult.status == "succeeded",
        )
        .order_by(SimilarityResult.finished_at.desc())
        .limit(1)
    )


def latest_similarity(
    db: Session, resume_id: uuid.UUID, version_id: uuid.UUID
) -> dict[str, Any] | None:
    row = latest_match(db, resume_id, version_id)
    return row.subscores if row else None


def profile_items(db: Session, resume_id: uuid.UUID) -> list[dict[str, Any]]:
    items = db.scalars(select(ProfileItem).where(ProfileItem.resume_id == resume_id))
    return [{"item_type": i.item_type, "data": i.data} for i in items]


def export(db: Session) -> dict[str, Any]:
    rows, excluded = [], []
    for app in db.scalars(select(Application).order_by(Application.created_at)):
        reason = None
        posting = db.get(JobPosting, app.posting_version_id)
        student = db.get(Student, app.student_id)
        if app.outcome not in LABELS:
            reason = f"outcome {app.outcome}"
        elif posting is None or posting.drive_date is None:
            reason = "posting has no drive date"
        if reason or posting is None or posting.drive_date is None or student is None:
            excluded.append({"application_id": str(app.id), "reason": reason})
            continue
        resume = snapshot_for(db, app, posting.drive_date)
        if resume is None:
            excluded.append(
                {"application_id": str(app.id), "reason": "no parsed résumé dated before the drive"}
            )
            continue
        text = db.get(ResumeText, resume.id)
        items = profile_items(db, resume.id)
        similarity = latest_similarity(db, resume.id, posting.id)
        company = db.get(Company, posting.company_id)
        rows.append(
            {
                "application_id": str(app.id),
                "student_ref": str(app.student_id),
                "batch": stated_academics(items).get("graduation_year"),
                "drive_date": posting.drive_date.isoformat(),
                "resume_snapshot_date": resume.snapshot_date.isoformat(),
                "company": company.name if company else None,
                "role_family": posting.role_family,
                "label": LABELS[app.outcome],
                "features": feature_row(
                    stated_academics(items),
                    items,
                    text.text_masked if text else "",
                    similarity,
                    {"role_family": posting.role_family},
                    resume.snapshot_date,
                ),
                "has_similarity": similarity is not None,
                "text_masked": text.text_masked if text else "",
                "project_names": project_titles(items),
            }
        )
    return {
        "kind": "placement_applications",
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "companies": sorted(db.scalars(select(Company.name))),
        "counts": {
            "rows": len(rows),
            "positives": sum(r["label"] for r in rows),
            "excluded": len(excluded),
            "without_similarity": sum(not r["has_similarity"] for r in rows),
        },
        "excluded": excluded,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    if (argv or sys.argv[1:]) != ["export"]:
        print("usage: python -m app.services.placement_dataset export", file=sys.stderr)
        return 2
    with get_sessionmaker()() as session:
        bundle = export(session)
    json.dump(bundle, sys.stdout, ensure_ascii=False, default=str)
    sys.stdout.write("\n")
    c = bundle["counts"]
    print(
        f"{c['rows']} rows ({c['positives']} positive), {c['excluded']} excluded, "
        f"{c['without_similarity']} without a similarity result",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
