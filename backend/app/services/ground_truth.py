"""Import student records and application outcomes from the placement office.

    python -m app.services.ground_truth students < students.jsonl
    python -m app.services.ground_truth applications < applications.jsonl

students.jsonl, one object per line:
  {"student_ref": "college_2026:RES0001" | "<student uuid>", "enrollment_ref": "...",
   "verified_by": "placement office, 2026-11-02"}
No academic values are imported: academic data comes only from the student's own résumé, as
stated on the résumé (unverified). A record that carries academic fields is refused.
applications.jsonl:
  {"student_ref": ..., "posting_id": "<posting uuid>", "posting_version": 1 (optional: current),
   "outcome": "selected" | "rejected" | "withdrawn" | "unknown", "stage": "final interview",
   "applied_at": "2026-08-01", "source": "placement office", "verified_by": "..."}

student_ref is a résumé external_ref (college résumés) or a student uuid. Values must come from
verified college and placement records; nothing here is inferred or generated.
"""

import json
import sys
import uuid
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import APPLICATION_OUTCOMES, Application, JobPosting, Resume, Student
from app.db.session import get_sessionmaker

STUDENT_FIELDS = ("enrollment_ref",)
REFUSED_FIELDS = frozenset(
    {
        "cgpa",
        "tenth_pct",
        "twelfth_pct",
        "backlogs",
        "branch",
        "graduation_year",
        "tenth_percentage",
        "twelfth_percentage",
    }
)


class GroundTruthError(ValueError):
    pass


def student_id(db: Session, ref: str) -> uuid.UUID:
    resume = db.scalar(select(Resume).where(Resume.external_ref == ref))
    if resume is not None:
        return resume.student_id
    try:
        return uuid.UUID(ref)
    except ValueError:
        raise GroundTruthError(f"unknown student_ref {ref!r}") from None


def import_students(db: Session, records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"created": 0, "updated": 0}
    for r in records:
        refused = sorted(REFUSED_FIELDS & set(r))
        if refused:
            raise GroundTruthError(
                f"{r.get('student_ref')}: academic fields are read only from the résumé: "
                + ", ".join(refused)
            )
        if not r.get("verified_by"):
            raise GroundTruthError(f"{r.get('student_ref')}: verified_by is required")
        sid = student_id(db, str(r["student_ref"]))
        row = db.get(Student, sid)
        if row is None:
            row = Student(id=sid)
            db.add(row)
            counts["created"] += 1
        else:
            counts["updated"] += 1
        for f in STUDENT_FIELDS:
            if f in r:
                setattr(row, f, r[f])
        row.verified_by = str(r["verified_by"])
    db.commit()
    return counts


def import_applications(db: Session, records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"created": 0, "updated": 0}
    for r in records:
        if r.get("outcome") not in APPLICATION_OUTCOMES:
            raise GroundTruthError(f"outcome must be one of {APPLICATION_OUTCOMES}")
        sid = student_id(db, str(r["student_ref"]))
        if db.get(Student, sid) is None:
            raise GroundTruthError(
                f"{r['student_ref']}: import the student's academic record first"
            )
        pid = uuid.UUID(str(r["posting_id"]))
        query = select(JobPosting).where(JobPosting.posting_id == pid)
        query = (
            query.where(JobPosting.version == int(r["posting_version"]))
            if r.get("posting_version")
            else query.where(JobPosting.is_current)
        )
        posting = db.scalar(query)
        if posting is None:
            raise GroundTruthError(f"posting {pid} not found")
        row = db.scalar(
            select(Application).where(
                Application.student_id == sid, Application.posting_version_id == posting.id
            )
        )
        if row is None:
            row = Application(
                id=uuid.uuid4(), student_id=sid, posting_id=pid, posting_version_id=posting.id
            )
            db.add(row)
            counts["created"] += 1
        else:
            counts["updated"] += 1
        row.outcome = r["outcome"]
        row.stage = r.get("stage")
        row.applied_at = date.fromisoformat(r["applied_at"]) if r.get("applied_at") else None
        row.source = str(r.get("source") or "placement office")
        row.verified_by = r.get("verified_by")
        if r.get("resume_ref"):
            resume = db.scalar(select(Resume).where(Resume.external_ref == r["resume_ref"]))
            row.resume_id = resume.id if resume else None
    db.commit()
    return counts


def main(argv: list[str] | None = None) -> int:
    args = argv or sys.argv[1:]
    if args not in (["students"], ["applications"]):
        print(
            "usage: python -m app.services.ground_truth students|applications < file.jsonl",
            file=sys.stderr,
        )
        return 2
    records = [json.loads(line) for line in sys.stdin if line.strip()]
    try:
        with get_sessionmaker()() as session:
            fn = import_students if args == ["students"] else import_applications
            print(fn(session, records))
    except GroundTruthError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
