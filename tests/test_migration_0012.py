"""Migration 0012 against live postgres (make test-integration). It must keep every existing row:
analyses become threshold_policy 'legacy', postings keep their visibility, and verified placement
outcomes (`applications`) are untouched (CLAUDE.md rules 11 and 12). FIXTURE data only."""

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from app.db.session import get_engine
from tests.conftest import REPO, requires_services

pytestmark = [pytest.mark.integration, requires_services]

ALEMBIC = Config(str(REPO / "backend" / "alembic.ini"))
STUDENT = uuid.UUID("00000000-0000-0000-0000-00000000f012")
AUTHOR = uuid.UUID("00000000-0000-0000-0000-00000000e012")
TABLES = {
    "companies",
    "job_postings",
    "resumes",
    "analyses",
    "students",
    "applications",
    "student_applications",
}


def _insert(conn: Connection, table: str, row: dict[str, Any]) -> None:
    assert table in TABLES
    assert all(c.isidentifier() for c in row)
    cols = ", ".join(row)
    params = ", ".join(f":{c}" for c in row)
    sql = f"INSERT INTO {table} ({cols}) VALUES ({params})"  # noqa: S608 - allowlisted names
    conn.execute(text(sql), row)


def _row(conn: Connection, table: str, row_id: uuid.UUID) -> dict[str, Any]:
    assert table in TABLES
    sql = f"SELECT * FROM {table} WHERE id = :id"  # noqa: S608 - allowlisted table name
    found = conn.execute(text(sql), {"id": row_id})
    return dict(found.mappings().one())


def _posting(conn: Connection, company: uuid.UUID, *, visible: bool | None) -> uuid.UUID:
    row: dict[str, Any] = {
        "id": uuid.uuid4(),
        "posting_id": uuid.uuid4(),
        "version": 1,
        "is_current": True,
        "company_id": company,
        "title": "FIXTURE posting",
        "description": "FIXTURE description",
        "eligibility": "{}",
        "status": "open",
        "created_by": AUTHOR,
    }
    if visible is not None:
        row["visible_to_students"] = visible
    _insert(conn, "job_postings", row)
    return row["id"]


def _analysis(
    conn: Connection, posting_version: uuid.UUID, resume: uuid.UUID, **extra: Any
) -> uuid.UUID:
    posting_id = conn.scalar(
        text("SELECT posting_id FROM job_postings WHERE id = :id"), {"id": posting_version}
    )
    row = {
        "id": uuid.uuid4(),
        "student_id": STUDENT,
        "resume_id": resume,
        "posting_id": posting_id,
        "posting_version_id": posting_version,
        "posting_version": 1,
        "resume_text_hash": "FIXTURE" + "0" * 57,
        "status": "ready",
        "stages": json.dumps({"gate": {"status": "ready", "payload": {"threshold": 0.5}}}),
        **extra,
    }
    _insert(conn, "analyses", row)
    return row["id"]


@pytest.fixture
def at_0011(clean_db: None) -> Iterator[None]:
    """The schema as it was before 0012; always back at head afterwards."""
    get_engine().dispose()
    command.downgrade(ALEMBIC, "0011")
    try:
        yield
    finally:
        get_engine().dispose()
        command.upgrade(ALEMBIC, "head")


def test_upgrade_keeps_existing_rows(at_0011: None) -> None:
    with get_engine().begin() as conn:
        company = uuid.uuid4()
        _insert(conn, "companies", {"id": company, "name": "FIXTURE Co"})
        shown = _posting(conn, company, visible=True)
        hidden = _posting(conn, company, visible=False)
        defaulted = _posting(conn, company, visible=None)  # the 0011 default: visible
        resume = uuid.uuid4()
        _insert(
            conn,
            "resumes",
            {
                "id": resume,
                "student_id": STUDENT,
                "file_type": "pdf",
                "size_bytes": 1,
                "sha256": "f" * 64,
                "parse_status": "parsed",
                "parse_warnings": "[]",
            },
        )
        analysis = _analysis(conn, shown, resume)
        _insert(conn, "students", {"id": STUDENT})
        outcome = uuid.uuid4()
        _insert(
            conn,
            "applications",
            {
                "id": outcome,
                "student_id": STUDENT,
                "posting_id": conn.scalar(
                    text("SELECT posting_id FROM job_postings WHERE id = :id"), {"id": shown}
                ),
                "posting_version_id": shown,
                "resume_id": resume,
                "outcome": "selected",
                "source": "FIXTURE placement office",
                "verified_by": "FIXTURE",
            },
        )
        before_analysis = _row(conn, "analyses", analysis)
        before_outcome = _row(conn, "applications", outcome)

    get_engine().dispose()
    command.upgrade(ALEMBIC, "head")

    with get_engine().begin() as conn:
        after = _row(conn, "analyses", analysis)
        assert after.pop("threshold_policy") == "legacy"
        assert after.pop("application_id") is None
        assert after == before_analysis  # nothing else about the analysis changed
        assert _row(conn, "applications", outcome) == before_outcome
        rows = conn.execute(text("SELECT id, visible_to_students FROM job_postings"))
        visible: dict[uuid.UUID, bool] = {r[0]: r[1] for r in rows}
        assert visible == {shown: True, hidden: False, defaulted: True}
        # Only postings created from now on start unpublished.
        assert (
            _row(conn, "job_postings", _posting(conn, company, visible=None))["visible_to_students"]
            is False
        )
        # Re-analysing the same résumé under the fixed threshold adds a row beside the legacy one.
        _analysis(conn, shown, resume, threshold_policy="fixed_0.25")
        assert conn.scalar(text("SELECT count(*) FROM analyses")) == 2
        assert conn.scalar(text("SELECT count(*) FROM student_applications")) == 0


def test_new_constraints(clean_db: None) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        company = uuid.uuid4()
        _insert(conn, "companies", {"id": company, "name": "FIXTURE Co"})
        posting = _posting(conn, company, visible=True)
        resume = uuid.uuid4()
        _insert(
            conn,
            "resumes",
            {
                "id": resume,
                "student_id": STUDENT,
                "file_type": "pdf",
                "size_bytes": 1,
                "sha256": "e" * 64,
                "parse_status": "parsed",
                "parse_warnings": "[]",
            },
        )
        posting_id = conn.scalar(
            text("SELECT posting_id FROM job_postings WHERE id = :id"), {"id": posting}
        )
        application = uuid.uuid4()
        _insert(
            conn,
            "student_applications",
            {
                "id": application,
                "student_id": STUDENT,
                "posting_id": posting_id,
                "posting_version_id": posting,
                "resume_id": resume,
            },
        )
        first = _analysis(
            conn, posting, resume, threshold_policy="fixed_0.25", application_id=application
        )
        conn.execute(
            text("UPDATE student_applications SET latest_analysis_id = :a WHERE id = :id"),
            {"a": first, "id": application},
        )
        row = _row(conn, "student_applications", application)
        assert row["status"] == "submitted"
        assert row["latest_analysis_id"] == first

    refused: list[tuple[str, dict[str, Any]]] = [
        # One application per student and posting.
        (
            "student_applications",
            {
                "id": uuid.uuid4(),
                "student_id": STUDENT,
                "posting_id": posting_id,
                "posting_version_id": posting,
            },
        ),
        # Only the two known statuses.
        (
            "student_applications",
            {
                "id": uuid.uuid4(),
                "student_id": uuid.uuid4(),
                "posting_id": posting_id,
                "posting_version_id": posting,
                "status": "selected",
            },
        ),
    ]
    for table, values in refused:
        with pytest.raises(IntegrityError), engine.begin() as conn:
            _insert(conn, table, values)
    # The same analysis under the same policy twice, or an unknown policy.
    for policy in ("fixed_0.25", "other"):
        with pytest.raises(IntegrityError), engine.begin() as conn:
            _analysis(conn, posting, resume, threshold_policy=policy)
    with pytest.raises(IntegrityError), engine.begin() as conn:
        _analysis(conn, posting, resume)  # no policy given: NOT NULL, there is no server default

    # Going back to 0011 would lose the application: the downgrade refuses and changes nothing.
    with engine.begin() as conn:
        head = conn.scalar(text("SELECT version_num FROM alembic_version"))
    engine.dispose()
    with pytest.raises(RuntimeError, match="refusing to downgrade 0012"):
        command.downgrade(ALEMBIC, "0011")
    with get_engine().begin() as conn:
        assert conn.scalar(text("SELECT version_num FROM alembic_version")) == head
        assert conn.scalar(text("SELECT count(*) FROM student_applications")) == 1
