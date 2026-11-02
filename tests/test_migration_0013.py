"""Migration 0013 against live postgres (make test-integration): failed analyses are kept beside
a retry, and the downgrade refuses to drop them. FIXTURE data only."""

import uuid

import pytest
from alembic import command
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.db.session import get_engine
from tests.conftest import requires_services
from tests.test_migration_0012 import ALEMBIC, STUDENT, _analysis, _insert, _posting

pytestmark = [pytest.mark.integration, requires_services]


def test_failed_rows_repeat_the_key_live_rows_do_not(clean_db: None) -> None:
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
                "sha256": "d" * 64,
                "parse_status": "parsed",
                "parse_warnings": "[]",
            },
        )
        fixed = {"threshold_policy": "fixed_0.25"}
        _analysis(conn, posting, resume, status="failed", **fixed)
        _analysis(conn, posting, resume, status="failed", **fixed)  # a second failed attempt
        _analysis(conn, posting, resume, status="ready", **fixed)  # the retry that worked
    with pytest.raises(IntegrityError), engine.begin() as conn:
        _analysis(conn, posting, resume, status="queued", **fixed)  # two live rows: refused
    with engine.begin() as conn:
        assert conn.scalar(text("SELECT count(*) FROM analyses")) == 3
        head = conn.scalar(text("SELECT version_num FROM alembic_version"))

    engine.dispose()
    with pytest.raises(RuntimeError, match="refusing to downgrade 0013"):
        command.downgrade(ALEMBIC, "0012")
    with get_engine().begin() as conn:
        assert conn.scalar(text("SELECT version_num FROM alembic_version")) == head
        assert conn.scalar(text("SELECT count(*) FROM analyses")) == 3
