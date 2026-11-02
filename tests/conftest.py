import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPO = FIXTURES.parents[1]
INTEGRATION = os.environ.get("RUN_INTEGRATION") == "1"


def fixture_bytes(name: str) -> bytes:
    assert name.startswith("FIXTURE_"), "fixtures are named FIXTURE_*"
    return (FIXTURES / name).read_bytes()


@pytest.fixture
def oversized_pdf() -> bytes:
    """FIXTURE text PDF padded past the 5 MB cap. Built here so no 5 MB file is committed."""
    data = fixture_bytes("FIXTURE_resume_text.pdf")
    return data + b"\n%FIXTURE padding " + b"0" * (5 * 1024 * 1024)


@pytest.fixture
def settings() -> Settings:
    # _env_file=None: tests never read a developer's .env.
    return Settings(_env_file=None, app_env="test", readiness_timeout=0.5)  # type: ignore[call-arg]


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    application = create_app(settings)
    application.dependency_overrides[get_settings] = lambda: settings
    return application


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


# ----------------------------------------------------------------------------- database

requires_services = pytest.mark.skipif(
    not INTEGRATION, reason="needs postgres and redis: RUN_INTEGRATION=1 (make test-integration)"
)


def _wipe_test_database() -> None:
    """Empty every table of the throwaway integration database (make test-services)."""
    from sqlalchemy import text

    from app.db.session import get_engine

    with get_engine().begin() as conn:
        tables = conn.scalars(
            text(
                "SELECT quote_ident(tablename) FROM pg_tables "
                "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
            )
        ).all()
        if tables:
            conn.execute(text(f"TRUNCATE {', '.join(tables)} CASCADE"))
    get_engine().dispose()


@pytest.fixture(scope="session")
def migrated_db() -> Iterator[None]:
    """Apply the real Alembic migrations once to the database named by POSTGRES_*."""
    from alembic import command
    from alembic.config import Config

    from app.db.session import get_engine, get_sessionmaker

    get_engine().dispose()
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()
    config = Config(str(REPO / "backend" / "alembic.ini"))
    _wipe_test_database()  # the downgrades refuse to drop rows they would lose (0012)
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    yield
    get_engine().dispose()


@pytest.fixture
def clean_db(migrated_db: None) -> None:
    from sqlalchemy import text

    from app.db.session import get_engine

    with get_engine().begin() as conn:
        conn.execute(
            text(
                "TRUNCATE real_data_check_results, real_data_check_runs, idempotency_keys, "
                "model_approvals, shortlist_overrides, student_applications, analyses, audit_log, "
                "consents, "
                "deletion_requests, datasets, "
                "recommendation_progress, what_if_results, recommendations, "
                "catalogue_imports, feedback_entries, feedback_imports, "
                "explanations, predictions, model_registry, applications, students, jobs, "
                "experiments, experiment_runs, annotations, similarity_results, resume_skills, "
                "posting_skills, job_postings, companies, skills, profile_items, "
                "resume_sections, resume_text, resumes"
            )
        )
