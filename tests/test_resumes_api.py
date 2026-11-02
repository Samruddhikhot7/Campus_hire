"""Résumé endpoints, the parse job and its retries, against live postgres and redis.

Run with `make test-integration` (starts throwaway postgres and redis containers) or in CI.
"""

import json
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.deps import get_parse_queue
from app.core.config import Settings, get_settings
from app.db.models import Job, ProfileItem, Resume
from app.db.session import get_sessionmaker
from app.main import create_app
from app.schemas.parsing import ParseRejectionIn, ParseResultIn
from app.services import parsing_job
from app.services.ml_client import ParseOutcome
from app.services.storage import LocalFileStore
from ml.parsing.fields import SpacyOrgExtractor
from ml.parsing.pipeline import ParserConfig, parse_document
from ml.parsing.validation import FileRejectedError, FileType
from ml.skills.matcher import TaxonomySkillMatcher
from ml.skills.taxonomy import Taxonomy
from tests.conftest import fixture_bytes, requires_services
from tests.test_scope_no_fairness import SENSITIVE_KEYS

pytestmark = [pytest.mark.integration, requires_services]

STUDENT = uuid.UUID("00000000-0000-4000-8000-00000000f1f1")
OTHER_STUDENT = uuid.UUID("00000000-0000-4000-8000-00000000f2f2")
API = "/api/v1"


class InProcessParseClient:
    """Runs the real parsing pipeline in the test process instead of over HTTP."""

    config = ParserConfig(orgs=SpacyOrgExtractor())

    def parse(self, file_type: str, data: bytes, taxonomy: Taxonomy | None = None) -> ParseOutcome:
        config = self.config
        if taxonomy is not None:
            config = replace(config, skills=TaxonomySkillMatcher(taxonomy))
        try:
            result = parse_document(FileType(file_type), data, config)
        except FileRejectedError as exc:
            return ParseOutcome(rejection=ParseRejectionIn(code=exc.code.value, detail=exc.detail))
        return ParseOutcome(result=ParseResultIn.model_validate(result.model_dump()))


class RecordingQueue:
    def __init__(self) -> None:
        self.job_ids: list[uuid.UUID] = []

    def enqueue_parse(self, job_id: uuid.UUID) -> None:
        self.job_ids.append(job_id)


@pytest.fixture
def api_settings(tmp_path: Path) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="test",
        dev_auth_enabled=True,
        upload_dir=str(tmp_path / "uploads"),
        provenance_guard=True,
        guard_forbidden_keys=list(SENSITIVE_KEYS),
        rate_limit_per_minute=0,
    )


@pytest.fixture
def queue() -> RecordingQueue:
    return RecordingQueue()


@pytest.fixture
def api(
    clean_db: None,
    api_settings: Settings,
    queue: RecordingQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    app: FastAPI = create_app(api_settings)
    app.dependency_overrides[get_settings] = lambda: api_settings
    app.dependency_overrides[get_parse_queue] = lambda: queue
    store = LocalFileStore(api_settings.upload_dir)
    monkeypatch.setattr(parsing_job, "get_file_store", lambda: store)
    monkeypatch.setattr(parsing_job, "get_parse_client", InProcessParseClient)
    with TestClient(app, headers={"X-Dev-Student-Id": str(STUDENT)}) as client:
        yield client


def upload(client: TestClient, name: str, data: bytes | None = None) -> Any:
    content = data if data is not None else fixture_bytes(name)
    return client.post(f"{API}/resumes", files={"file": (name, content)})


def upload_and_parse(client: TestClient, queue: RecordingQueue, name: str) -> dict[str, str]:
    response = upload(client, name)
    assert response.status_code == 202, response.text
    body: dict[str, str] = response.json()
    assert queue.job_ids == [uuid.UUID(body["job_id"])]
    parsing_job.run_parse_job(body["job_id"])  # what the worker does
    return body


# ----------------------------------------------------------------------------- upload


@pytest.mark.parametrize("name", ["FIXTURE_resume.docx", "FIXTURE_resume.txt"])
def test_student_upload_is_pdf_only(api: TestClient, queue: RecordingQueue, name: str) -> None:
    """DOCX and TXT are refused at the student upload (415); the parser still reads them for the
    college import and the parser evaluation (tests/test_parsing_fixtures.py)."""
    response = upload(api, name)
    assert response.status_code == 415
    assert response.json()["code"] == "unsupported_file_type"
    assert queue.job_ids == []  # nothing stored, nothing queued
    assert api.get(f"{API}/resumes").json() == []
    renamed = upload(api, "resume.pdf", fixture_bytes(name))  # a non-PDF named .pdf
    assert renamed.status_code == 415
    assert renamed.json()["code"] == "content_does_not_match_extension"


@pytest.mark.parametrize(
    "name",
    [
        "FIXTURE_resume_text.pdf",
        "FIXTURE_resume_two_column.pdf",
        "FIXTURE_resume_scanned.pdf",
    ],
)
def test_parseable_fixtures_end_parsed(api: TestClient, queue: RecordingQueue, name: str) -> None:
    body = upload_and_parse(api, queue, name)
    job = api.get(body["job_url"]).json()
    resume = api.get(f"{API}/resumes/{body['resume_id']}").json()
    if name == "FIXTURE_resume_scanned.pdf" and resume["parse_status"] == "rejected":
        pytest.skip("tesseract is not installed")
    assert job["status"] == "succeeded"
    assert job["attempts"] == 1
    assert resume["parse_status"] == "parsed"
    assert "[NAME]" in resume["text_masked"]
    assert resume["sections"]
    assert "text_raw" not in resume  # the raw text is stored, never served


def test_encrypted_pdf_is_accepted_then_rejected_by_the_job(
    api: TestClient, queue: RecordingQueue, api_settings: Settings
) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_encrypted.pdf")
    job = api.get(body["job_url"]).json()
    assert (job["status"], job["error"]) == ("failed", "password_protected")
    resume = api.get(f"{API}/resumes/{body['resume_id']}").json()
    assert (resume["parse_status"], resume["parse_error"]) == ("rejected", "password_protected")
    # The rejected file is not kept.
    assert not [p for p in Path(api_settings.upload_dir).rglob("*") if p.is_file()]


def test_oversized_upload_is_413(
    api: TestClient, oversized_pdf: bytes, queue: RecordingQueue
) -> None:
    response = upload(api, "FIXTURE_oversized.pdf", oversized_pdf)
    assert response.status_code == 413
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "file_too_large"
    assert queue.job_ids == []


def test_wrong_type_upload_is_415(api: TestClient, queue: RecordingQueue) -> None:
    response = upload(api, "FIXTURE_wrong_type.pdf")
    assert response.status_code == 415
    assert response.json()["code"] == "content_does_not_match_extension"
    assert queue.job_ids == []


def test_duplicate_upload_is_409(api: TestClient, queue: RecordingQueue) -> None:
    first = upload(api, "FIXTURE_resume_text.pdf").json()
    again = upload(api, "FIXTURE_resume_text.pdf")
    assert again.status_code == 409
    assert again.json()["resume_id"] == first["resume_id"]


def test_requires_identity(api: TestClient) -> None:
    response = api.get(f"{API}/resumes", headers={"X-Dev-Student-Id": ""})
    assert response.status_code == 401


def test_other_students_cannot_see_a_resume(api: TestClient, queue: RecordingQueue) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    other = {"X-Dev-Student-Id": str(OTHER_STUDENT)}
    assert api.get(f"{API}/resumes/{body['resume_id']}", headers=other).status_code == 404
    assert api.get(f"{API}/resumes/{body['resume_id']}/profile", headers=other).status_code == 404
    assert api.get(body["job_url"], headers=other).status_code == 404
    assert api.delete(f"{API}/resumes/{body['resume_id']}", headers=other).status_code == 404
    assert api.get(f"{API}/resumes", headers=other).json() == []


# ----------------------------------------------------------------------------- profile


def test_patch_stores_edits_with_confirmed_by_student(
    api: TestClient, queue: RecordingQueue
) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    url = f"{API}/resumes/{body['resume_id']}/profile"
    profile = api.get(url).json()
    assert profile["items"]
    assert not any(i["confirmed_by_student"] for i in profile["items"])
    project = next(i for i in profile["items"] if i["item_type"] == "project")
    education = next(i for i in profile["items"] if i["item_type"] == "education")

    patch = {
        "items": [
            {"id": project["id"], "fields": {"title": "FIXTURE Tracker v2", "links": None}},
            {"id": education["id"]},  # confirm without changes
            {"item_type": "certification", "fields": {"title": "FIXTURE Added", "end": "2024"}},
        ]
    }
    response = api.patch(url, json=patch)
    assert response.status_code == 200, response.text
    items = {i["id"]: i for i in response.json()["items"]}
    edited = items[project["id"]]
    assert edited["confirmed_by_student"] is True
    assert edited["flagged"] is False
    assert edited["data"]["fields"]["title"] == {
        "value": "FIXTURE Tracker v2",
        "match_type": "student",
        "confidence": 1.0,
        "flagged": False,
    }
    assert "links" not in edited["data"]["fields"]
    assert items[education["id"]]["confirmed_by_student"] is True
    added = [i for i in items.values() if i["data"]["source_section"] == "student"]
    assert len(added) == 1
    assert added[0]["confirmed_by_student"] is True

    # Stored in the database, not only echoed back.
    with get_sessionmaker()() as session:
        row = session.get(ProfileItem, uuid.UUID(project["id"]))
        assert row is not None
        assert row.confirmed_by_student is True
        assert row.confirmed_at is not None
        assert row.data["fields"]["title"]["value"] == "FIXTURE Tracker v2"
        untouched = session.scalars(
            select(ProfileItem).where(
                ProfileItem.resume_id == uuid.UUID(body["resume_id"]),
                ProfileItem.item_type == "achievement",
            )
        ).all()
        assert untouched
        assert all(not r.confirmed_by_student for r in untouched)


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"cgpa": "9.5"}, "invalid_field_value"),  # a number on a 10-point scale
        ({"cgpa": 12}, "invalid_field_value"),
        ({"percentage": "90"}, "field_not_allowed"),
        ({"start": "June 2021"}, "invalid_field_value"),
    ],
)
def test_patch_refuses_bad_academic_and_other_values(
    api: TestClient, queue: RecordingQueue, fields: dict[str, str], code: str
) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    url = f"{API}/resumes/{body['resume_id']}/profile"
    education = next(i for i in api.get(url).json()["items"] if i["item_type"] == "education")
    response = api.patch(url, json={"items": [{"id": education["id"], "fields": fields}]})
    assert response.status_code == 422
    assert response.json()["code"] == code


def test_patch_remove_item(api: TestClient, queue: RecordingQueue) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    url = f"{API}/resumes/{body['resume_id']}/profile"
    items = api.get(url).json()["items"]
    response = api.patch(url, json={"items": [{"id": items[0]["id"], "remove": True}]})
    assert response.status_code == 200
    assert items[0]["id"] not in {i["id"] for i in response.json()["items"]}


# ----------------------------------------------------------------------------- delete, jobs


def test_delete_removes_rows_and_file(
    api: TestClient, queue: RecordingQueue, api_settings: Settings
) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    resume_id = uuid.UUID(body["resume_id"])
    with get_sessionmaker()() as session:
        uri = session.get(Resume, resume_id).file_uri  # type: ignore[union-attr]
    store = LocalFileStore(api_settings.upload_dir)
    assert uri is not None
    assert store.read(uri)

    assert api.delete(f"{API}/resumes/{resume_id}").status_code == 204
    assert api.get(f"{API}/resumes/{resume_id}").status_code == 404
    with get_sessionmaker()() as session:
        assert session.get(Resume, resume_id) is None
        assert not session.scalars(
            select(ProfileItem).where(ProfileItem.resume_id == resume_id)
        ).all()
    with pytest.raises(FileNotFoundError):
        store.read(uri)


def test_job_events_stream(api: TestClient, queue: RecordingQueue) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    with api.stream("GET", body["events_url"]) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    events = [chunk for chunk in text.split("\n\n") if chunk.startswith("event: status")]
    assert events
    payload = json.loads(events[-1].split("data: ", 1)[1])
    assert payload["status"] == "succeeded"


def test_deleted_resume_ends_job_without_retry(api: TestClient, queue: RecordingQueue) -> None:
    response = upload(api, "FIXTURE_resume_text.pdf").json()
    api.delete(f"{API}/resumes/{response['resume_id']}")
    parsing_job.run_parse_job(response["job_id"])
    job = api.get(response["job_url"]).json()
    assert (job["status"], job["error"]) == ("failed", "resume_deleted")


# ----------------------------------------------------------------------------- retries


def test_worker_retries_a_failed_job_twice(
    clean_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real RQ worker on redis: ml-service unreachable, so 1 attempt + 2 retries, then failed."""
    from rq import Queue, SimpleWorker

    from app.core.redis import redis_from_settings

    monkeypatch.setenv("ML_SERVICE_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    monkeypatch.setenv("ML_SERVICE_TIMEOUT", "1")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("PARSE_RETRY_INTERVALS", "[0, 0]")
    monkeypatch.setenv("RQ_QUEUE", f"test-{uuid.uuid4().hex}")
    get_settings.cache_clear()
    settings = get_settings()
    store = LocalFileStore(tmp_path)
    resume = Resume(
        id=uuid.uuid4(),
        student_id=STUDENT,
        file_type="txt",
        size_bytes=7,
        sha256="0" * 64,
        parse_status="queued",
        parse_warnings=[],
    )
    resume.file_uri = store.save(f"{STUDENT}/{resume.id}", b"FIXTURE")
    job = Job(
        id=uuid.uuid4(),
        type="parse_resume",
        entity="resume",
        entity_id=resume.id,
        owner_id=STUDENT,
        status="queued",
        attempts=0,
    )
    with get_sessionmaker()() as session:
        session.add_all([resume, job])
        session.commit()

    parsing_job.RqParseQueue(settings).enqueue_parse(job.id)
    connection = redis_from_settings(settings)
    try:
        worker = SimpleWorker(
            [Queue(settings.rq_queue, connection=connection)], connection=connection
        )
        worker.work(burst=True)
    finally:
        get_settings.cache_clear()

    with get_sessionmaker()() as session:
        stored_job = session.get(Job, job.id)
        stored_resume = session.get(Resume, resume.id)
    assert stored_job is not None
    assert stored_resume is not None
    assert stored_job.attempts == 3  # first attempt + 2 retries
    assert (stored_job.status, stored_job.error) == ("failed", "ml_service_unreachable")
    assert (stored_resume.parse_status, stored_resume.parse_error) == (
        "failed",
        "ml_service_unreachable",
    )


def test_student_can_edit_stated_cgpa(api: TestClient, queue: RecordingQueue) -> None:
    body = upload_and_parse(api, queue, "FIXTURE_resume_text.pdf")
    url = f"{API}/resumes/{body['resume_id']}/profile"
    education = next(i for i in api.get(url).json()["items"] if i["item_type"] == "education")
    response = api.patch(url, json={"items": [{"id": education["id"], "fields": {"cgpa": 8.4}}]})
    assert response.status_code == 200, response.text
    edited = next(i for i in response.json()["items"] if i["id"] == education["id"])
    assert edited["data"]["fields"]["cgpa"]["value"] == 8.4
    assert edited["data"]["fields"]["cgpa"]["match_type"] == "student"
