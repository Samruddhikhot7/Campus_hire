"""Skills import, versioned postings, skill extraction and matches, against live postgres.

The ML service runs in-process: `InProcessMlClient` is the real HTTP client with its transport
swapped for the ml-service app, so the taxonomy push-and-retry protocol is exercised too. The
embedding model is the deterministic FIXTURE stand-in from test_similarity.py.
"""

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.deps import get_match_queue, get_ml_client, get_parse_queue
from app.core.config import Settings, get_settings
from app.db.models import ResumeSkill, SimilarityResult, Skill
from app.db.session import get_sessionmaker
from app.main import create_app
from app.services import match_job, parsing_job
from app.services.ml_client import HttpMlClient, MlServiceError, _OutOfDateError
from app.services.storage import LocalFileStore
from ml.parsing.fields import SpacyOrgExtractor
from ml.parsing.pipeline import ParserConfig
from ml.service import SimilarityResources
from ml.service import create_app as create_ml_app
from ml.similarity.combine import EQUAL
from tests.conftest import FIXTURES, requires_services
from tests.test_resumes_api import API, STUDENT, InProcessParseClient, RecordingQueue, upload
from tests.test_scope_no_fairness import SENSITIVE_KEYS
from tests.test_similarity import HashEmbedding

pytestmark = [pytest.mark.integration, requires_services]

EDITOR = {"X-Dev-Admin-Id": str(uuid.UUID(int=0xE1)), "X-Dev-Role": "admin_editor"}
VIEWER = {"X-Dev-Admin-Id": str(uuid.UUID(int=0xE2)), "X-Dev-Role": "admin_viewer"}
OTHER_STUDENT = {"X-Dev-Student-Id": str(uuid.UUID(int=0xF3))}

DESCRIPTION = """FIXTURE Backend Engineer
Responsibilities:
Build REST services in Python and maintain SQL databases.
Requirements:
Must have strong Python and SQL.
Experience with Docker is a plus.
Benefits:
Free FIXTURE snacks.
"""
POSTING = {
    "company": "FIXTURE Corp",
    "title": "FIXTURE Backend Engineer",
    "description": DESCRIPTION,
    "role_family": "software",
    "skills": [
        {"skill": "Python", "requirement_type": "mandatory", "weight": 1.0},
        {"skill": "SQL", "requirement_type": "mandatory", "weight": 1.0},
        {"skill": "Docker", "requirement_type": "preferred", "weight": 0.5},
    ],
    "visible_to_students": True,  # published at creation; new postings default to unpublished
}


class InProcessMlClient(HttpMlClient):
    """HttpMlClient whose requests go to an in-process ml-service app."""

    def __init__(self, ml: TestClient) -> None:
        self.ml = ml
        self.calls: list[tuple[str, str]] = []
        self.explain_timeout = 0.0  # in process: no network timeout

    def _send(
        self, method: str, path: str, body: bytes, content_type: str, timeout: float | None = None
    ) -> bytes:
        self.calls.append((method, path.split("?")[0]))
        response = self.ml.request(
            method, path, content=body, headers={"Content-Type": content_type}
        )
        if response.status_code == 409 and b"taxonomy_out_of_date" in response.content:
            raise _OutOfDateError
        if response.status_code >= 400:
            raise MlServiceError(f"ml_service_http_{response.status_code}")
        return response.content


class RecordingMatchQueue:
    def __init__(self) -> None:
        self.job_ids: list[uuid.UUID] = []

    def enqueue_match(self, job_id: uuid.UUID) -> None:
        self.job_ids.append(job_id)


@pytest.fixture
def ml_app() -> Iterator[TestClient]:
    resources = SimilarityResources(embedder=HashEmbedding(), lexical=None, weights=EQUAL)
    app = create_ml_app(ParserConfig(orgs=SpacyOrgExtractor()), similarity_resources=resources)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def ml(ml_app: TestClient) -> InProcessMlClient:
    return InProcessMlClient(ml_app)


@pytest.fixture
def match_queue() -> RecordingMatchQueue:
    return RecordingMatchQueue()


@pytest.fixture
def api(
    clean_db: None,
    tmp_path: Any,
    ml: InProcessMlClient,
    match_queue: RecordingMatchQueue,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="test",
        dev_auth_enabled=True,
        upload_dir=str(tmp_path / "up"),
        provenance_guard=True,
        guard_forbidden_keys=list(SENSITIVE_KEYS),
        rate_limit_per_minute=0,  # tested on its own (tests/test_workflow_api.py)
    )
    app: FastAPI = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_parse_queue] = RecordingQueue
    app.dependency_overrides[get_match_queue] = lambda: match_queue
    app.dependency_overrides[get_ml_client] = lambda: ml
    store = LocalFileStore(settings.upload_dir)
    monkeypatch.setattr(parsing_job, "get_file_store", lambda: store)
    monkeypatch.setattr(parsing_job, "get_parse_client", InProcessParseClient)
    monkeypatch.setattr(match_job, "get_ml_client", lambda: ml)
    with TestClient(app, headers={"X-Dev-Student-Id": str(STUDENT)}) as client:
        yield client


def import_fixture_taxonomy(api: TestClient) -> Any:
    data = (FIXTURES / "FIXTURE_taxonomy.csv").read_bytes()
    return api.post(
        f"{API}/admin/skills/import",
        files={"file": ("FIXTURE_taxonomy.csv", data)},
        headers=EDITOR,
    )


def create_posting(api: TestClient, body: dict[str, Any] | None = None) -> dict[str, Any]:
    response = api.post(f"{API}/postings", json=body or POSTING, headers=EDITOR)
    assert response.status_code == 201, response.text
    out: dict[str, Any] = response.json()
    return out


def parsed_resume(api: TestClient) -> str:
    response = upload(api, "FIXTURE_resume_text.pdf")
    assert response.status_code == 202, response.text
    body = response.json()
    parsing_job.run_parse_job(body["job_id"])
    return str(body["resume_id"])


# ----------------------------------------------------------------------------- taxonomy


def test_taxonomy_import_is_editor_only_and_idempotent(api: TestClient) -> None:
    data = (FIXTURES / "FIXTURE_taxonomy.csv").read_bytes()
    files = {"file": ("FIXTURE_taxonomy.csv", data)}
    assert api.post(f"{API}/admin/skills/import", files=files).status_code == 403
    viewer = api.post(f"{API}/admin/skills/import", files=files, headers=VIEWER)
    assert viewer.status_code == 403

    first = import_fixture_taxonomy(api)
    assert first.status_code == 200, first.text
    assert first.json()["created"] == first.json()["skills"] == 24
    again = import_fixture_taxonomy(api).json()
    assert again["unchanged"] == 24
    assert again["version"] == first.json()["version"]

    skills = {s["canonical_name"]: s for s in api.get(f"{API}/skills").json()}
    # The taxonomy file's own prerequisite column (C++ after C) is validated but never stored or
    # shown: only a verified catalogue load sets prerequisites (docs/recommend.md).
    assert skills["C++"]["prerequisites"] == []
    assert "ReactJS" in skills["React"]["aliases"]


def test_invalid_taxonomy_is_rejected(api: TestClient) -> None:
    bad = b"canonical_name,category,aliases,prerequisites\nPandas,library,,Numpy\n"
    response = api.post(
        f"{API}/admin/skills/import", files={"file": ("FIXTURE_bad.csv", bad)}, headers=EDITOR
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_taxonomy"
    assert "unknown prerequisite" in response.json()["detail"]


# ----------------------------------------------------------------------------- postings


def test_posting_crud_and_versions(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    assert api.post(f"{API}/postings", json=POSTING).status_code == 403
    assert api.post(f"{API}/postings", json=POSTING, headers=VIEWER).status_code == 403

    created = create_posting(api)
    pid = created["posting_id"]
    assert created["version"] == 1
    assert [s["skill"] for s in created["skills"]] == ["Python", "SQL", "Docker"]

    edited = {**POSTING, "title": "FIXTURE Backend Engineer II", "base_version": 1}
    v2 = api.put(f"{API}/postings/{pid}", json=edited, headers=EDITOR)
    assert v2.status_code == 200, v2.text
    assert v2.json()["version"] == 2
    assert v2.json()["version_id"] != created["version_id"]

    stale = api.put(f"{API}/postings/{pid}", json=edited, headers=EDITOR)
    assert stale.status_code == 409
    assert stale.json()["code"] == "version_conflict"

    assert api.get(f"{API}/postings/{pid}").json()["title"] == "FIXTURE Backend Engineer II"
    old = api.get(f"{API}/postings/{pid}?version=1", headers=VIEWER).json()
    assert old["title"] == "FIXTURE Backend Engineer"
    assert old["is_current"] is False
    assert api.get(f"{API}/postings/{pid}?version=1").status_code == 403  # students: current only
    versions = api.get(f"{API}/postings/{pid}/versions", headers=EDITOR).json()
    assert [v["version"] for v in versions] == [1, 2]

    assert api.delete(f"{API}/postings/{pid}", headers=EDITOR).status_code == 204
    assert api.get(f"{API}/postings/{pid}").status_code == 404  # archived: hidden from students
    assert api.get(f"{API}/postings").json() == []
    assert api.get(f"{API}/postings/{pid}", headers=VIEWER).json()["status"] == "archived"


def test_posting_skills_must_be_canonical(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    body = {**POSTING, "skills": [{"skill": "ReactJS", "weight": 1.0}]}
    response = api.post(f"{API}/postings", json=body, headers=EDITOR)
    assert response.status_code == 422
    assert response.json()["unknown"] == ["ReactJS"]
    twice = {
        **POSTING,
        "skills": [{"skill": "Python", "weight": 1}, {"skill": "Python", "weight": 1}],
    }
    assert api.post(f"{API}/postings", json=twice, headers=EDITOR).status_code == 422


def test_extract_skills_proposes_without_saving(api: TestClient, ml: InProcessMlClient) -> None:
    import_fixture_taxonomy(api)
    pid = create_posting(api, {**POSTING, "skills": []})["posting_id"]
    response = api.post(f"{API}/postings/{pid}/extract-skills", headers=EDITOR)
    assert response.status_code == 200, response.text
    proposals = {p["skill"]: p for p in response.json()["proposals"]}
    assert proposals["Python"]["requirement_type"] == "mandatory"
    assert proposals["Docker"]["requirement_type"] == "preferred"
    assert proposals["Docker"]["evidence"] == "Experience with Docker is a plus."
    # The first call found ml-service without the taxonomy: pushed it, then retried.
    assert ml.calls[:3] == [
        ("POST", "/extract-skills"),
        ("PUT", "/taxonomy"),
        ("POST", "/extract-skills"),
    ]
    assert api.get(f"{API}/postings/{pid}").json()["skills"] == []  # nothing saved
    student = api.post(f"{API}/postings/{pid}/extract-skills")
    assert student.status_code == 403


# ----------------------------------------------------------------------------- matches


def test_parse_job_stores_resume_skills(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    resume_id = parsed_resume(api)
    with get_sessionmaker()() as session:
        rows = session.execute(
            select(Skill.canonical_name, ResumeSkill.evidence_span)
            .join(ResumeSkill, ResumeSkill.skill_id == Skill.id)
            .where(ResumeSkill.resume_id == uuid.UUID(resume_id))
        ).all()
    found = dict(rows)
    assert {"Python", "SQL", "React"} <= set(found)
    assert all("fixturova" not in e.lower() for e in found.values())  # evidence is masked text


def test_match_end_to_end(
    api: TestClient, ml: InProcessMlClient, match_queue: RecordingMatchQueue
) -> None:
    import_fixture_taxonomy(api)
    resume_id = parsed_resume(api)
    pid = create_posting(api)["posting_id"]

    accepted = api.post(f"{API}/matches", json={"resume_id": resume_id, "posting_id": pid})
    assert accepted.status_code == 202, accepted.text
    body = accepted.json()
    assert match_queue.job_ids == [uuid.UUID(body["job_id"])]
    assert api.get(body["match_url"]).json()["status"] == "queued"

    match_job.run_match_job(body["job_id"])  # what the worker does
    out = api.get(body["match_url"]).json()
    assert out["status"] == "succeeded", out
    assert out["method"] == "layered:coverage+tfidf+semantic"
    assert "fixture-hash-embedding" in out["model_version"]
    assert out["weights_validated"] is False
    assert out["data_gate_status"] == "not_applicable"
    coverage = out["signals"]["coverage"]
    assert coverage["score"] == pytest.approx(2.0 / 2.5)  # Python + SQL of Python, SQL, Docker
    assert [m["skill"] for m in coverage["matched"]] == ["Python", "SQL"]
    assert [m["skill"] for m in coverage["missing"]] == ["Docker"]
    assert out["signals"]["lexical"]["available"] is False
    assert 0 <= out["score"] <= 1
    assert api.get(f"{API}/jobs/{body['job_id']}").json()["status"] == "succeeded"

    # Only masked résumé text left the database.
    sent = [c for c in ml.calls if c == ("POST", "/match")]
    assert sent
    with get_sessionmaker()() as session:
        stored = session.get(SimilarityResult, uuid.UUID(body["match_id"]))
        assert stored is not None
        assert "fixturova" not in json.dumps(stored.subscores).lower()

    assert api.get(body["match_url"], headers=OTHER_STUDENT).status_code == 404
    assert api.get(body["match_url"], headers=VIEWER).status_code == 200


def test_match_needs_a_parsed_resume_of_your_own(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    resume_id = parsed_resume(api)
    pid = create_posting(api)["posting_id"]
    other = api.post(
        f"{API}/matches", json={"resume_id": resume_id, "posting_id": pid}, headers=OTHER_STUDENT
    )
    assert other.status_code == 404
    missing = api.post(
        f"{API}/matches", json={"resume_id": resume_id, "posting_id": str(uuid.uuid4())}
    )
    assert missing.status_code == 404
