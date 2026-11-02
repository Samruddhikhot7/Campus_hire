# ruff: noqa: F811  (pytest fixtures imported from other test modules)
"""Admin applicant views against live postgres and redis (make test-integration): only real
applicants, the qualification filters, the role matrix, purpose and audit, résumé access and
the CSV export. FIXTURE data only. `applications` (verified outcomes) stays untouched."""

import csv
import io
import uuid
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.admin_applicants import CSV_FIELDS
from app.api.deps import get_store
from app.db.models import Application
from app.db.session import get_sessionmaker
from app.services import analyses, parsing_job
from app.services.ml_client import MlServiceError
from tests.conftest import requires_services
from tests.fixtures.make_fixtures import write_lines
from tests.test_postings_api import (
    EDITOR,
    VIEWER,
    api,  # noqa: F401 - fixture
    import_fixture_taxonomy,
    match_queue,  # noqa: F401 - fixture
    ml,  # noqa: F401 - fixture
    ml_app,  # noqa: F401 - fixture
)
from tests.test_resumes_api import API
from tests.test_workflow_api import (
    CONSENT,
    company_and_posting,
    confirm_all,
    student_ready,
    wired,  # noqa: F401 - fixture
)

pytestmark = [pytest.mark.integration, requires_services]

PURPOSE = {"X-Purpose": "FIXTURE: review the applicants for this drive"}


def student(n: int) -> dict[str, str]:
    return {"X-Dev-Student-Id": str(uuid.UUID(int=0xA000 + n))}


def unrelated_pdf() -> bytes:
    """A FIXTURE résumé with none of the posting's skills (Python, SQL, Docker)."""
    doc = pymupdf.open()
    page = doc.new_page()
    entries = [
        ("Bo Fixturov", True),
        ("bo.fixturov@example.com | +91 90000 00002", False),
        ("EDUCATION", True),
        ("B.Tech in Mechanical Engineering, Fixture Institute of Technology, 2021 - 2025", False),
        ("SKILLS", True),
        ("Kubernetes, TensorFlow", False),
        ("PROJECTS", True),
        ("Fixture Turbine | TensorFlow", False),
        ("FIXTURE: generated test file, not a real person.", False),
    ]
    write_lines(page, 50, 60, entries)
    out: bytes = doc.tobytes(garbage=4, deflate=True)
    return out


def ready_with(api: TestClient, h: dict[str, str], data: bytes) -> str:
    assert api.post(f"{API}/me/consents", json=CONSENT, headers=h).status_code == 201
    up = api.post(f"{API}/resumes", files={"file": ("cv.pdf", data)}, headers=h)
    assert up.status_code == 202, up.text
    parsing_job.run_parse_job(up.json()["job_id"])
    rid = str(up.json()["resume_id"])
    confirm_all(api, rid, h)
    return rid


def apply(api: TestClient, pid: str, h: dict[str, str]) -> str:
    created = api.post(f"{API}/applications", json={"posting_id": pid}, headers=h)
    assert created.status_code == 201, created.text
    return str(created.json()["application_id"])


def run_latest(wired: dict[str, Any]) -> None:
    analyses.run_analysis_job(str(wired["analysis"].job_ids[-1]))


@pytest.fixture
def cohort(
    api: TestClient, wired: dict[str, Any], ml: Any, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """One posting; applicants that are qualified, below the threshold, pending and failed; and a
    student who only ran an analysis."""
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    ids: dict[str, str] = {}
    student_ready(api, student(1))
    ids["qualified"] = apply(api, pid, student(1))
    run_latest(wired)
    ready_with(api, student(2), unrelated_pdf())
    ids["below_threshold"] = apply(api, pid, student(2))
    run_latest(wired)
    student_ready(api, student(3))
    ids["pending"] = apply(api, pid, student(3))  # its analysis job has not run
    student_ready(api, student(4))
    ids["analysis_failed"] = apply(api, pid, student(4))

    class Down:
        def match(self, *_: Any, **__: Any) -> Any:
            raise MlServiceError("ml_unavailable")

        def __getattr__(self, name: str) -> Any:
            return getattr(ml, name)

    monkeypatch.setattr(analyses, "get_ml_client", lambda: Down())
    with pytest.raises(MlServiceError):
        run_latest(wired)
    monkeypatch.setattr(analyses, "get_ml_client", lambda: ml)
    rid = student_ready(api, student(5))  # analyses only, never applies
    plain = api.post(
        f"{API}/analyses", json={"resume_id": rid, "posting_id": pid}, headers=student(5)
    )
    assert plain.status_code == 202
    run_latest(wired)
    return {"posting_id": pid, "ids": ids, "analysis_only": str(uuid.UUID(int=0xA005))}


def listing(api: TestClient, pid: str, f: str = "all", h: dict[str, str] = VIEWER) -> Any:
    return api.get(f"{API}/admin/postings/{pid}/applicants?qualification={f}", headers=h)


# ----------------------------------------------------------------------------- the list


def test_only_applicants_are_listed_and_filters_partition_them(
    api: TestClient, cohort: dict[str, Any]
) -> None:
    pid, ids = cohort["posting_id"], cohort["ids"]
    every = listing(api, pid).json()
    assert {r["application_id"] for r in every["applicants"]} == set(ids.values())
    assert cohort["analysis_only"] not in {r["student_id"] for r in every["applicants"]}
    assert every["counts"] == {
        "all": 4,
        "qualified": 1,
        "below_threshold": 1,
        "pending": 1,
        "analysis_failed": 1,
    }
    for name, application_id in ids.items():
        rows = listing(api, pid, name).json()["applicants"]
        assert [r["application_id"] for r in rows] == [application_id], name
        assert rows[0]["qualification"] == name
    qualified = listing(api, pid, "qualified").json()["applicants"][0]
    assert qualified["similarity_score"] >= 0.25
    assert qualified["passed_threshold"] is True
    below = listing(api, pid, "below_threshold").json()["applicants"][0]
    assert below["similarity_score"] < 0.25  # the raw score decides, never the rounded one
    assert below["passed_threshold"] is False
    assert below["outlook"]["kind"] is None  # no prediction below the threshold
    # No model promoted: the indicative readiness score, never a probability.
    assert qualified["outlook_kind"] == "readiness"
    assert qualified["placement_probability"] is None
    assert listing(api, pid, "selected").status_code == 422  # unknown filter
    # The shortlist lists applicants only too.
    ranked = api.get(f"{API}/admin/shortlist?posting_id={pid}", headers=VIEWER).json()
    assert cohort["analysis_only"] not in {r["student_id"] for r in ranked["students"]}
    with get_sessionmaker()() as session:
        assert session.scalar(select(func.count()).select_from(Application)) == 0


def test_roles_and_cross_posting(api: TestClient, cohort: dict[str, Any]) -> None:
    pid, application_id = cohort["posting_id"], cohort["ids"]["qualified"]
    other = company_and_posting(api, "FIXTURE other role")
    assert listing(api, pid, h=EDITOR).status_code == 200
    assert listing(api, pid, h=student(1)).status_code == 403
    assert listing(api, str(uuid.uuid4())).status_code == 404
    # An application is reached only through its own posting.
    for suffix in ("", "/resume", "/resume/file"):
        wrong = api.get(
            f"{API}/admin/postings/{other}/applicants/{application_id}{suffix}",
            headers={**EDITOR, **PURPOSE},
        )
        assert wrong.status_code == 404, suffix
        mine = api.get(
            f"{API}/admin/postings/{pid}/applicants/{application_id}{suffix}",
            headers={**student(1), **PURPOSE},
        )
        assert mine.status_code == 403, suffix
    assert listing(api, other).json()["applicants"] == []


# ----------------------------------------------------------------------------- one applicant


def test_detail_by_role_with_purpose_and_history(
    api: TestClient, cohort: dict[str, Any], wired: dict[str, Any]
) -> None:
    pid, application_id = cohort["posting_id"], cohort["ids"]["below_threshold"]
    url = f"{API}/admin/postings/{pid}/applicants/{application_id}"
    missing = api.get(url, headers=VIEWER)
    assert missing.status_code == 428
    assert missing.json()["code"] == "purpose_required"

    seen = api.get(url, headers={**VIEWER, **PURPOSE}).json()
    assert seen["qualification"] == "below_threshold"
    assert seen["student"]["personal_text"] is False
    assert "items" not in seen["student"]["profile"]  # viewers: academics and skills only
    gate = seen["latest_analysis"]["gate"]
    assert gate["score_100"] < 25
    assert gate["reasons"]["summary"].startswith("Your similarity score is")
    feedback = seen["skill_feedback"]
    assert {r["skill"] for r in feedback["skill_categories"]["missing"]} == {
        "Python",
        "SQL",
        "Docker",
    }
    assert feedback["job_suggestions"]["items"]
    assert seen["outlook"]["placement_probability"] is None
    assert seen["explanation"] is None
    assert [h["analysis_id"] for h in seen["history"]] == [seen["latest_analysis_id"]]

    full = api.get(url, headers={**EDITOR, **PURPOSE}).json()
    assert full["student"]["personal_text"] is True
    assert "items" in full["student"]["profile"]

    # Historical analyses stay readable after a re-analysis.
    h = student(2)
    rid = seen["resume_id"]
    change = {"skills": [{"skill": "Kubernetes", "remove": True}]}
    assert api.patch(f"{API}/resumes/{rid}/profile", json=change, headers=h).status_code == 200
    again = api.post(f"{API}/applications/{application_id}/reanalyse", headers=h)
    assert again.status_code == 202, again.text
    run_latest(wired)
    later = api.get(url, headers={**VIEWER, **PURPOSE}).json()
    assert len(later["history"]) == 2
    assert later["history"][1]["analysis_id"] == seen["latest_analysis_id"]

    log = api.get(f"{API}/admin/audit-log?action=application.view", headers=VIEWER).json()
    assert {r["purpose"] for r in log} == {PURPOSE["X-Purpose"]}
    assert len(log) == 3


def test_failed_and_pending_applicants(api: TestClient, cohort: dict[str, Any]) -> None:
    pid, ids = cohort["posting_id"], cohort["ids"]
    base = f"{API}/admin/postings/{pid}/applicants"
    failed = api.get(f"{base}/{ids['analysis_failed']}", headers={**VIEWER, **PURPOSE}).json()
    assert failed["latest_analysis"]["status"] == "failed"
    assert failed["latest_analysis"]["error"] == "ml_unavailable"
    assert failed["history"][0]["status"] == "failed"
    pending = api.get(f"{base}/{ids['pending']}", headers={**VIEWER, **PURPOSE}).json()
    assert pending["qualification"] == "pending"
    assert pending["latest_analysis"]["status"] == "queued"


# ----------------------------------------------------------------------------- résumés


class EncryptedFixtureStore:
    """Stands in for an encrypting store in tests only: it serves FIXTURE bytes."""

    encrypted_at_rest = True

    def __init__(self, data: bytes) -> None:
        self.data = data

    def save(self, key: str, data: bytes) -> str:
        return f"fixture://{key}"

    def read(self, uri: str) -> bytes:
        return self.data

    def delete(self, uri: str) -> None:
        return None


def test_resume_information_by_role(api: TestClient, cohort: dict[str, Any]) -> None:
    pid, application_id = cohort["posting_id"], cohort["ids"]["qualified"]
    url = f"{API}/admin/postings/{pid}/applicants/{application_id}/resume"
    assert api.get(url, headers=EDITOR).status_code == 428
    viewer = api.get(url, headers={**VIEWER, **PURPOSE}).json()
    assert viewer["resume_text_masked"] is None  # no personal text for viewers
    assert viewer["original_file"]["available"] is False
    editor = api.get(url, headers={**EDITOR, **PURPOSE}).json()
    assert "[NAME]" in editor["resume_text_masked"]  # masked, never the raw text
    assert "ada.fixturova@example.com" not in editor["resume_text_masked"]
    assert editor["original_file"]["available"] is False  # the store is not encrypted
    log = api.get(f"{API}/admin/audit-log?action=application.resume_view", headers=VIEWER)
    assert len(log.json()) == 2
    # Withdrawn consent: nobody reads the résumé.
    withdraw = {**CONSENT, "granted": False}
    assert api.post(f"{API}/me/consents", json=withdraw, headers=student(1)).status_code == 201
    refused = api.get(url, headers={**EDITOR, **PURPOSE})
    assert refused.status_code == 409
    assert refused.json()["code"] == "consent_not_active"


def test_original_download_is_disabled_on_an_unencrypted_store(
    api: TestClient, cohort: dict[str, Any]
) -> None:
    pid, application_id = cohort["posting_id"], cohort["ids"]["qualified"]
    url = f"{API}/admin/postings/{pid}/applicants/{application_id}/resume/file"
    assert api.get(url, headers={**VIEWER, **PURPOSE}).status_code == 403
    assert api.get(url, headers=EDITOR).status_code == 428
    refused = api.get(url, headers={**EDITOR, **PURPOSE})
    assert refused.status_code == 409
    assert refused.json()["code"] == "original_download_disabled"
    assert refused.headers["content-type"].startswith("application/problem+json")
    log = api.get(
        f"{API}/admin/audit-log?action=application.resume_download_refused", headers=VIEWER
    ).json()
    assert [r["purpose"] for r in log] == [PURPOSE["X-Purpose"]]
    assert (
        api.get(f"{API}/admin/audit-log?action=application.resume_download", headers=VIEWER).json()
        == []
    )


def test_original_download_from_an_encrypted_store_is_audited(
    api: TestClient, cohort: dict[str, Any]
) -> None:
    pid, application_id = cohort["posting_id"], cohort["ids"]["qualified"]
    data = b"%PDF-1.7 FIXTURE"
    api.app.dependency_overrides[get_store] = lambda: EncryptedFixtureStore(data)  # type: ignore[attr-defined]
    url = f"{API}/admin/postings/{pid}/applicants/{application_id}/resume/file"
    assert api.get(url, headers={**VIEWER, **PURPOSE}).status_code == 403
    got = api.get(url, headers={**EDITOR, **PURPOSE})
    assert got.status_code == 200
    assert got.content == data
    assert got.headers["content-type"] == "application/pdf"
    assert got.headers["cache-control"] == "no-store"
    assert (
        got.headers["content-disposition"] == f'attachment; filename="resume-{application_id}.pdf"'
    )
    log = api.get(
        f"{API}/admin/audit-log?action=application.resume_download", headers=VIEWER
    ).json()
    assert [r["purpose"] for r in log] == [PURPOSE["X-Purpose"]]


# ----------------------------------------------------------------------------- export


def test_csv_export(api: TestClient, cohort: dict[str, Any]) -> None:
    pid = cohort["posting_id"]
    url = f"{API}/admin/postings/{pid}/applicants?format=csv"
    assert api.get(url, headers=VIEWER).status_code == 428  # an export needs a purpose
    got = api.get(url + "&qualification=qualified", headers={**VIEWER, **PURPOSE})
    assert got.status_code == 200
    assert got.headers["content-type"].startswith("text/csv")
    assert got.headers["cache-control"] == "no-store"
    rows = list(csv.DictReader(io.StringIO(got.text)))
    assert list(rows[0]) == CSV_FIELDS  # only these columns: no résumé text, no profile
    assert [r["application_id"] for r in rows] == [cohort["ids"]["qualified"]]
    assert "[NAME]" not in got.text
    assert "fixturova" not in got.text.lower()
    everyone = api.get(url, headers={**VIEWER, **PURPOSE}).text
    assert len(list(csv.DictReader(io.StringIO(everyone)))) == 4
    assert api.get(url, headers={**student(1), **PURPOSE}).status_code == 403
    log = api.get(f"{API}/admin/audit-log?action=applicants.export", headers=VIEWER).json()
    assert len(log) == 2


# ----------------------------------------------------------------------------- drill-down


def test_student_drill_down_needs_an_actual_application(
    api: TestClient, cohort: dict[str, Any]
) -> None:
    """GET /admin/students/{id}: only students with a student_applications row. A résumé upload
    or a plain analysis is not an application."""
    resume_only = student(6)
    ready_with(api, resume_only, unrelated_pdf())  # consent, résumé, confirmed profile; no apply

    def drill(student_id: str, headers: dict[str, str]) -> Any:
        return api.get(f"{API}/admin/students/{student_id}", headers=headers)

    applicant = str(uuid.UUID(int=0xA001))
    for role in (VIEWER, EDITOR):
        seen = drill(applicant, {**role, **PURPOSE})
        assert seen.status_code == 200, seen.text
        assert seen.json()["personal_text"] is (role is EDITOR)  # role rules unchanged
        assert seen.json()["analyses"]
    for nobody in (cohort["analysis_only"], resume_only["X-Dev-Student-Id"], str(uuid.uuid4())):
        refused = drill(nobody, {**EDITOR, **PURPOSE})
        assert refused.status_code == 404, nobody
        assert refused.json()["code"] == "student_not_found"
    # Purpose first, as before; students and anonymous callers stay out.
    assert drill(applicant, EDITOR).status_code == 428
    assert drill(applicant, {**student(1), **PURPOSE}).status_code == 403
    assert drill(applicant, {"X-Dev-Student-Id": "", **PURPOSE}).status_code == 401
    # Audited with the purpose, only for the views that were served.
    log = api.get(f"{API}/admin/audit-log?action=student.view", headers=VIEWER).json()
    assert [r["purpose"] for r in log] == [PURPOSE["X-Purpose"]] * 2
    assert {r["entity_id"] for r in log} == {applicant}
