# ruff: noqa: F811  (pytest fixtures imported from other test modules)
"""Student applications, publishing and failed-analysis persistence against live postgres and
redis (make test-integration). FIXTURE data only. `applications` (verified outcomes) must stay
untouched by everything here (CLAUDE.md rule 12)."""

import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.models import Analysis, Application, JobPosting, StudentApplication
from app.db.session import get_sessionmaker
from app.services import analyses
from app.services.ml_client import MlServiceError
from tests.conftest import requires_services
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
    OTHER,
    UNRELATED_DESCRIPTION,
    UNRELATED_SKILLS,
    company_and_posting,
    student_ready,
    wired,  # noqa: F401 - fixture
)

pytestmark = [pytest.mark.integration, requires_services]


def count(model: Any) -> int:
    with get_sessionmaker()() as session:
        return int(session.scalar(select(func.count()).select_from(model)) or 0)


def apply(api: TestClient, pid: str, headers: dict[str, str] | None = None) -> Any:
    return api.post(f"{API}/applications", json={"posting_id": pid}, headers=headers or {})


def run_latest(wired: dict[str, Any]) -> None:
    analyses.run_analysis_job(str(wired["analysis"].job_ids[-1]))  # the predict-queue worker


def detail(api: TestClient, application_id: str) -> dict[str, Any]:
    response = api.get(f"{API}/applications/{application_id}")
    assert response.status_code == 200, response.text
    out: dict[str, Any] = response.json()
    return out


# ----------------------------------------------------------------------------- applying


def test_apply_creates_one_application_and_its_analysis(
    api: TestClient, wired: dict[str, Any]
) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    rid = student_ready(api)
    created = apply(api, pid)
    assert created.status_code == 201, created.text
    body = created.json()
    app_id = body["application_id"]
    assert created.headers["Location"] == f"/api/v1/applications/{app_id}"
    assert body["status"] == "submitted"
    assert body["resume_id"] == rid
    assert body["threshold"] == 0.25
    assert body["qualification"] == "pending"
    assert body["analysis_url"] == f"/api/v1/analyses/{body['latest_analysis_id']}"
    with get_sessionmaker()() as session:
        row = session.get(Analysis, uuid.UUID(body["latest_analysis_id"]))
        assert row is not None
        assert str(row.application_id) == app_id
        assert row.threshold_policy == "fixed_0.25"
    # The same posting again: refused, and nothing new is stored.
    again = apply(api, pid)
    assert again.status_code == 409
    assert again.json()["code"] == "already_applied"
    assert again.json()["application_id"] == app_id
    assert count(StudentApplication) == 1
    assert count(Analysis) == 1
    assert count(Application) == 0  # verified outcomes are never written by applying
    log = api.get(f"{API}/admin/audit-log?entity=student_application", headers=VIEWER).json()
    assert [r["action"] for r in log] == ["application.create"]


def test_an_analysis_alone_never_creates_an_application(
    api: TestClient, wired: dict[str, Any]
) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    rid = student_ready(api)
    plain = api.post(f"{API}/analyses", json={"resume_id": rid, "posting_id": pid})
    assert plain.status_code == 202
    assert count(StudentApplication) == 0
    assert api.get(f"{API}/applications").json() == []
    # Applying afterwards links that analysis instead of repeating it.
    body = apply(api, pid).json()
    assert body["latest_analysis_id"] == plain.json()["analysis_id"]
    assert count(Analysis) == 1


def test_only_published_postings_can_be_applied_to(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    student_ready(api)
    pid = company_and_posting(api)
    assert api.post(f"{API}/postings/{pid}/unpublish", headers=EDITOR).status_code == 200
    hidden = apply(api, pid)
    assert hidden.status_code == 404  # an unpublished posting is not revealed
    assert hidden.json()["code"] == "posting_not_found"
    assert api.delete(f"{API}/postings/{pid}", headers=EDITOR).status_code == 204
    assert apply(api, pid).status_code == 404  # archived
    assert apply(api, str(uuid.uuid4())).status_code == 404
    assert count(StudentApplication) == 0


def test_applying_is_all_or_nothing(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    rid = student_ready(api)
    # A newer résumé that is parsed but not confirmed: applying uses the latest one.
    from app.services import parsing_job
    from tests.test_resumes_api import fixture_bytes

    up = api.post(
        f"{API}/resumes",
        files={"file": ("cv.pdf", fixture_bytes("FIXTURE_resume_two_column.pdf"))},
    )
    assert up.status_code == 202, up.text
    parsing_job.run_parse_job(up.json()["job_id"])
    refused = apply(api, pid)  # the latest résumé is parsed but not confirmed
    assert refused.status_code == 409
    assert refused.json()["code"] == "profile_not_confirmed"
    assert count(StudentApplication) == 0  # no application without its analysis
    assert count(Analysis) == 0
    assert rid != up.json()["resume_id"]


def test_consent_and_role_are_required(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    assert apply(api, pid).json()["code"] == "consent_required"
    assert apply(api, pid, EDITOR).status_code == 403
    assert api.get(f"{API}/applications", headers=VIEWER).status_code == 403


# ----------------------------------------------------------------------------- lifecycle


def test_below_and_above_the_threshold(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    student_ready(api)
    below = apply(
        api,
        company_and_posting(
            api, "FIXTURE platform role", skills=UNRELATED_SKILLS, description=UNRELATED_DESCRIPTION
        ),
    ).json()
    run_latest(wired)
    above = apply(api, company_and_posting(api, "FIXTURE backend role")).json()
    run_latest(wired)

    low = detail(api, below["application_id"])
    assert low["qualification"] == "below_threshold"
    assert low["latest"]["similarity"]["passed"] is False
    assert low["latest"]["outlook"]["status"] == "skipped_below_threshold"
    assert low["latest"]["outlook"]["kind"] is None  # no prediction below the threshold
    gate = low["analysis"]["stages"]["gate"]["payload"]
    assert gate["reasons"]["summary"].startswith("Your similarity score is")
    rec = low["analysis"]["stages"]["recommend"]["payload"]
    assert rec["skill_categories"]["counts"]["missing"] == 3  # the full step 3 feedback
    assert rec["job_suggestions"]["items"]

    high = detail(api, above["application_id"])
    assert high["qualification"] == "qualified"
    assert high["latest"]["similarity"]["score"] >= 0.25
    # No model promoted: the indicative readiness score, never a probability.
    assert high["latest"]["outlook"]["kind"] == "readiness"
    predict = high["analysis"]["stages"]["predict"]["payload"]
    assert predict["kind"] == "readiness"
    assert "probability" not in predict or predict["probability"] is None

    listed = api.get(f"{API}/applications").json()
    assert {a["application_id"] for a in listed} == {
        below["application_id"],
        above["application_id"],
    }


def test_reanalysis_adds_a_record_and_keeps_the_history(
    api: TestClient, wired: dict[str, Any]
) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    rid = student_ready(api)
    first = apply(api, pid).json()
    run_latest(wired)
    app_id, first_id = first["application_id"], first["latest_analysis_id"]
    with get_sessionmaker()() as session:
        row = session.get(Analysis, uuid.UUID(first_id))
        assert row is not None
        before = (row.status, row.stages, row.finished_at)

    unchanged = api.post(f"{API}/applications/{app_id}/reanalyse")
    assert unchanged.status_code == 409
    assert unchanged.json()["code"] == "analysis_unchanged"
    assert unchanged.json()["analysis_id"] == first_id

    # The student changes the confirmed profile: a new résumé version, so a new analysis.
    change = {"skills": [{"skill": "React", "remove": True}]}
    assert api.patch(f"{API}/resumes/{rid}/profile", json=change).status_code == 200
    again = api.post(f"{API}/applications/{app_id}/reanalyse")
    assert again.status_code == 202, again.text
    second_id = again.json()["latest_analysis_id"]
    assert second_id != first_id
    run_latest(wired)

    out = detail(api, app_id)
    assert out["latest_analysis_id"] == second_id
    assert [h["analysis_id"] for h in out["history"]] == [second_id, first_id]  # newest first
    assert all(h["threshold_policy"] == "fixed_0.25" for h in out["history"])
    with get_sessionmaker()() as session:
        kept = session.get(Analysis, uuid.UUID(first_id))
        assert kept is not None
        assert (kept.status, kept.stages, kept.finished_at) == before  # never rewritten
    assert count(StudentApplication) == 1


def test_failed_analyses_are_kept_and_a_retry_adds_a_record(
    api: TestClient, wired: dict[str, Any], ml: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    student_ready(api)
    first = apply(api, pid).json()
    app_id, failed_id = first["application_id"], first["latest_analysis_id"]

    class Down:
        def match(self, *_: Any, **__: Any) -> Any:
            raise MlServiceError("ml_unavailable")

        def __getattr__(self, name: str) -> Any:
            return getattr(ml, name)

    monkeypatch.setattr(analyses, "get_ml_client", lambda: Down())
    with pytest.raises(MlServiceError):
        run_latest(wired)  # no RQ job around it: the last attempt, so the analysis fails
    out = detail(api, app_id)
    assert out["qualification"] == "analysis_failed"
    assert out["latest"]["status"] == "failed"
    assert out["latest"]["error"] == "ml_unavailable"  # a short code, no trace or message
    assert "Traceback" not in str(out)

    monkeypatch.setattr(analyses, "get_ml_client", lambda: ml)
    retry = api.post(f"{API}/applications/{app_id}/reanalyse")  # same inputs, after a failure
    assert retry.status_code == 202, retry.text
    retry_id = retry.json()["latest_analysis_id"]
    assert retry_id != failed_id
    run_latest(wired)
    out = detail(api, app_id)
    assert out["qualification"] == "qualified"
    assert [(h["analysis_id"], h["status"]) for h in out["history"]] == [
        (retry_id, "ready"),
        (failed_id, "failed"),  # the failed attempt is kept
    ]
    assert count(Analysis) == 2  # nothing was deleted (migration 0013)


def test_students_see_only_their_own_applications(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    student_ready(api)
    app_id = apply(api, pid).json()["application_id"]
    assert api.get(f"{API}/applications/{app_id}", headers=OTHER).status_code == 404
    assert api.post(f"{API}/applications/{app_id}/reanalyse", headers=OTHER).status_code in (
        404,
        409,  # OTHER has no consent: refused before the application is even looked up
    )
    assert api.get(f"{API}/applications", headers=OTHER).json() == []
    assert api.get(f"{API}/applications/{uuid.uuid4()}").status_code == 404
    export = api.get(f"{API}/me/export").json()
    assert [a["application_id"] for a in export["applications"]] == [app_id]
    assert export["analyses"][0]["application_id"] == app_id


def test_reanalysis_needs_the_posting_to_be_open(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    student_ready(api)
    app_id = apply(api, pid).json()["application_id"]
    assert api.post(f"{API}/postings/{pid}/unpublish", headers=EDITOR).status_code == 200
    refused = api.post(f"{API}/applications/{app_id}/reanalyse")
    assert refused.status_code == 409
    assert refused.json()["code"] == "posting_not_open"
    assert detail(api, app_id)["status"] == "submitted"  # unpublishing keeps the application


# ----------------------------------------------------------------------------- publishing


def test_new_postings_start_unpublished_and_edits_keep_the_state(api: TestClient) -> None:
    from tests.test_postings_api import POSTING

    import_fixture_taxonomy(api)
    body = {k: v for k, v in POSTING.items() if k != "visible_to_students"}
    created = api.post(f"{API}/postings", json=body, headers=EDITOR)
    assert created.status_code == 201
    pid = created.json()["posting_id"]
    assert created.json()["visible_to_students"] is False
    assert api.get(f"{API}/postings/{pid}").status_code == 404  # students cannot see it
    assert api.get(f"{API}/postings").json() == []

    # Only admin editors publish; the current version changes in place, no new version.
    assert api.post(f"{API}/postings/{pid}/publish", headers=VIEWER).status_code == 403
    assert api.post(f"{API}/postings/{pid}/publish").status_code == 403  # a student
    published = api.post(f"{API}/postings/{pid}/publish", headers=EDITOR)
    assert published.status_code == 200
    assert published.json()["visible_to_students"] is True
    assert published.json()["version"] == 1
    assert api.get(f"{API}/postings/{pid}").status_code == 200

    # An edit that does not mention visibility keeps it: published stays published...
    edit = {**body, "title": "FIXTURE edited", "base_version": 1}
    assert (
        api.put(f"{API}/postings/{pid}", json=edit, headers=EDITOR).json()["visible_to_students"]
        is True
    )
    # ...and unpublished stays unpublished.
    assert api.post(f"{API}/postings/{pid}/unpublish", headers=EDITOR).status_code == 200
    edit = {**body, "title": "FIXTURE edited again", "base_version": 2}
    assert (
        api.put(f"{API}/postings/{pid}", json=edit, headers=EDITOR).json()["visible_to_students"]
        is False
    )

    assert api.delete(f"{API}/postings/{pid}", headers=EDITOR).status_code == 204
    archived = api.post(f"{API}/postings/{pid}/publish", headers=EDITOR)
    assert archived.status_code == 409
    assert archived.json()["code"] == "posting_archived"
    with get_sessionmaker()() as session:
        versions = session.scalar(
            select(func.count()).where(JobPosting.posting_id == uuid.UUID(pid))
        )
    assert versions == 3  # create and two edits; publishing never adds a version
    log = api.get(f"{API}/admin/audit-log?entity=posting", headers=VIEWER).json()
    actions = [r["action"] for r in log]
    assert actions.count("posting.publish") == 1
    assert actions.count("posting.unpublish") == 1
