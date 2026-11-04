"""POST /admin/feedback/import and GET /admin/feedback/analytics against live postgres
(make test-integration). FIXTURE data only."""

import json
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db.models import AuditLog, FeedbackEntry, FeedbackImport
from app.db.session import get_sessionmaker
from tests.conftest import requires_services
from tests.test_postings_api import (
    EDITOR,
    FIXTURES,
    VIEWER,
    api,  # noqa: F401 - fixture
    match_queue,  # noqa: F401 - fixture
    ml,  # noqa: F401 - fixture
    ml_app,  # noqa: F401 - fixture
)
from tests.test_resumes_api import API

pytestmark = [pytest.mark.integration, requires_services]


def upload(api: TestClient, data: bytes, headers: dict[str, str]) -> object:  # noqa: F811
    files = {"file": ("FIXTURE_feedback.csv", data, "text/csv")}
    return api.post(f"{API}/admin/feedback/import", files=files, headers=headers)


def companies(api: TestClient, *names: str) -> None:  # noqa: F811
    """The FIXTURE companies feedback is checked against (drive_or_company must be stored)."""
    for name in names or ("FIXTURE Corp", "FIXTURE Labs"):
        created = api.post(f"{API}/companies", json={"name": name}, headers=EDITOR)
        assert created.status_code == 201, created.text


def test_feedback_import_and_heatmap(api: TestClient) -> None:  # noqa: F811
    empty = api.get(f"{API}/admin/feedback/analytics", headers=VIEWER).json()
    assert empty == {
        "status": "empty",
        "message": "no feedback imported",
        "groups": [],
        "data_provenance": "real",
    }

    companies(api)
    data = (FIXTURES / "FIXTURE_feedback.csv").read_bytes()
    assert upload(api, data, VIEWER).status_code == 403  # type: ignore[attr-defined]
    response = upload(api, data, EDITOR)
    assert response.status_code == 200, response.text  # type: ignore[attr-defined]
    summary = response.json()  # type: ignore[attr-defined]
    assert summary["rows_total"] == 6
    assert summary["rows_imported"] == 4
    assert summary["rows_dropped_no_consent"] == 2

    out = api.get(f"{API}/admin/feedback/analytics", headers=VIEWER).json()
    assert out["status"] == "ready"
    assert out["n_feedback"] == 4
    groups = {g["drive_or_company"]: g for g in out["groups"]}
    assert groups["FIXTURE Corp"]["n_feedback"] == 2  # the no-consent row is gone
    assert groups["FIXTURE Corp"]["cells"]["hr_round"]["positive"] == 1
    assert groups["FIXTURE Corp"]["cells"]["salary"]["positive"] == 1
    text = json.dumps(out)
    for identifier in ("FIX-00", "Ada Fixturova", "Bo Fixture", "fixture.student@example.com"):
        assert identifier not in text
    assert "friendly" not in text  # no feedback text is returned
    assert "samples" not in out
    # Flat heat-map rows: drive or company, aspect, sentiment, count.
    cell = {(r["drive_or_company"], r["aspect"], r["sentiment"]): r["count"] for r in out["rows"]}
    assert cell[("FIXTURE Corp", "hr_round", "positive")] == 1
    assert set(out["rows"][0]) == {"drive_or_company", "aspect", "sentiment", "count"}
    # Admin editors get exactly the same counts-only answer: no text, no identifier.
    edited = api.get(f"{API}/admin/feedback/analytics", headers=EDITOR).json()
    assert edited == out
    for identifier in ("FIX-00", "Ada Fixturova", "Bo Fixture", "fixture.student@example.com"):
        assert identifier not in json.dumps(edited)
    with get_sessionmaker()() as session:
        logged = session.scalars(select(AuditLog).where(AuditLog.action == "feedback.import")).all()
        assert len(logged) == 1
        assert logged[0].entity_id == summary["import_id"]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/admin/feedback/analytics"),
        ("get", "/admin/feedback/aspects"),
        ("put", "/admin/feedback/aspects"),
        ("post", "/admin/feedback/import"),
    ],
)
def test_students_and_unauthenticated_callers_are_refused(
    api: TestClient,  # noqa: F811
    method: str,
    path: str,
) -> None:
    student = {"X-Dev-Student-Id": str(uuid.uuid4())}
    kwargs: dict[str, Any] = {}
    if method == "put":
        kwargs["json"] = {"aspects": {"overall": []}, "fallback_aspect": "overall"}
    if method == "post":
        kwargs["files"] = {"file": ("f.csv", b"drive_or_company,text,date,consent\n", "text/csv")}
    call = getattr(api, method)
    # The api fixture signs in as a student by default; an empty header set overrides that.
    anonymous = call(f"{API}{path}", headers={"X-Dev-Student-Id": ""}, **kwargs)
    assert anonymous.status_code == 401
    assert call(f"{API}{path}", headers=student, **kwargs).status_code == 403


def test_aspects_are_configured_by_editors_audited_and_reanalysed(
    api: TestClient,  # noqa: F811
) -> None:
    defaults = api.get(f"{API}/admin/feedback/aspects", headers=VIEWER).json()
    assert len(defaults["aspects"]) == 10
    assert defaults["source"] == "configs/feedback.json"
    companies(api)
    upload(api, (FIXTURES / "FIXTURE_feedback.csv").read_bytes(), EDITOR)

    chosen: dict[str, list[str]] = {"venue": ["venue", "crowded"], "pay": ["salary"], "overall": []}
    body = {"aspects": chosen, "fallback_aspect": "overall"}
    assert api.put(f"{API}/admin/feedback/aspects", json=body, headers=VIEWER).status_code == 403
    sensitive = {**body, "aspects": {**chosen, "gender": ["gender"]}}
    refused = api.put(f"{API}/admin/feedback/aspects", json=sensitive, headers=EDITOR)
    assert refused.status_code == 422
    assert refused.json()["code"] == "invalid_feedback_aspects"
    assert "sensitive attribute" in refused.json()["detail"]
    eleven = {"aspects": {f"a{i}x": [f"w{i}"] for i in range(11)}, "fallback_aspect": "a0x"}
    assert api.put(f"{API}/admin/feedback/aspects", json=eleven, headers=EDITOR).status_code == 422

    saved = api.put(f"{API}/admin/feedback/aspects", json=body, headers=EDITOR)
    assert saved.status_code == 200, saved.text
    out = saved.json()
    assert out["version"] == 1
    assert out["reanalysed"] == 4
    assert out["method"].endswith("+aspects-1")
    assert api.get(f"{API}/admin/feedback/aspects", headers=VIEWER).json()["source"] == (
        "saved configuration 1"
    )

    heat = api.get(f"{API}/admin/feedback/analytics", headers=VIEWER).json()
    assert heat["aspects"] == ["venue", "pay", "overall"]
    assert heat["method"] == out["method"]
    groups = {g["drive_or_company"]: g["cells"] for g in heat["groups"]}
    assert groups["FIXTURE Labs"]["venue"]["negative"] == 1  # "The venue was crowded."
    assert groups["FIXTURE Corp"]["pay"]["positive"] == 1  # "Salary was good"
    assert "hr_round" not in groups["FIXTURE Corp"]

    with get_sessionmaker()() as session:
        logged = session.scalars(
            select(AuditLog).where(AuditLog.action == "feedback.aspects_update")
        ).all()
        assert [(a.actor_role, a.entity_id) for a in logged] == [("admin_editor", "1")]
        assert logged[0].detail["aspects"] == ["venue", "pay", "overall"]


def test_bad_feedback_file(api: TestClient) -> None:  # noqa: F811
    bad = upload(api, b"drive_or_company,text\nX,Y\n", EDITOR)
    assert bad.status_code == 422  # type: ignore[attr-defined]
    assert bad.json()["code"] == "invalid_feedback_file"  # type: ignore[attr-defined]


def test_personal_names_in_drive_or_company_never_reach_analytics(
    api: TestClient,  # noqa: F811
) -> None:
    companies(api, "FIXTURE Corp")
    data = (
        b"drive_or_company,text,date,consent\n"
        b"fixture corp,The HR round was friendly.,2026-09-01,yes\n"
        b"Ada Fixturova,The HR round was friendly.,2026-09-01,yes\n"
    )
    summary = upload(api, data, EDITOR).json()  # type: ignore[attr-defined]
    assert summary["rows_imported"] == 1
    assert summary["rows_dropped_unknown_company"] == 1
    assert "Ada Fixturova" not in json.dumps(summary)
    # An entry stored before names were checked: counted, never named.
    with get_sessionmaker()() as session:
        batch = session.scalars(select(FeedbackImport)).one()
        session.add(
            FeedbackEntry(
                import_id=batch.id,
                drive_or_company="Bo Fixture",
                text_masked="FIXTURE legacy",
                aspects=[{"aspect": "overall", "sentiment": "neutral"}],
                method_version="FIXTURE",
            )
        )
        session.commit()
        stored = {e.drive_or_company for e in session.scalars(select(FeedbackEntry))}
        assert "Ada Fixturova" not in stored
    out = api.get(f"{API}/admin/feedback/analytics", headers=VIEWER).json()
    assert [g["drive_or_company"] for g in out["groups"]] == ["FIXTURE Corp"]  # stored name
    assert out["n_feedback_unmatched_company"] == 1
    text = json.dumps(out)
    assert "Bo Fixture" not in text
    assert "Ada Fixturova" not in text
