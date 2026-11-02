"""POST /admin/feedback/import and GET /admin/feedback/analytics against live postgres
(make test-integration). FIXTURE data only."""

import json

import pytest
from fastapi.testclient import TestClient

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


def test_feedback_import_and_heatmap(api: TestClient) -> None:  # noqa: F811
    empty = api.get(f"{API}/admin/feedback/analytics", headers=VIEWER).json()
    assert empty == {
        "status": "empty",
        "message": "no feedback imported",
        "groups": [],
        "data_provenance": "real",
    }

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
    assert "friendly" not in text  # no feedback text is returned to an admin viewer
    assert out["samples"] is None
    # Admin editors also get a few consented comments: masked, never an identifier.
    edited = api.get(f"{API}/admin/feedback/analytics", headers=EDITOR).json()
    samples = json.dumps(edited["samples"])
    assert "friendly" in samples
    for identifier in ("FIX-00", "Ada Fixturova", "Bo Fixture", "fixture.student@example.com"):
        assert identifier not in samples
    student = api.get(f"{API}/admin/feedback/analytics")
    assert student.status_code == 403


def test_bad_feedback_file(api: TestClient) -> None:  # noqa: F811
    bad = upload(api, b"drive_or_company,text\nX,Y\n", EDITOR)
    assert bad.status_code == 422  # type: ignore[attr-defined]
    assert bad.json()["code"] == "invalid_feedback_file"  # type: ignore[attr-defined]
