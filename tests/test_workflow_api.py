# ruff: noqa: F811  (pytest fixtures imported from other test modules)
"""The analysis workflow and the governance routes against live postgres and redis
(make test-integration). FIXTURE data only. The provenance guard is on for every request
(tests/test_postings_api.py::api), so each response here also passes it."""

import hashlib
import json
import math
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.deps import (
    get_analysis_queue,
    get_explain_queue,
    get_realcheck_queue,
    get_recommend_queue,
)
from app.core.config import Settings, get_settings
from app.db.models import Analysis
from app.db.session import get_sessionmaker
from app.services import analyses, explanations, prediction_job, realcheck
from app.services.predictions import SCOPE_NOTE
from tests.conftest import requires_services
from tests.test_postings_api import (
    EDITOR,
    FIXTURES,
    VIEWER,
    api,  # noqa: F401 - fixture
    import_fixture_taxonomy,
    match_queue,  # noqa: F401 - fixture
    ml,  # noqa: F401 - fixture
    ml_app,  # noqa: F401 - fixture
)
from tests.test_predictions_api import EDITOR2, RecordingExplainQueue, promote_serving_cell
from tests.test_resumes_api import API, STUDENT

pytestmark = [pytest.mark.integration, requires_services]

OTHER = {"X-Dev-Student-Id": str(uuid.uuid4())}
DESCRIPTION = (FIXTURES / "FIXTURE_resume.txt").exists() and (
    "FIXTURE Backend Engineer\nRequirements:\nMust have strong Python and SQL.\n"
    "Experience with Docker is a plus.\n"
)


CONSENT = {
    "granted": True,
    "policy_version": Settings.model_fields["consent_policy_version"].default,
}
# The FIXTURE résumé shows Python, SQL and React: this posting scores above the fixed 0.25.
MATCHING_SKILLS = [
    {"skill": "Python", "requirement_type": "mandatory", "weight": 1.0},
    {"skill": "SQL", "requirement_type": "mandatory", "weight": 1.0},
    {"skill": "Docker", "requirement_type": "preferred", "weight": 0.5},
]
# ...and this one, asking for none of them, scores below it.
UNRELATED_SKILLS = [
    {"skill": s, "requirement_type": "mandatory", "weight": 1.0}
    for s in ("Kubernetes", "TensorFlow", ".NET")
]
UNRELATED_DESCRIPTION = (
    "FIXTURE Platform Engineer\nRequirements:\nKubernetes clusters, TensorFlow models and .NET "
    "services.\n"
)


class Recording:
    def __init__(self) -> None:
        self.job_ids: list[uuid.UUID] = []

    def enqueue_analysis(self, job_id: uuid.UUID) -> None:
        self.job_ids.append(job_id)

    enqueue_recommendation = enqueue_analysis
    enqueue_embedding = enqueue_analysis
    enqueue_realcheck = enqueue_analysis


@pytest.fixture
def wired(api: TestClient, ml: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Recording queues for the API and the analysis job; the in-process ml-service."""
    queues = {name: Recording() for name in ("analysis", "recommend", "embedding", "realcheck")}
    explain = RecordingExplainQueue()
    overrides = api.app.dependency_overrides  # type: ignore[attr-defined]
    overrides[get_analysis_queue] = lambda: queues["analysis"]
    overrides[get_recommend_queue] = lambda: queues["recommend"]
    overrides[get_explain_queue] = lambda: explain
    overrides[get_realcheck_queue] = lambda: queues["realcheck"]
    monkeypatch.setattr(analyses, "get_ml_client", lambda: ml)
    monkeypatch.setattr(analyses, "get_embedding_queue", lambda: queues["embedding"])
    monkeypatch.setattr(analyses, "get_recommend_queue", lambda: queues["recommend"])
    monkeypatch.setattr(explanations, "get_ml_client", lambda: ml)
    monkeypatch.setattr(realcheck, "get_ml_client", lambda: ml)
    return {**queues, "explain": explain}


def company_and_posting(
    api: TestClient,
    title: str = "FIXTURE role",
    *,
    skills: list[dict[str, Any]] | None = None,
    description: str | None = None,
) -> str:
    company = api.post(
        f"{API}/companies", json={"name": "FIXTURE Corp", "sector": "FIXTURE"}, headers=EDITOR
    )
    assert company.status_code in (201, 409), company.text
    body = {
        "company": "FIXTURE Corp",
        "title": title,
        "description": description if description is not None else DESCRIPTION,
        "skills": skills if skills is not None else MATCHING_SKILLS,
        "visible_to_students": True,
    }
    created = api.post(f"{API}/postings", json=body, headers=EDITOR)
    assert created.status_code == 201, created.text
    return str(created.json()["posting_id"])


def student_ready(api: TestClient, headers: dict[str, str] | None = None) -> str:
    """Consent, upload the FIXTURE PDF, parse it, confirm every item and skill."""
    from app.services import parsing_job

    h = headers or {}
    assert api.post(f"{API}/me/consents", json=CONSENT, headers=h).status_code == 201
    data = (FIXTURES / "FIXTURE_resume_text.pdf").read_bytes()
    up = api.post(f"{API}/resumes", files={"file": ("FIXTURE_resume_text.pdf", data)}, headers=h)
    assert up.status_code == 202, up.text
    parsing_job.run_parse_job(up.json()["job_id"])
    rid = str(up.json()["resume_id"])
    confirm_all(api, rid, h)
    return rid


def confirm_all(api: TestClient, rid: str, h: dict[str, str]) -> None:
    profile = api.get(f"{API}/resumes/{rid}/profile", headers=h).json()
    body = {
        "items": [{"id": i["id"], "fields": {}} for i in profile["items"]],
        "skills": [{"skill": s["skill"]} for s in profile["skills"]],
    }
    assert api.patch(f"{API}/resumes/{rid}/profile", json=body, headers=h).status_code == 200


def run_analysis(api: TestClient, wired: dict[str, Any], rid: str, pid: str) -> dict[str, Any]:
    created = api.post(f"{API}/analyses", json={"resume_id": rid, "posting_id": pid})
    assert created.status_code == 202, created.text
    assert created.headers["Location"] == f"/api/v1/analyses/{created.json()['analysis_id']}"
    analyses.run_analysis_job(str(wired["analysis"].job_ids[-1]))  # the predict-queue worker
    body: dict[str, Any] = api.get(f"{API}/analyses/{created.json()['analysis_id']}").json()
    return body


def test_workflow_below_the_threshold(api: TestClient, wired: dict[str, Any]) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api, skills=UNRELATED_SKILLS, description=UNRELATED_DESCRIPTION)
    rid = student_ready(api)
    b = run_analysis(api, wired, rid, pid)
    assert b["status"] == "ready"
    stages = b["stages"]
    assert stages["profile"]["status"] == "ready"
    match = stages["match"]["payload"]
    assert {"coverage", "lexical", "semantic", "score", "matched_skills", "missing_skills"} <= set(
        match
    )
    assert match["weights_status"] == "unvalidated"
    gate = stages["gate"]["payload"]
    assert gate["passed"] is False
    assert gate["score"] < 0.25  # decided on the raw score
    assert gate["score_100"] == math.floor(100 * gate["score"])
    assert gate["threshold"] == 0.25
    assert gate["threshold_policy"] == b["threshold_policy"] == "fixed_0.25"
    assert gate["message"].startswith("Not a close match for this role yet")
    assert stages["predict"]["status"] == "skipped_below_threshold"
    assert stages["explain"]["status"] == "skipped_below_threshold"
    assert stages["recommend"]["status"] == "below_threshold"
    rec = stages["recommend"]["payload"]
    assert rec["method"] == ["posting_gap"]  # Method 1 only
    # Why the score is low, stored with the analysis, from the stored numbers only.
    why = gate["reasons"]
    assert why["summary"].startswith(f"Your similarity score is {gate['score_100']} out of 100")
    assert why["points_short"] == 25 - gate["score_100"]
    assert why["basis"] == f"the stored similarity result {match['match_id']}"
    assert sum(s["contribution"] for s in why["signals"] if s["available"]) == pytest.approx(
        gate["score"], abs=1e-5
    )
    not_found = next(r for r in why["reasons"] if r["code"] == "mandatory_skills_not_found")
    assert set(not_found["skills"]) == {"Kubernetes", "TensorFlow", ".NET"}
    # The FIXTURE résumé shows none of this posting's skills: all missing, each with a
    # job-specific suggestion naming this posting's skill, and nothing else.
    missing = {r["skill"] for r in rec["skill_categories"]["missing"]}
    assert missing == {"Kubernetes", "TensorFlow", ".NET"}
    assert rec["skill_categories"]["counts"] == {"matched": 0, "weak": 0, "missing": 3}
    items = rec["job_suggestions"]["items"]
    assert {i["skill"] for i in items} == {"Kubernetes", "TensorFlow", ".NET"}
    assert all(i["code"] == "add_or_learn" for i in items)
    assert all(i["text"].startswith("FIXTURE role lists ") for i in items)
    assert b["below_threshold"] is True
    assert b["message"] == gate["message"]
    assert wired["embedding"].job_ids == []  # no prediction was started


def test_workflow_above_the_threshold_readiness_and_rules(
    api: TestClient, wired: dict[str, Any]
) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    profile_first = api.post(
        f"{API}/analyses", json={"resume_id": str(uuid.uuid4()), "posting_id": pid}
    )
    assert profile_first.json()["code"] == "consent_required"  # no consent yet
    rid = student_ready(api)
    b = run_analysis(api, wired, rid, pid)
    assert b["stages"]["gate"]["payload"]["passed"] is True
    assert b["stages"]["gate"]["payload"]["score"] >= 0.25
    predict = b["stages"]["predict"]
    assert predict["status"] == "ready"
    assert predict["payload"]["kind"] == "readiness"  # no model promoted: indicative score
    assert b["stages"]["explain"]["status"] == "not_available"
    assert b["stages"]["recommend"]["status"] == "ready"

    # Idempotent: the same résumé version and posting version give the stored analysis.
    again = api.post(f"{API}/analyses", json={"resume_id": rid, "posting_id": pid})
    assert again.status_code == 200
    assert again.json()["analysis_id"] == b["analysis_id"]
    assert len(wired["analysis"].job_ids) == 1
    # Another student cannot see it.
    assert api.get(f"{API}/analyses/{b['analysis_id']}", headers=OTHER).status_code == 404
    # An unconfirmed profile is refused.
    profile = api.get(f"{API}/resumes/{rid}/profile").json()
    first = profile["skills"][0]["skill"]
    api.patch(f"{API}/resumes/{rid}/profile", json={"skills": [{"skill": first, "remove": True}]})
    api.patch(
        f"{API}/resumes/{rid}/profile", json={"skills": [{"skill": first}]}
    )  # re-added, confirmed
    from app.db.models import ResumeSkill
    from app.db.session import get_sessionmaker

    with get_sessionmaker()() as session:
        for row in session.query(ResumeSkill).filter(ResumeSkill.resume_id == uuid.UUID(rid)):
            row.confirmed_by_student = False
        session.commit()
    refused = api.post(f"{API}/analyses", json={"resume_id": rid, "posting_id": pid})
    assert refused.status_code == 409
    assert refused.json()["title"] == "confirm your profile first"
    # Admins do not run analyses.
    assert (
        api.post(
            f"{API}/analyses", json={"resume_id": rid, "posting_id": pid}, headers=EDITOR
        ).status_code
        == 403
    )


def test_workflow_with_the_serving_model(
    api: TestClient,
    ml: Any,
    wired: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serving cell promoted (TINY FIXTURE, synthetic): S4 pending on the embeddings queue, then
    ready with the scope note (FIXTURE Corp is not the company the model was trained for); S5
    available, started on demand, then ready."""
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    try:
        import_fixture_taxonomy(api)
        pid = company_and_posting(api)
        rid = student_ready(api)
        _, _, _, embedding_queue = promote_serving_cell(api, ml, tmp_path, monkeypatch)
        monkeypatch.setattr(analyses, "get_embedding_queue", lambda: embedding_queue)
        b = run_analysis(api, wired, rid, pid)
        assert b["stages"]["predict"]["status"] == "pending"
        prediction_job.run_prediction_job(str(embedding_queue.job_ids[-1]))  # embeddings worker
        b = api.get(f"{API}/analyses/{b['analysis_id']}").json()
        out = b["stages"]["predict"]["payload"]
        assert out["status"] == "ready"
        assert out["label"] in ("likely_placed", "unlikely_placed")
        for key in (
            "probability",
            "interval",
            "band",
            "precision_at_threshold",
            "recall_at_threshold",
            "placed_rate",
            "n_positives",
            "academics_used",
            "data_gate_status",
            "banner",
            "model_version",
        ):
            assert key in out, key
        assert out["data_provenance"] == "synthetic"
        assert out["scope_note"] == SCOPE_NOTE
        assert b["scope_note"] == SCOPE_NOTE
        assert b["banner"].startswith("SIMULATION")
        assert b["stages"]["explain"]["status"] == "available"
        started = api.post(f"{API}/analyses/{b['analysis_id']}/explain")
        assert started.status_code == 202, started.text
        assert started.json()["status"] == "pending"
        explanations.run_explanation_job(str(wired["explain"].job_ids[-1]))
        b = api.get(f"{API}/analyses/{b['analysis_id']}").json()
        assert b["stages"]["explain"]["status"] == "ready"
        assert b["stages"]["explain"]["payload"]["data_provenance"] == "synthetic"
        # Every ML response, through the bundle and through its own route, names its model and
        # its data (rule 6), and the synthetic ones carry the banner (rule 1).
        prediction_id = b["stages"]["predict"]["payload"]["prediction_id"]
        ml_responses = {
            "bundle predict": b["stages"]["predict"]["payload"],
            "bundle explain": b["stages"]["explain"]["payload"],
            "bundle recommend": b["stages"]["recommend"]["payload"],
            "prediction": api.get(f"{API}/predictions/{prediction_id}").json(),
            "explanation": api.get(f"{API}/predictions/{prediction_id}/explanation").json(),
            "recommendations": api.get(
                f"{API}/recommendations", params={"resume_id": rid, "posting_id": pid}
            ).json(),
        }
        for name, body in ml_responses.items():
            assert body.get("model_version"), name
            assert body.get("data_provenance") in ("real", "synthetic"), name
            if body["data_provenance"] == "synthetic":
                assert str(body.get("banner", "")).startswith("SIMULATION"), name
        for row in api.get(f"{API}/admin/models", headers=VIEWER).json():  # registry records
            assert row["version"]
            assert row["data_provenance"] == "synthetic"
            assert row["data_gate_status"]
        from app.api import analyses as analyses_api

        monkeypatch.setattr(analyses_api, "MAX_STREAM_SECONDS", 2.0)  # the what-if stays pending
        events = api.get(f"{API}/analyses/{b['analysis_id']}/events")
        assert events.headers["content-type"].startswith("text/event-stream")
        assert "event: stages" in events.text
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()


def test_legacy_analysis_is_kept_and_not_reused(api: TestClient, wired: dict[str, Any]) -> None:
    """An analysis gated by the old threshold stays as it was; the same résumé and posting now
    get a new analysis under the fixed threshold (migration 0012, CLAUDE.md rule 11)."""
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    rid = student_ready(api)
    first = run_analysis(api, wired, rid, pid)
    with get_sessionmaker()() as session:  # make it look like a row from before 0012
        legacy = session.get(Analysis, uuid.UUID(first["analysis_id"]))
        assert legacy is not None
        legacy.threshold_policy = "legacy"
        session.commit()
        before = (legacy.status, legacy.stages, legacy.finished_at)
    second = run_analysis(api, wired, rid, pid)
    assert second["analysis_id"] != first["analysis_id"]
    assert second["threshold_policy"] == "fixed_0.25"
    with get_sessionmaker()() as session:
        kept = session.get(Analysis, uuid.UUID(first["analysis_id"]))
        assert kept is not None
        assert kept.threshold_policy == "legacy"
        assert (kept.status, kept.stages, kept.finished_at) == before
    listed = api.get(f"{API}/analyses").json()
    assert {a["analysis_id"] for a in listed} >= {first["analysis_id"], second["analysis_id"]}


def test_edited_posting_is_visible_on_the_next_request(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api, title="FIXTURE first title")
    seen = api.get(f"{API}/postings")
    assert seen.headers["Cache-Control"] == "no-store"
    assert [p["title"] for p in seen.json()] == ["FIXTURE first title"]
    current = api.get(f"{API}/postings/{pid}", headers=EDITOR).json()
    edit = {
        "company": "FIXTURE Corp",
        "title": "FIXTURE edited title",
        "description": current["description"],
        "skills": current["skills"],
        "base_version": 1,
    }
    assert api.put(f"{API}/postings/{pid}", json=edit, headers=EDITOR).status_code == 200
    assert [p["title"] for p in api.get(f"{API}/postings").json()] == ["FIXTURE edited title"]
    hidden = {**edit, "visible_to_students": False, "base_version": 2}
    assert api.put(f"{API}/postings/{pid}", json=hidden, headers=EDITOR).status_code == 200
    assert api.get(f"{API}/postings").json() == []
    assert api.get(f"{API}/postings/{pid}").status_code == 404
    log = api.get(f"{API}/admin/audit-log?entity=posting", headers=VIEWER).json()
    assert [r["action"] for r in log] == ["posting.update", "posting.update", "posting.create"]


def test_consent_log_and_export_are_the_students_own(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid = student_ready(api)
    withdraw = {**CONSENT, "granted": False}
    assert api.post(f"{API}/me/consents", json=withdraw).status_code == 201
    me = api.get(f"{API}/me").json()
    assert me["consent"]["active"] is False
    assert me["consent"]["purposes"]
    log = api.get(f"{API}/me/consents").json()
    assert [r["granted"] for r in log] == [False, True]  # newest first

    export = api.get(f"{API}/me/export")
    assert export.status_code == 200
    assert "attachment" in export.headers["Content-Disposition"]
    body = export.json()
    assert [r["id"] for r in body["resumes"]] == [rid]
    assert body["resumes"][0]["profile_items"]
    assert len(body["consents"]) == 2

    other = api.get(f"{API}/me/export", headers=OTHER).json()
    assert other["resumes"] == []
    assert other["consents"] == []
    assert api.get(f"{API}/me/consents", headers=VIEWER).status_code == 403
    assert api.get(f"{API}/me/export", headers=VIEWER).status_code == 403


WRITES = ("post", "put", "patch", "delete")
ADMIN_AREAS = ("/api/v1/admin", "/api/v1/postings", "/api/v1/companies")
PUBLIC = {"/healthz", "/readyz"}


def admin_writes(api: TestClient) -> list[tuple[str, str]]:
    """Every write operation an admin role could reach: /admin/*, postings and companies."""
    spec = api.app.openapi()  # type: ignore[attr-defined]
    return [
        (method, path)
        for path, ops in spec["paths"].items()
        for method in ops
        if method in WRITES and path.startswith(ADMIN_AREAS)
    ]


def fill(path: str) -> str:
    return re.sub(r"\{[a-z_]+\}", str(uuid.uuid4()), path)


def test_viewer_is_read_only_and_editor_may_write(api: TestClient) -> None:
    writes = admin_writes(api)
    assert len(writes) >= 15
    for method, path in writes:
        for role, allowed in ((VIEWER, False), (EDITOR, True)):
            response = api.request(
                method.upper(), fill(path), json={}, headers={**role, "X-Purpose": "FIXTURE"}
            )
            if allowed:  # refused for the body or a missing record, never for the role
                assert response.status_code not in (401, 403), (method, path, response.text)
            else:
                assert response.status_code == 403, (method, path, response.status_code)
    assert api.get(f"{API}/admin/overview", headers=VIEWER).status_code == 200  # reads stay open


def test_every_route_needs_a_signed_in_role(api: TestClient) -> None:
    """Contract sweep over the exported spec (schemathesis is not installed): without an
    identity every operation answers 401 as RFC 9457 problem+json with a request id."""
    anonymous = TestClient(api.app)  # type: ignore[arg-type]
    spec = api.app.openapi()  # type: ignore[attr-defined]
    checked = 0
    for path, ops in spec["paths"].items():
        if path in PUBLIC:
            continue
        for method in ops:
            response = anonymous.request(method.upper(), fill(path), json={})
            assert response.status_code == 401, (method, path, response.status_code)
            assert response.headers["content-type"].startswith("application/problem+json")
            assert {"type", "title", "status"} <= set(response.json()), (method, path)
            assert response.headers.get("X-Request-Id")
            checked += 1
    assert checked >= 80


def test_promotion_needs_the_checklist_and_a_second_approver(
    api: TestClient,
    ml: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import delete

    from app.db.models import ModelApproval, ModelRecord
    from app.db.session import get_sessionmaker
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    try:
        record, _, _, _ = promote_serving_cell(api, ml, tmp_path, monkeypatch)
        url = f"{API}/admin/models/{record['id']}"
        with get_sessionmaker()() as session:
            row = session.get(ModelRecord, uuid.UUID(record["id"]))
            assert row is not None
            row.status = "candidate"
            session.execute(delete(ModelApproval).where(ModelApproval.model_id == row.id))
            session.commit()
        # An editor's own approval is not a second approver.
        assert api.post(f"{url}/approve", headers=EDITOR).status_code == 200
        alone = api.post(f"{url}/promote", headers=EDITOR)
        assert alone.status_code == 409
        assert "second admin editor" in alone.json()["detail"]
        assert api.post(f"{url}/promote", headers=VIEWER).status_code == 403
        assert api.post(f"{url}/promote", headers=EDITOR2).status_code == 200  # the other one
        with get_sessionmaker()() as session:
            row = session.get(ModelRecord, uuid.UUID(record["id"]))
            assert row is not None
            row.status = "candidate"
            row.metrics = {**row.metrics, "calibration": None}  # the checklist now fails
            session.commit()
        approve = api.post(f"{API}/admin/models/{record['id']}/approve", headers=EDITOR2)
        assert approve.status_code == 409
        assert "calibration" in approve.json()["detail"]
        refused = api.post(f"{API}/admin/models/{record['id']}/promote", headers=EDITOR)
        assert refused.status_code == 409
        assert "calibration" in refused.json()["detail"]
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()


def test_shortlist_overrides_need_a_reason_and_drill_down_needs_a_purpose(
    api: TestClient,
    wired: dict[str, Any],
) -> None:
    import_fixture_taxonomy(api)
    pid = company_and_posting(api)
    student_ready(api)
    # The shortlist lists applicants only (student_applications), so the student applies.
    applied = api.post(f"{API}/applications", json={"posting_id": pid})
    assert applied.status_code == 201, applied.text
    analyses.run_analysis_job(str(wired["analysis"].job_ids[-1]))
    ranked = api.get(f"{API}/admin/shortlist?posting_id={pid}", headers=VIEWER).json()
    assert ranked["students"][0]["rank"] == 1
    assert ranked["students"][0]["student_id"] == str(STUDENT)
    body = {"posting_id": pid, "student_id": str(STUDENT), "action": "include", "reason": "  "}
    assert (
        api.post(f"{API}/admin/shortlist/overrides", json=body, headers=EDITOR).status_code == 422
    )
    body["reason"] = "FIXTURE: strong project portfolio"
    assert (
        api.post(f"{API}/admin/shortlist/overrides", json=body, headers=EDITOR).status_code == 201
    )
    again = api.get(f"{API}/admin/shortlist?posting_id={pid}", headers=VIEWER).json()
    assert again["students"][0]["override"]["reason"] == "FIXTURE: strong project portfolio"
    csv = api.get(f"{API}/admin/shortlist?posting_id={pid}&format=csv", headers=VIEWER)
    assert csv.text.startswith("rank,student_id")
    assert api.get(f"{API}/admin/students/{STUDENT}", headers=VIEWER).status_code == 428
    view = api.get(
        f"{API}/admin/students/{STUDENT}", headers={**VIEWER, "X-Purpose": "FIXTURE check"}
    )
    assert view.status_code == 200
    log = api.get(f"{API}/admin/audit-log?action=student.view", headers=VIEWER).json()
    assert log[0]["purpose"] == "FIXTURE check"
    overview = api.get(f"{API}/admin/overview", headers=VIEWER).json()
    assert overview["analyses"] == 1
    governance = api.get(f"{API}/admin/governance", headers=VIEWER).json()
    assert governance["consent"]["active"] == 1
    assert api.get(f"{API}/admin/jobs/dead-letter", headers=VIEWER).status_code == 200


def _snapshot(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def _fixture_dataset(folder: Path, consent: str) -> Path:
    folder.mkdir()
    rows = [
        {
            "resume_id": f"FIXTURE{i:03d}",
            "text_masked": (FIXTURES / "FIXTURE_resume.txt").read_text() + f"\nFIXTURE {i}",
            "cgpa_self_reported": 8.1,
            "field_of_study": "Computer Engineering",
            "end_year": 2026,
            "projects": [{"name": "FIXTURE", "technologies": ["python"]}],
            "skills": ["python", "sql"],
            "n_internships": 1,
            "ubs_placed": 1 if i == 0 else 0,
        }
        for i in range(4)
    ]
    data = "\n".join(json.dumps(r) for r in rows) + "\n"
    (folder / "records.jsonl").write_text(data)
    manifest = {
        "synthetic": False,
        "data_file": "records.jsonl",
        "name": "FIXTURE_real_dataset",
        "sha256": hashlib.sha256(data.encode()).hexdigest(),
        "consent_basis": consent,
        "label_definition": "FIXTURE: placed = 1",
    }
    (folder / "dataset.json").write_text(json.dumps(manifest))
    return folder


def test_real_data_check(
    api: TestClient,
    ml: Any,
    wired: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    settings: Settings = api.app.dependency_overrides[get_settings]()  # type: ignore[attr-defined]
    try:
        import_fixture_taxonomy(api)
        promote_serving_cell(api, ml, tmp_path, monkeypatch)
        purpose = {**EDITOR, "X-Purpose": "FIXTURE demonstration"}

        no_consent = _fixture_dataset(tmp_path / "no_consent", consent="")
        monkeypatch.setattr(settings, "real_dataset_dir", str(no_consent))
        monkeypatch.setattr(realcheck, "get_settings", lambda: settings)
        refused = api.post(f"{API}/admin/real-data-check/run", headers=purpose)
        assert refused.status_code == 409
        assert "consent_basis" in refused.json()["detail"]
        assert api.post(f"{API}/admin/real-data-check/run", headers=EDITOR).status_code == 428

        dataset = _fixture_dataset(tmp_path / "real", consent="FIXTURE consent basis")
        monkeypatch.setattr(settings, "real_dataset_dir", str(dataset))
        unregistered = api.post(f"{API}/admin/real-data-check/run", headers=purpose)
        assert "not registered" in unregistered.json()["detail"]
        assert realcheck.main(["register"]) == 0
        before = _snapshot(dataset)
        run = api.post(f"{API}/admin/real-data-check/run", headers=purpose)
        assert run.status_code == 202, run.text
        realcheck.run_realcheck_job(str(wired["realcheck"].job_ids[-1]))
        assert _snapshot(dataset) == before  # never writes to the dataset folder

        out = api.get(f"{API}/admin/real-data-check", headers=VIEWER).json()
        assert out["status"] == "ready", out
        assert out["n_resumes"] == 4
        assert out["n_parse_failures"] == 0
        assert out["banner"] == (
            "DEMONSTRATION on real résumés: the model was trained on simulated data and this "
            "dataset has only 1 placed résumés; this is not a measured accuracy"
        )
        assert sum(b["count"] for b in out["score_histogram"]) == 4
        (placed,) = out["labelled_placed"]
        assert 1 <= placed["rank"] <= 4
        assert out["vocabulary_coverage"]["real_mean"] is not None
        view_url = f"{API}/admin/real-data-check/resumes/FIXTURE000"
        assert api.get(view_url, headers=VIEWER).status_code == 428
        view = api.get(view_url, headers={**VIEWER, "X-Purpose": "FIXTURE review"}).json()
        assert "[NAME]" in view["text_masked"]
        assert "fixturova" not in view["text_masked"].casefold()
        assert set(view) >= {"record_ref", "text_masked", "data_provenance"}
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()
        shutil.rmtree(tmp_path / "real", ignore_errors=True)


def test_study_run_refuses_without_provenance(api: TestClient) -> None:
    refused = api.post(f"{API}/admin/placement-study/run", json={}, headers=EDITOR)
    assert refused.status_code == 422
    assert refused.json()["code"] == "provenance_required"


def test_upload_idempotency_key(api: TestClient) -> None:
    data = (FIXTURES / "FIXTURE_resume_text.pdf").read_bytes()
    h = {"Idempotency-Key": "FIXTURE-key-1"}  # gitleaks:allow (test key, not a secret)
    file = {"file": ("FIXTURE_resume_text.pdf", data)}
    first = api.post(f"{API}/resumes", files=file, headers=h)
    second = api.post(f"{API}/resumes", files=file, headers=h)
    assert first.status_code == second.status_code == 202
    assert first.json() == second.json()


def test_rate_limit(tmp_path: Path, clean_db: None) -> None:
    from app.main import create_app

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="test",
        dev_auth_enabled=True,
        rate_limit_per_minute=3,
        upload_dir=str(tmp_path),
    )
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    who = {"X-Dev-Student-Id": str(uuid.uuid4())}
    with TestClient(app) as client:
        codes = [client.get(f"{API}/me", headers=who).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
