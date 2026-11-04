"""GET /recommendations and POST /recommendations/{id}/progress against live postgres
(make test-integration). FIXTURE data only."""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.api.deps import get_recommend_queue
from app.db.models import CatalogueImport, Prediction, Skill
from app.db.session import get_sessionmaker
from app.services import catalogues, recommendation_job
from app.services.predictions import scope_note
from ml.recommend.catalogues import INACTIVE_DRAFTS, CatalogueError, sha256
from tests.conftest import requires_services
from tests.test_postings_api import (
    FIXTURES,
    api,  # noqa: F401 - fixture
    import_fixture_taxonomy,
    match_queue,  # noqa: F401 - fixture
    ml,  # noqa: F401 - fixture
    ml_app,  # noqa: F401 - fixture
    parsed_resume,
)
from tests.test_predictions_api import add_match, edit_stated_cgpa, posting, promote_serving_cell
from tests.test_resumes_api import API

pytestmark = [pytest.mark.integration, requires_services]

BANNER = "SIMULATION: synthetic data, labels are simulated, not real placements"
SIM_LABEL = "association learned from simulated outcomes, not advice about real hiring"


class RecordingRecommendQueue:
    def __init__(self) -> None:
        self.job_ids: list[uuid.UUID] = []

    def enqueue_recommendation(self, job_id: uuid.UUID) -> None:
        self.job_ids.append(job_id)


@pytest.fixture
def queue(api: TestClient) -> RecordingRecommendQueue:  # noqa: F811
    q = RecordingRecommendQueue()
    api.app.dependency_overrides[get_recommend_queue] = lambda: q  # type: ignore[attr-defined]
    return q


def confirm(api: TestClient, rid: str, *skills: str, remove: bool = False) -> Any:  # noqa: F811
    body = {"skills": [{"skill": s, "remove": remove} for s in skills]}
    return api.patch(f"{API}/resumes/{rid}/profile", json=body)


def recommend(api: TestClient, rid: str, pid: str | None = None, **headers: str) -> Any:  # noqa: F811
    url = f"{API}/recommendations?resume_id={rid}" + (f"&posting_id={pid}" if pid else "")
    return api.get(url, headers=headers or None)


def manifest(data: bytes, kind: str) -> dict[str, str]:
    """A FIXTURE verification manifest for a FIXTURE catalogue file."""
    return {
        "catalogue": kind,
        "file_sha256": sha256(data),
        "verified_by": "FIXTURE verifier (test)",
        "verified_on": "2026-11-01",
        "source": "FIXTURE catalogue for automated tests",
        "statement": "FIXTURE: every row checked",
    }


def names(rows: list[dict[str, Any]]) -> list[str]:
    return [r["skill"] for r in rows]


def test_profile_skills_confirm_add_remove(api: TestClient) -> None:  # noqa: F811
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    skills = {s["skill"]: s for s in api.get(f"{API}/resumes/{rid}/profile").json()["skills"]}
    assert {"Python", "SQL", "React"} <= set(skills)
    assert not any(s["confirmed_by_student"] for s in skills.values())
    out = confirm(api, rid, "Python", "Docker")
    assert out.status_code == 200, out.text
    after = {s["skill"]: s for s in out.json()["skills"]}
    assert after["Python"]["confirmed_by_student"] is True
    assert after["Docker"]["source"] == "student"  # added by the student, confirmed
    assert after["SQL"]["confirmed_by_student"] is False
    gone = confirm(api, rid, "Docker", remove=True).json()["skills"]
    assert "Docker" not in names(gone)
    bad = confirm(api, rid, "Kubernetez")
    assert bad.status_code == 422
    assert bad.json()["code"] == "unknown_skill"


def test_focus_and_improve_for_a_fixture_resume_and_posting(
    api: TestClient,  # noqa: F811
    queue: RecordingRecommendQueue,
) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    unconfirmed = recommend(api, rid, pid).json()
    # Nothing confirmed yet: every posting skill is missing.
    assert set(names(unconfirmed["focus_skills"])) == {"Python", "SQL", "Docker"}
    assert unconfirmed["improve_skills"] == []

    confirm(api, rid, "Python", "SQL", "React")
    response = recommend(api, rid, pid)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready"
    # FIXTURE résumé: Python in a project (1); SQL listed only (0); Docker missing.
    # Missing -> FOCUS; limited evidence (listed only, project only) -> IMPROVE.
    assert names(body["focus_skills"]) == ["Docker"]
    assert names(body["improve_skills"]) == ["SQL", "Python"]  # by priority 1.0, 0.5
    sql = body["improve_skills"][0]
    assert sql["evidence_level"] == 0
    assert sql["evidence_category"] == "weak"
    assert sql["order"] == 1
    assert sql["priority"] == pytest.approx(1.0)  # weight 1 x gap 1 x demand 1
    assert sql["resource"] is None
    assert sql["resource_note"] == "no curated resource yet"
    assert "mandatory requirement" in sql["reason"]
    assert "listed only" in sql["reason"]
    assert body["focus_skills"][0]["evidence_category"] == "missing"
    assert body["demand_note"] is None
    assert body["prerequisite_cycle"] is None
    # Skill categories from the confirmed profile: a listed-only skill is weak, not missing.
    categories = body["skill_categories"]
    assert names(categories["matched"]) == ["Python"]
    assert names(categories["weak"]) == ["SQL"]
    assert names(categories["missing"]) == ["Docker"]
    assert categories["matched"][0]["counted_in_similarity"] is None  # no match computed yet
    suggestions = body["job_suggestions"]
    assert [(i["code"], i["skill"]) for i in suggestions["items"]] == [
        ("add_evidence", "SQL"),
        ("add_or_learn", "Docker"),
        ("strengthen_evidence", "Python"),
    ]
    assert suggestions["items"][1]["text"].startswith("FIXTURE Backend Engineer lists Docker")
    assert (
        body["ordering_note"] == "prerequisites.csv has not been loaded: ordered by priority only"
    )
    assert body["eligibility"]["status"] == "eligible"  # stated CGPA 8.1, Computer Engineering
    assert body["method"] == ["posting_gap"]
    assert body["data_provenance"] == "not_applicable"
    assert body["what_if"]["status"] == "not_available"
    assert "banner" not in body
    assert "No model is used" in body["scope_note"]
    assert queue.job_ids == []
    other = {"X-Dev-Student-Id": str(uuid.uuid4())}
    assert recommend(api, rid, pid, **other).status_code == 404


def test_curated_catalogues_drive_order_and_resources(api: TestClient, queue: Any) -> None:  # noqa: F811
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    pid = posting(
        api,
        skills=[
            {"skill": "React", "requirement_type": "mandatory", "weight": 0.2},
            {"skill": "JavaScript", "requirement_type": "preferred", "weight": 1.0},
            {"skill": "Docker", "requirement_type": "mandatory", "weight": 1.0},
        ],
    )
    prereq = (FIXTURES / "FIXTURE_prerequisites.csv").read_bytes()
    resources = (FIXTURES / "FIXTURE_resources.csv").read_bytes()
    with get_sessionmaker()() as session:
        catalogues.import_prerequisites(session, prereq, manifest(prereq, "prerequisites"))
        catalogues.import_resources(session, resources, manifest(resources, "resources"))
        session.commit()
    body = recommend(api, rid, pid).json()
    focus = names(body["focus_skills"])
    assert focus.index("JavaScript") < focus.index("React")  # FIXTURE prerequisite
    assert body["ordering"] == "prerequisites"
    assert body["ordering_note"] is None
    docker = next(r for r in body["focus_skills"] if r["skill"] == "Docker")
    assert [r["url"] for r in docker["resource"]] == ["https://example.com/fixture-docker"]
    assert next(r for r in body["focus_skills"] if r["skill"] == "React")["resource"] is None
    # A taxonomy re-import keeps the curated prerequisites.
    import_fixture_taxonomy(api)
    skills = {s["canonical_name"]: s for s in api.get(f"{API}/skills").json()}
    assert skills["React Native"]["prerequisites"] == ["React"]
    assert skills["JavaScript"]["prerequisites"] == []  # the taxonomy's HTML|CSS are not used


def test_below_threshold_and_cannot_check(api: TestClient, queue: Any) -> None:  # noqa: F811
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    add_match(api, rid, pid, 0.1)
    body = recommend(api, rid, pid).json()
    assert body["status"] == "below_threshold"
    assert names(body["focus_skills"])  # the skills to focus on are still shown
    assert body["skill_categories"]["counts"]["missing"] == 3  # nothing confirmed yet
    assert body["job_suggestions"]["items"]
    edit_stated_cgpa(api, rid, None)
    eligibility = recommend(api, rid, pid).json()["eligibility"]
    assert eligibility["status"] == "cannot_check"
    assert "cannot check" in eligibility["reasons"][0]


def test_progress(api: TestClient, queue: Any) -> None:  # noqa: F811
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    body = recommend(api, rid, pid).json()
    url = f"{API}/recommendations/{body['recommendation_id']}/progress"
    assert api.post(url, json={"skill": "Docker"}).json()["done"] is True
    again = recommend(api, rid, pid).json()
    assert again["recommendation_id"] == body["recommendation_id"]
    assert next(r for r in again["focus_skills"] if r["skill"] == "Docker")["done"] is True
    assert api.post(url, json={"skill": "Kotlin"}).status_code == 422
    other = {"X-Dev-Student-Id": str(uuid.uuid4())}
    assert api.post(url, json={"skill": "Docker"}, headers=other).status_code == 404


def test_what_if_is_pending_then_ready_and_cached(
    api: TestClient,  # noqa: F811
    ml: Any,  # noqa: F811
    queue: RecordingRecommendQueue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The serving cell (tfidf_bert + Random Forest, TINY FIXTURE, synthetic) promoted: the
    first GET answers pending with a job on the recommend queue; the worker re-runs the serving
    pipeline once per candidate; later GETs, and another posting with the same candidate, reuse
    the cache. Every response carries the simulation label."""
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    try:
        import_fixture_taxonomy(api)
        rid, pid = parsed_resume(api), posting(api)
        _, counting, _, _ = promote_serving_cell(api, ml, tmp_path, monkeypatch)
        monkeypatch.setattr(recommendation_job, "get_ml_client", lambda: ml)
        confirm(api, rid, "Python", "SQL", "React")

        needs_match = recommend(api, rid, pid).json()
        assert needs_match["what_if"]["status"] == "not_available"
        assert "compute the match first" in needs_match["what_if"]["reason"]

        add_match(api, rid, pid, 0.9)
        encoded = len(counting.texts)
        first = recommend(api, rid, pid).json()
        assert first["status"] == "pending"
        assert first["what_if"]["status"] == "pending"
        assert queue.job_ids == [uuid.UUID(first["what_if"]["job_id"])]
        assert len(counting.texts) == encoded  # no BERT inside the request
        for body in (first,):
            assert body["data_provenance"] == "synthetic"
            assert body["banner"] == BANNER
            assert body["what_if"]["label"] == SIM_LABEL
            assert body["scope_note"] == scope_note("FIXTURE Corp")
        assert names(first["focus_skills"]) == ["Docker"]  # Method 1 is already there
        assert names(first["improve_skills"]) == ["SQL", "Python"]

        recommendation_job.run_recommend_job(str(queue.job_ids[0]))  # the recommend worker
        # Two new texts: the résumé itself (no prediction cached it yet) and the Docker variant.
        assert len(counting.texts) == encoded + 2

        ready = recommend(api, rid, pid).json()
        assert ready["status"] == "ready"
        assert [r["skill"] for r in ready["what_if"]["results"]] == ["Docker"]
        change = ready["what_if"]["results"][0]
        assert change["interval"][0] <= change["interval"][1]
        assert next(r for r in ready["focus_skills"] if r["skill"] == "Docker")["what_if"][
            "delta"
        ] == (pytest.approx(change["delta"]))
        assert ready["banner"] == BANNER
        assert ready["what_if"]["label"] == SIM_LABEL
        assert ready["method"] == ["posting_gap", "model_what_if"]
        assert ready["data_gate_status"] == "passed (synthetic: not evidence for real students)"

        # Cache reuse: the same request, then another posting whose only candidate is Docker.
        assert recommend(api, rid, pid).json()["what_if"]["cache_hit"] is True
        other = posting(api, title="FIXTURE second posting")
        add_match(api, rid, other, 0.9)
        reused = recommend(api, rid, other).json()
        assert reused["status"] == "ready"
        assert reused["what_if"]["results"][0]["delta"] == pytest.approx(change["delta"])
        assert len(queue.job_ids) == 1
        assert len(counting.texts) == encoded + 2

        # No posting: candidates from the stored training-split lift; still labelled.
        none = recommend(api, rid).json()
        assert none["posting_id"] is None
        assert none["data_provenance"] == "synthetic"
        assert none["banner"] == BANNER
        assert none["what_if"]["label"] == SIM_LABEL
        assert none["improve_skills"] == []
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()


def test_below_threshold_runs_no_prediction_and_no_what_if(
    api: TestClient,  # noqa: F811
    ml: Any,  # noqa: F811
    queue: RecordingRecommendQueue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the serving cell promoted and its gate passed, a score just under 0.25 still gets the
    skill lists, and nothing model-based: no what-if job, no BERT, no prediction row, no
    probability, no synthetic label."""
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    try:
        import_fixture_taxonomy(api)
        rid, pid = parsed_resume(api), posting(api)
        _, counting, _, _ = promote_serving_cell(api, ml, tmp_path, monkeypatch)
        confirm(api, rid, "Python", "SQL", "React")
        add_match(api, rid, pid, 0.2499999)  # shown as 24; compared unrounded
        encoded = len(counting.texts)
        with get_sessionmaker()() as session:
            before = session.scalar(select(func.count()).select_from(Prediction))
        body = recommend(api, rid, pid).json()
        assert body["status"] == "below_threshold"
        assert names(body["focus_skills"]) == ["Docker"]
        assert names(body["improve_skills"]) == ["SQL", "Python"]
        assert body["what_if"]["status"] == "not_available"
        assert "below the similarity threshold" in body["what_if"]["reason"]
        assert body["method"] == ["posting_gap"]
        assert body["data_provenance"] == "not_applicable"
        assert "banner" not in body
        assert "label" not in body["what_if"]
        assert all(r["what_if"] is None for r in body["focus_skills"] + body["improve_skills"])
        text = json.dumps(body)
        assert "probability" not in text
        assert queue.job_ids == []
        assert len(counting.texts) == encoded
        with get_sessionmaker()() as session:
            assert session.scalar(select(func.count()).select_from(Prediction)) == before
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()


def test_a_loaded_draft_catalogue_does_not_reach_students(api: TestClient, queue: Any) -> None:  # noqa: F811
    """A database that loaded the inactive drafts before they were marked inactive: the loads
    are ignored, so ordering is by priority and no draft resource is shown."""
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    drafts = {v: k for k, v in INACTIVE_DRAFTS.items()}
    with get_sessionmaker()() as session:
        skills = {s.canonical_name: s for s in session.scalars(select(Skill))}
        skills["Docker"].prerequisites = [skills["Python"].id]
        skills["Docker"].resources = [
            {"title": "draft", "provider": "draft", "url": "https://example.com/draft"}
        ]
        for kind, name in (("prerequisites", "prerequisites.csv"), ("resources", "resources.csv")):
            session.add(CatalogueImport(kind=kind, file_sha256=drafts[name], rows=1, content={}))
        session.commit()
        assert catalogues.prerequisites(session) is None
        assert catalogues.resources_active(session) is False
    body = recommend(api, rid, pid).json()
    assert body["ordering"] == "priority"
    assert (
        body["ordering_note"] == "prerequisites.csv has not been loaded: ordered by priority only"
    )
    rows = body["focus_skills"] + body["improve_skills"]
    assert {r["skill"] for r in rows} >= {"Docker"}
    for r in rows:
        assert r["resource"] is None
        assert r["resource_note"] == "no curated resource yet"
    suggestions = body["job_suggestions"]["items"]
    assert all(i.get("resource") is None for i in suggestions)
    assert "example.com/draft" not in json.dumps(body)


def test_only_verified_catalogue_loads_count(api: TestClient, queue: Any) -> None:  # noqa: F811
    """A load without a verification manifest (made before 2026-11-02, or written some other
    way) is ignored: no ordering, no resource, no prerequisite shown by GET /skills. A taxonomy
    import then clears the stale column."""
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    with get_sessionmaker()() as session:
        skills = {s.canonical_name: s for s in session.scalars(select(Skill))}
        skills["Docker"].prerequisites = [skills["Python"].id]
        skills["Docker"].resources = [{"title": "x", "provider": "x", "url": "https://x.org"}]
        for kind in ("prerequisites", "resources"):
            session.add(
                CatalogueImport(kind=kind, file_sha256="0" * 64, rows=1, content={"skills": []})
            )
        session.commit()
    body = recommend(api, rid, pid).json()
    assert body["ordering"] == "priority"
    assert all(
        r["resource"] is None and r["resource_note"] == "no curated resource yet"
        for r in body["focus_skills"] + body["improve_skills"]
    )
    shown = {s["canonical_name"]: s for s in api.get(f"{API}/skills").json()}
    assert shown["Docker"]["prerequisites"] == []
    import_fixture_taxonomy(api)
    with get_sessionmaker()() as session:
        docker = session.scalar(select(Skill).where(Skill.canonical_name == "Docker"))
        assert docker is not None
        assert docker.prerequisites == []


def test_catalogue_loader_refuses_without_a_matching_manifest(api: TestClient) -> None:  # noqa: F811
    """An edited copy of a draft has a new fingerprint, so it is not caught by INACTIVE_DRAFTS:
    it still cannot load without a manifest bound to its exact bytes, and nothing is written."""
    import_fixture_taxonomy(api)
    edited = (FIXTURES / "FIXTURE_prerequisites.csv").read_bytes() + b"Docker,Python\n"
    with get_sessionmaker()() as session:
        with pytest.raises(CatalogueError, match="does not match the file"):
            catalogues.import_prerequisites(session, edited, manifest(edited[:-1], "prerequisites"))
        with pytest.raises(CatalogueError, match="not independently verified"):
            catalogues.import_prerequisites(
                session, edited, {**manifest(edited, "prerequisites"), "verified_by": "Claude"}
            )
        session.rollback()
        assert session.scalars(select(CatalogueImport)).all() == []
    assert catalogues.main(["prerequisites"]) == 2  # no manifest: refused before reading
