"""POST /predictions, model registry and placement dataset export against live postgres
(make test-integration). FIXTURE data only."""

import json
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.deps import get_embedding_queue, get_explain_queue, get_ml_client
from app.core.threshold import SIMILARITY_THRESHOLD
from app.db.models import JobPosting, ModelRecord, Prediction, SimilarityResult
from app.db.session import get_sessionmaker
from app.services import (
    explanations,
    ground_truth,
    model_registry,
    placement_dataset,
    prediction_job,
    predictions,
)
from ml.placement import serve
from tests.conftest import requires_services
from tests.test_placement import cfg_for, register
from tests.test_postings_api import (
    EDITOR,
    VIEWER,
    api,  # noqa: F401 - fixture
    create_posting,
    import_fixture_taxonomy,
    match_queue,  # noqa: F401 - fixture
    ml,  # noqa: F401 - fixture
    ml_app,  # noqa: F401 - fixture
    parsed_resume,
)
from tests.test_resumes_api import API, STUDENT

pytestmark = [pytest.mark.integration, requires_services]

EDITOR2 = {"X-Dev-Admin-Id": str(uuid.UUID(int=0xE3)), "X-Dev-Role": "admin_editor"}


def approve_and_promote(api: TestClient, model_id: str) -> Any:
    """A second admin editor approves, then EDITOR promotes."""
    alone = api.post(f"{API}/admin/models/{model_id}/promote", headers=EDITOR)
    assert alone.status_code == 409, alone.text
    assert "second admin editor" in alone.json()["detail"]
    approved = api.post(f"{API}/admin/models/{model_id}/approve", headers=EDITOR2)
    assert approved.status_code == 200, approved.text
    return api.post(f"{API}/admin/models/{model_id}/promote", headers=EDITOR)


RULES = {"min_cgpa": 7.0, "branches": ["Computer Engineering", "Information Technology"]}
THRESHOLD = SIMILARITY_THRESHOLD  # fixed for every posting (CLAUDE.md rule 11)


def posting(api: TestClient, **extra: Any) -> str:
    from tests.test_postings_api import POSTING

    body = {**POSTING, "eligibility": RULES, **extra}
    return str(create_posting(api, body)["posting_id"])


def add_match(api: TestClient, resume_id: str, posting_id: str, score: float | None) -> str:
    """A succeeded match row for the posting's current version (the match worker's output)."""
    version = api.get(f"{API}/postings/{posting_id}").json()["version_id"]
    row = SimilarityResult(
        id=uuid.uuid4(),
        resume_id=uuid.UUID(resume_id),
        posting_id=uuid.UUID(posting_id),
        posting_version_id=uuid.UUID(version),
        status="succeeded",
        score=score,
        subscores={
            "signals": {
                "coverage": {"score": 0.8},
                "lexical": {"score": 0.1},
                "semantic": {"score": 0.7},
            }
        },
        requested_by=uuid.uuid4(),
        finished_at=datetime.now(UTC),
    )
    with get_sessionmaker()() as session:
        session.add(row)
        session.commit()
    return str(row.id)


def predict(
    api: TestClient,
    resume_id: str,
    posting_id: str,
    *,
    match: bool = True,
    headers: dict[str, str] | None = None,
) -> Any:
    """POST /predictions; first adds a match above the threshold unless match=False."""
    if match:
        add_match(api, resume_id, posting_id, 0.9)
    return api.post(
        f"{API}/predictions",
        json={"resume_id": resume_id, "posting_id": posting_id},
        headers=headers,
    )


def register_student() -> None:
    """A students row for the applications link. It holds no academic values."""
    with get_sessionmaker()() as session:
        ground_truth.import_students(
            session, [{"student_ref": str(STUDENT), "verified_by": "FIXTURE placement office"}]
        )


def edit_stated_cgpa(api: TestClient, resume_id: str, cgpa: float | None) -> None:
    url = f"{API}/resumes/{resume_id}/profile"
    education = next(i for i in api.get(url).json()["items"] if i["item_type"] == "education")
    patch = {"items": [{"id": education["id"], "fields": {"cgpa": cgpa}}]}
    assert api.patch(url, json=patch).status_code == 200


def test_readiness_without_a_model(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    response = predict(api, rid, pid)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["kind"] == "readiness"
    assert body["label"] == "indicative, not a prediction"
    assert body["data_gate_status"] == "failed"
    assert body["model_version"].startswith("readiness-1:")
    r = body["readiness"]
    # FIXTURE résumé states CGPA 8.1 and Computer Engineering (as stated, unverified).
    assert r["eligibility"] == "eligible"
    assert r["academics"]["cgpa"] == 8.1
    assert r["academics_source"] == "as stated on your résumé (unverified)"
    assert r["data_gate"]["reasons"] == ["no placement model has been trained"]
    # FIXTURE résumé has Python and SQL (mandatory), not Docker: 100 * (0.7 * 0.8 + 0.3 * 1.0)
    assert r["score"] == pytest.approx(86.0)
    assert "probability" not in body
    assert api.get(f"{API}/predictions/{body['prediction_id']}").json()["kind"] == "readiness"
    other = {"X-Dev-Student-Id": str(uuid.uuid4())}
    assert predict(api, rid, pid, headers=other).status_code == 404


def test_no_prediction_below_the_match_threshold(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    assert api.get(f"{API}/postings/{pid}").json()["match_threshold"] == THRESHOLD
    match_id = add_match(api, rid, pid, 0.2499)
    below = predict(api, rid, pid, match=False)
    assert below.status_code == 409
    problem = below.json()
    assert problem["code"] == "below_match_threshold"
    assert problem["score"] == pytest.approx(0.2499)
    assert problem["score_100"] == 24  # display only: rounded down
    assert problem["threshold"] == 0.25
    assert problem["threshold_policy"] == "fixed_0.25"
    assert "not validated" in problem["threshold_source"]
    assert problem["reasons"]["summary"] == (
        "Your similarity score is 24 out of 100 and the threshold is 25, so it is 1 point short."
    )
    assert problem["match_id"] == match_id
    assert problem["recommendations_url"].startswith(f"/api/v1/recommendations?resume_id={rid}")
    with get_sessionmaker()() as session:
        assert (
            session.scalar(select(Prediction).where(Prediction.resume_id == uuid.UUID(rid))) is None
        )
    add_match(api, rid, pid, THRESHOLD)  # at the threshold: the prediction runs
    assert predict(api, rid, pid, match=False).status_code == 200


def test_the_old_default_no_longer_applies(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    add_match(api, rid, pid, 0.4)  # below the old 0.5 default, above the fixed 0.25
    assert predict(api, rid, pid, match=False).status_code == 200


def test_a_posting_cannot_set_its_own_threshold(api: TestClient) -> None:
    from tests.test_postings_api import POSTING

    import_fixture_taxonomy(api)
    for value in (0.0, 0.5, 1.0):
        refused = api.post(
            f"{API}/postings", json={**POSTING, "match_threshold": value}, headers=EDITOR
        )
        assert refused.status_code == 422
        assert refused.json()["code"] == "threshold_fixed"
    pid = posting(api, match_threshold=0.25)  # the fixed value itself is accepted
    edit = {**api.get(f"{API}/postings/{pid}").json(), "match_threshold": 0.6}
    edit = {k: edit[k] for k in ("company", "title", "description", "skills", "match_threshold")}
    assert api.put(f"{API}/postings/{pid}", json=edit, headers=EDITOR).json()["code"] == (
        "threshold_fixed"
    )
    shown = api.get(f"{API}/postings/{pid}").json()
    assert shown["match_threshold"] == 0.25
    assert "not validated" in shown["threshold_source"]
    with get_sessionmaker()() as session:  # the deprecated column is never written
        stored = session.scalars(select(JobPosting.match_threshold)).all()
        assert stored
        assert all(v is None for v in stored)


def test_eligibility_uses_the_resume_stated_academics_only(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    edit_stated_cgpa(api, rid, 6.2)  # the student edits the stated CGPA
    r = predict(api, rid, pid).json()["readiness"]
    assert r["eligibility"] == "not_eligible"
    assert r["eligibility_reasons"] == [
        "CGPA 6.2 (as stated on your résumé (unverified)) is below the cut-off 7.0"
    ]
    edit_stated_cgpa(api, rid, None)  # no CGPA stated: the cut-off cannot be checked
    r = predict(api, rid, pid).json()["readiness"]
    assert r["eligibility"] == "cannot_check"
    assert r["eligibility_reasons"] == ["CGPA cut-off: cannot check (the résumé states no CGPA)"]


def test_student_import_refuses_academic_fields(api: TestClient) -> None:
    with (
        get_sessionmaker()() as session,
        pytest.raises(ground_truth.GroundTruthError, match="cgpa"),
    ):
        ground_truth.import_students(
            session, [{"student_ref": str(STUDENT), "cgpa": 9.1, "verified_by": "FIXTURE"}]
        )


def test_gate_failed_record_is_never_promoted(api: TestClient, tmp_path: Path) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    register(tmp_path / "data")
    from ml.placement import train

    with pytest.raises(train.TrainingRefusedError):
        train.train(cfg_for(tmp_path))
    record = json.loads(next((tmp_path / "out").glob("*/registry.json")).read_text())
    with get_sessionmaker()() as session:
        model_registry.import_record(session, record)
    models = api.get(f"{API}/admin/models", headers=VIEWER).json()
    assert models[0]["status"] == "gate_failed"
    assert models[0]["gate"]["more_positives_needed"] == 133
    refused = api.post(f"{API}/admin/models/{record['id']}/promote", headers=EDITOR)
    assert refused.status_code == 409
    assert "only the serving cell" in refused.json()["detail"]
    body = predict(api, rid, pid).json()
    assert body["kind"] == "readiness"
    assert body["readiness"]["data_gate"]["more_positives_needed"] == 133


def test_applications_export_uses_the_snapshot_before_the_drive(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    future = (date.today() + timedelta(days=30)).isoformat()
    pid = posting(api, drive_date=future)
    past = posting(
        api, title="FIXTURE past drive", drive_date=(date.today() - timedelta(days=5)).isoformat()
    )
    register_student()
    with get_sessionmaker()() as session:
        ground_truth.import_applications(
            session,
            [
                {
                    "student_ref": str(STUDENT),
                    "posting_id": pid,
                    "outcome": "selected",
                    "source": "FIXTURE",
                    "verified_by": "FIXTURE",
                },
                {
                    "student_ref": str(STUDENT),
                    "posting_id": past,
                    "outcome": "rejected",
                    "source": "FIXTURE",
                    "verified_by": "FIXTURE",
                },
            ],
        )
        bundle = placement_dataset.export(session)
    assert bundle["counts"]["rows"] == 1
    row = bundle["rows"][0]
    assert row["label"] == 1
    assert row["features"]["cgpa"] == 8.1  # as stated on the FIXTURE résumé
    assert row["batch"] == 2025  # the résumé's stated graduation year
    assert row["resume_snapshot_date"] < row["drive_date"]
    assert bundle["excluded"][0]["reason"] == "no parsed résumé dated before the drive"
    assert rid


def test_promoted_model_serves_a_probability(
    api: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ml.placement import train

    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    register_student()
    register(tmp_path / "data")
    low = {
        "min_positives_overall": 20,
        "min_positives_holdout": 5,
        "min_positives_per_predictor": 1,
    }
    record = train.train(cfg_for(tmp_path, gate=low))
    model_dir = tmp_path / "out"

    class InProcessPlacement:
        def predict_placement(
            self,
            uri: str,
            sha: str,
            features: dict[str, Any] | None = None,
            record: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            assert features is not None
            assert record is None
            return serve.predict(serve.load(model_dir, uri, sha), features)

    api.app.dependency_overrides[get_ml_client] = InProcessPlacement  # type: ignore[attr-defined]
    with get_sessionmaker()() as session:
        model_registry.import_record(session, record)
    assert api.post(f"{API}/admin/models/{record['id']}/promote", headers=VIEWER).status_code == 403
    # Only the serving cell is promoted (CLAUDE.md rule 10).
    refused = api.post(f"{API}/admin/models/{record['id']}/promote", headers=EDITOR)
    assert refused.status_code == 409
    assert "only the serving cell" in refused.json()["detail"]
    # To test the serving path, the FIXTURE record is set to production directly.
    with get_sessionmaker()() as session:
        session.get(ModelRecord, uuid.UUID(record["id"])).status = "production"  # type: ignore[union-attr]
        session.commit()

    needs_match = predict(api, rid, pid, match=False)
    assert needs_match.status_code == 409
    assert needs_match.json()["code"] == "match_required"
    body = predict(api, rid, pid).json()
    assert body["kind"] == "probability"
    assert body["data_gate_status"] == "passed"
    assert body["model_version"] == record["version"]
    assert 0 <= body["probability"] <= 1
    assert body["interval"][0] <= body["interval"][1]
    assert body["band"] in ("low", "medium", "high")


def test_promoted_simulation_model_returns_every_field(
    api: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The serving cell, were serving.cell a structured model (TINY FIXTURE, synthetic),
    promoted and served end to end: no BERT step, so it answers at once."""
    from ml.data import synthetic_ubs
    from ml.placement_study import select
    from ml.placement_study import serve as study_serve
    from tests import test_placement_study as tps

    cfg = tps.cfg_for(tmp_path)
    train, validation, test, info = synthetic_ubs.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    name = next(iter(info.datasets))
    cfg["_dataset_name"], cfg["_fingerprint"] = name, info.datasets[name]["sha256"]
    frames = {"train": train, "validation": validation, "test": test}
    result = {"params": {"C": 1.0}, "validation": {"pr_auc": None}}
    model_dir = tmp_path / "out"
    select.finalize("structured__logreg", frames, cfg, result, None, model_dir / "models")
    from ml.explain import build

    build.build(cfg, frames)  # the checklist's explanation fidelity: exact
    record = json.loads((model_dir / "models" / "registry_serving_choice.json").read_text())
    calls: list[dict[str, Any]] = []

    class InProcessStudy:
        def predict_placement(
            self,
            uri: str,
            sha: str,
            features: dict[str, Any] | None = None,
            record: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            assert features is None
            assert record is not None
            calls.append(record)
            return study_serve.predict(study_serve.load(model_dir, uri, sha), record)

        def placement_embedding(
            self, uri: str, sha: str, record: dict[str, Any], *, compute: bool = False
        ) -> dict[str, Any]:
            return study_serve.embedding_status(study_serve.load(model_dir, uri, sha), record)

    api.app.dependency_overrides[get_ml_client] = InProcessStudy  # type: ignore[attr-defined]
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    edit_stated_cgpa(api, rid, 8.4)
    with get_sessionmaker()() as session:
        model_registry.import_record(session, record)
    assert predict(api, rid, pid).json()["kind"] == "readiness"  # a candidate is never served
    promoted = approve_and_promote(api, record["id"])
    assert promoted.status_code == 200, promoted.text

    body = predict(api, rid, pid).json()
    assert body["kind"] == "probability"
    assert body["label"] in ("likely_placed", "unlikely_placed")
    assert 0 <= body["probability"] <= 1
    lo, hi = body["interval"]
    assert lo is not None
    assert hi is not None
    assert lo <= hi
    assert body["band"] in ("low", "medium", "high")
    for key in ("precision_at_threshold", "recall_at_threshold", "placed_rate"):
        assert 0 <= body[key] <= 1, key
    assert body["n_positives"] == int(train.y.sum())
    assert body["academics_used"] is True
    assert body["academics_source"] == "as stated on your résumé (unverified)"
    assert body["data_gate_status"] == "passed (synthetic: not evidence for real students)"
    assert body["data_provenance"] == "synthetic"
    assert body["model_version"] == record["version"]
    assert body["banner"] == "SIMULATION: synthetic data, labels are simulated, not real placements"
    assert body["scope_note"] == predictions.scope_note("FIXTURE Corp")
    assert body["scope_note"] == predictions.SCOPE_NOTE  # FIXTURE Corp is not UBS
    assert predictions.scope_note("UBS", "ubs_simulated") is None
    assert calls[0]["numeric"]["cgpa"] == 8.4
    assert body["status"] == "ready"  # no BERT step: answered at once
    again = api.get(f"{API}/predictions/{body['prediction_id']}").json()
    assert again == body


class RecordingEmbeddingQueue:
    def __init__(self) -> None:
        self.job_ids: list[uuid.UUID] = []

    def enqueue_embedding(self, job_id: uuid.UUID) -> None:
        self.job_ids.append(job_id)


def promote_serving_cell(
    api: TestClient, ml: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Any, Any, Any]:
    """Finalize the serving cell (tfidf_bert + Random Forest) on the TINY FIXTURE, build its
    explainer, import and promote it. Returns (record, counting embedding, train frame, queue)."""
    from ml.data import synthetic_ubs
    from ml.explain import build
    from ml.explain import serve as explain_serve
    from ml.placement_study import select
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs
    from ml.similarity.embedding import CachedEmbedding
    from tests import test_placement_study as tps

    counting = tps.CountingEmbedding()
    rs.register_resource("bert", CachedEmbedding(counting))
    study_serve._load.cache_clear()
    explain_serve._load.cache_clear()
    cfg = tps.cfg_for(tmp_path, explain={"global_n": 5, "stability_n": 1})
    train, validation, test, info = synthetic_ubs.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    name = next(iter(info.datasets))
    cfg["_dataset_name"], cfg["_fingerprint"] = name, info.datasets[name]["sha256"]
    frames = {"train": train, "validation": validation, "test": test}
    result = {
        "params": {"max_features": "sqrt", "min_samples_leaf": 1},
        "validation": {"pr_auc": None},
    }
    model_dir = tmp_path / "out"
    select.finalize("tfidf_bert__random_forest", frames, cfg, result, None, model_dir / "models")
    build.build(cfg, frames)
    record = json.loads((model_dir / "models" / "registry_serving_choice.json").read_text())
    monkeypatch.setenv("PLACEMENT_STUDY_MODEL_DIR", str(model_dir))
    queue = RecordingEmbeddingQueue()
    api.app.dependency_overrides[get_embedding_queue] = lambda: queue  # type: ignore[attr-defined]
    monkeypatch.setattr(prediction_job, "get_ml_client", lambda: ml)
    with get_sessionmaker()() as session:
        model_registry.import_record(session, record)
    promoted = approve_and_promote(api, record["id"])
    assert promoted.status_code == 200, promoted.text
    return record, counting, train, queue


def test_bert_serving_cell_is_pending_then_ready(
    api: TestClient, ml: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The serving cell (tfidf_bert + Random Forest, TINY FIXTURE, synthetic) promoted: the first
    POST answers 202 and a job id; the embeddings job computes the embedding once and scores;
    a second POST for the same résumé reuses the cached embedding and answers at once."""
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    try:
        import_fixture_taxonomy(api)
        rid, pid = parsed_resume(api), posting(api)
        record, counting, train, queue = promote_serving_cell(api, ml, tmp_path, monkeypatch)
        listed = api.get(f"{API}/admin/models", headers=VIEWER).json()
        assert [m["selection"] for m in listed] == ["serving_choice"]
        assert (
            listed[0]["embedding_model"]["revision"]
            == record["metrics"]["embedding_model"]["revision"]
        )
        assert [c["item"] for c in listed[0]["promotion_checklist"]] == [
            "data gate",
            "calibration",
            "leakage audit",
            "explanation fidelity",
        ]
        assert all(c["passed"] for c in listed[0]["promotion_checklist"])

        encoded = len(counting.texts)
        first = predict(api, rid, pid)
        assert first.status_code == 202, first.text
        body = first.json()
        assert body["status"] == "pending"
        assert first.headers["Location"] == f"/api/v1/predictions/{body['prediction_id']}"
        assert queue.job_ids == [uuid.UUID(body["job_id"])]
        assert body["model_version"] == record["version"]
        assert body["data_gate_status"] == "passed (synthetic: not evidence for real students)"
        assert body["data_provenance"] == "synthetic"
        assert body["banner"].startswith("SIMULATION: synthetic data")
        assert body["scope_note"] == predictions.scope_note("FIXTURE Corp")
        assert "probability" not in body
        assert len(counting.texts) == encoded  # the API never encodes
        url = f"{API}/predictions/{body['prediction_id']}"
        assert api.get(url).json()["status"] == "pending"
        assert api.get(f"{API}/jobs/{body['job_id']}").json()["status"] == "queued"

        prediction_job.run_prediction_job(body["job_id"])  # what the embeddings worker runs

        assert len(counting.texts) == encoded + 1  # computed once
        ready = api.get(url).json()
        assert ready["status"] == "ready"
        assert ready["kind"] == "probability"
        assert ready["label"] in ("likely_placed", "unlikely_placed")
        assert 0 <= ready["probability"] <= 1
        for key in ("precision_at_threshold", "recall_at_threshold", "placed_rate"):
            assert 0 <= ready[key] <= 1, key
        assert ready["n_positives"] == int(train.y.sum())
        assert ready["data_provenance"] == "synthetic"
        assert ready["banner"].startswith("SIMULATION: synthetic data")
        assert ready["scope_note"] == body["scope_note"]  # kept through the worker
        assert api.get(f"{API}/jobs/{body['job_id']}").json()["status"] == "succeeded"

        second = predict(api, rid, pid)  # same résumé text: the cached embedding is reused
        assert second.status_code == 200, second.text
        assert second.json()["status"] == "ready"
        assert second.json()["probability"] == pytest.approx(ready["probability"])
        assert queue.job_ids == [uuid.UUID(body["job_id"])]
        assert len(counting.texts) == encoded + 1
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()


class RecordingExplainQueue:
    def __init__(self) -> None:
        self.job_ids: list[uuid.UUID] = []

    def enqueue_explanation(self, job_id: uuid.UUID) -> None:
        self.job_ids.append(job_id)


def test_explanation_is_pending_then_ready_and_cached(
    api: TestClient, ml: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /predictions/{id}/explanation for the serving cell: 202 and a job on the explain
    queue; the explain worker runs section SHAP through ml-service; then ready, with the
    companion's fidelity and the model's precision and recall at its threshold. A second
    prediction of the same résumé text reuses the stored explanation (cache hit, no job)."""
    from ml.explain import serve as explain_serve
    from ml.placement_study import serve as study_serve
    from ml.role_study import representations as rs

    try:
        import_fixture_taxonomy(api)
        rid, pid = parsed_resume(api), posting(api)
        record, _, _, queue = promote_serving_cell(api, ml, tmp_path, monkeypatch)
        explain_queue = RecordingExplainQueue()
        api.app.dependency_overrides[get_explain_queue] = lambda: explain_queue  # type: ignore[attr-defined]
        monkeypatch.setattr(explanations, "get_ml_client", lambda: ml)

        body = predict(api, rid, pid).json()
        prediction_job.run_prediction_job(body["job_id"])
        url = f"{API}/predictions/{body['prediction_id']}/explanation"

        first = api.get(url)
        assert first.status_code == 202, first.text
        pending = first.json()
        assert pending["status"] == "pending"
        assert explain_queue.job_ids == [uuid.UUID(pending["job_id"])]
        assert pending["data_provenance"] == "synthetic"
        assert pending["model_version"] == record["version"]
        assert api.get(url).json()["status"] == "pending"  # no second job while pending
        assert len(explain_queue.job_ids) == 1

        explanations.run_explanation_job(pending["job_id"])  # what the explain worker runs

        ready = api.get(url)
        assert ready.status_code == 200, ready.text
        out = ready.json()
        assert out["status"] == "ready"
        assert out["cache_hit"] is False
        assert out["method"] == "section_shap"
        e = out["explanation"]
        total = e["baseline"] + sum(i["contribution"] for i in e["contributions"])
        assert total == pytest.approx(e["output"], abs=1e-6)
        assert e["output"] == pytest.approx(out["probability"], abs=1e-9)
        assert e["sentences"][-1] == "Learned from simulated outcomes."
        companion = out["companion"]
        assert companion["label"].startswith("explained by a companion model, fidelity = ")
        assert companion["fidelity"]["split"] == "validation"
        assert companion["sentences"][-1] == "Learned from simulated outcomes."
        for key in ("precision_at_threshold", "recall_at_threshold", "placed_rate"):
            assert 0 <= out[key] <= 1, key
        assert out["banner"].startswith("SIMULATION: synthetic data")
        assert api.get(f"{API}/jobs/{pending['job_id']}").json()["status"] == "succeeded"

        second = predict(api, rid, pid).json()  # same text: embedding and explanation cached
        assert second["status"] == "ready"
        again = api.get(f"{API}/predictions/{second['prediction_id']}/explanation")
        assert again.status_code == 200, again.text
        assert again.json()["cache_hit"] is True
        assert again.json()["explanation"] == e
        assert len(explain_queue.job_ids) == 1
        assert len(queue.job_ids) == 1
    finally:
        rs.RESOURCES.clear()
        study_serve._load.cache_clear()
        explain_serve._load.cache_clear()


def test_no_explanation_for_the_readiness_score(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid, pid = parsed_resume(api), posting(api)
    body = predict(api, rid, pid).json()
    assert body["kind"] == "readiness"
    out = api.get(f"{API}/predictions/{body['prediction_id']}/explanation")
    assert out.status_code == 409
    assert out.json()["code"] == "no_explanation"


def test_removed_candidates_are_refused_and_retired(api: TestClient, tmp_path: Path) -> None:
    """rule_winner and best_of_12 are never imported again; rows that exist from before are
    retired by migration 0008 with the reason, and kept."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text

    base = {
        "task": "placement_selection",
        "dataset_name": "fixture_ubs_train",
        "data_fingerprint": "0" * 64,
        "synthetic": True,
        "data_provenance": "synthetic",
        "data_gate_status": "passed",
        "status": "candidate",
        "metrics": {},
    }
    for name in ("rule_winner", "best_of_12"):
        record = {
            **base,
            "id": str(uuid.uuid4()),
            "name": name,
            "version": f"placement-study-1:{name}:x",
        }
        with (
            get_sessionmaker()() as session,
            pytest.raises(ValueError, match="only the serving cell"),
        ):
            model_registry.import_record(session, record)

    config = Config(str(Path(__file__).resolve().parents[1] / "backend" / "alembic.ini"))
    command.downgrade(config, "0007")
    ids = {
        name: uuid.uuid4() for name in ("rule_winner", "best_of_12", "overall", "serving_choice")
    }
    with get_sessionmaker()() as session:
        for name, rid in ids.items():
            session.execute(
                text(
                    "INSERT INTO model_registry (id, name, task, version, hyperparams, "
                    "dataset_name, data_fingerprint, synthetic, data_gate_status, "
                    "data_provenance, metrics, status) VALUES (:id, :name, "
                    "'placement_selection', :version, '{}', 'd', :fp, true, 'passed', "
                    "'synthetic', '{}', :status)"
                ),
                {
                    "id": rid,
                    "name": name,
                    "version": f"placement-study-1:{name}:x",
                    "fp": "0" * 64,
                    "status": "production" if name == "rule_winner" else "candidate",
                },
            )
        session.commit()
    command.upgrade(config, "head")
    models = {m["name"]: m for m in api.get(f"{API}/admin/models", headers=VIEWER).json()}
    assert set(models) == set(ids)  # no row deleted
    for name in ("rule_winner", "best_of_12", "overall"):
        assert models[name]["status"] == "retired"
        assert models[name]["retirement"]["reason"] == "removed by project decision"
    assert models["rule_winner"]["retirement"]["previous_status"] == "production"
    assert models["serving_choice"]["status"] == "candidate"
    candidates = api.get(f"{API}/admin/models/candidates", headers=VIEWER).json()
    assert [c["name"] for c in candidates] == ["serving_choice"]
    refused = api.post(f"{API}/admin/models/{ids['best_of_12']}/promote", headers=EDITOR)
    assert refused.status_code == 409
