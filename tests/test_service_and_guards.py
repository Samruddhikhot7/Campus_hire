"""ml-service authentication and pinning, the response guard, the study endpoints' readers and
the real-dataset adapter. FIXTURE data only; no database."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.guards import violations
from app.core.problems import ProblemError
from app.services import admin_reports
from ml.curation import college_adapter as adapter
from ml.parsing.pipeline import ParserConfig
from ml.service import SimilarityResources, create_app
from ml.similarity.combine import EQUAL
from ml.skills.taxonomy import load_taxonomy
from tests.test_similarity import HashEmbedding

FIXTURES = Path(__file__).parent / "fixtures"
SHA = "0" * 64


def ml_client(monkeypatch: pytest.MonkeyPatch, **env: str) -> TestClient:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    resources = SimilarityResources(embedder=HashEmbedding(), lexical=None, weights=EQUAL)
    return TestClient(create_app(ParserConfig(), similarity_resources=resources))


def test_ml_service_needs_the_service_key(monkeypatch: pytest.MonkeyPatch) -> None:
    with ml_client(monkeypatch, ML_SERVICE_API_KEY="FIXTURE-key") as client:
        assert client.get("/healthz").status_code == 200  # the health check stays open
        assert client.get("/taxonomy").status_code == 401
        assert client.get("/taxonomy", headers={"X-Service-Key": "wrong"}).status_code == 401
        assert client.get("/taxonomy", headers={"X-Service-Key": "FIXTURE-key"}).status_code != 401


def test_canonical_routes_and_the_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVING_MODEL_URI", "models/pinned.joblib")
    monkeypatch.setenv("SERVING_MODEL_SHA256", "1" * 64)
    from ml.placement_study import serve

    monkeypatch.setattr(serve, "load", lambda *a: {})  # the warm start (nothing to load here)
    with ml_client(monkeypatch) as client:
        paths = {r.path for r in client.app.routes}  # type: ignore[attr-defined]
        assert {"/embed", "/match", "/predict", "/explain", "/recommend"} <= paths
        body = {"artifact_uri": "models/other.joblib", "artifact_sha256": SHA, "record": {}}
        refused = client.post("/predict", json=body)
        assert refused.status_code == 409
        assert refused.json()["code"] == "model_not_pinned"


def test_guard_finds_missing_provenance_and_forbidden_keys() -> None:
    assert violations({"model_version": "x"}) == ["$: model_version without data_provenance"]
    assert violations({"model_version": "x", "data_provenance": "synthetic"}) == []
    assert violations([{"model_version": "x"}]) == ["$[0]: model_version without data_provenance"]
    nested = {"stages": {"predict": {"payload": {"model_version": "x"}}}}
    assert violations(nested) == ["$.stages.predict.payload: model_version without data_provenance"]
    assert violations({"pin": {"model_version": "bert"}}) == []  # metadata, not a response model
    assert violations({"a": [{"Region": 1}]}, frozenset({"region"})) == [
        "$.a[0].Region: forbidden key"
    ]


def study_dir(tmp_path: Path) -> str:
    banner = "SIMULATION: synthetic data, labels are simulated, not real placements"
    (tmp_path / "summary.json").write_text(
        json.dumps({"data_provenance": "synthetic", "banner": banner, "arms": {"a1": {}, "b1": {}}})
    )
    pair = {"a": "a1", "b": "b1", "pr_auc": {"difference": 0.1, "ci95": [0.0, 0.2], "p": 0.1}}
    (tmp_path / "comparison_matrix.json").write_text(
        json.dumps(
            {"data_provenance": "synthetic", "banner": banner, "scenario": "a", "pairs": [pair]}
        )
    )
    (tmp_path / "a1").mkdir()
    (tmp_path / "a1" / "cell.json").write_text(json.dumps({"learning_curve": [{"fraction": 1.0}]}))
    (tmp_path / "a1" / "curves.json").write_text(json.dumps({"roc": []}))
    (tmp_path / "report.md").write_text("# FIXTURE report\n")
    return str(tmp_path)


def test_study_readers(tmp_path: Path) -> None:
    d = study_dir(tmp_path)
    flipped = admin_reports.compare(d, "b1", "a1")
    assert flipped["pr_auc"]["difference"] == pytest.approx(-0.1)
    assert flipped["pr_auc"]["ci95"] == [-0.2, 0.0]
    assert admin_reports.cell(d, "a1")["data_provenance"] == "synthetic"
    with pytest.raises(ProblemError):
        admin_reports.cell(d, "../summary.json")  # only arms of the study
    assert admin_reports.learning_curves(d)["arms"]["a1"] == [{"fraction": 1.0}]
    assert admin_reports.report(d)["report"].startswith("# FIXTURE")
    assert admin_reports.compare_matrix(d)["banner"].startswith("SIMULATION")


def test_college_adapter_maps_and_masks(tmp_path: Path) -> None:
    taxonomy = load_taxonomy(FIXTURES / "FIXTURE_taxonomy.csv")
    row = {
        "resume_id": "FIXTURE1",
        "text_masked": (FIXTURES / "FIXTURE_resume.txt").read_text(),
        "cgpa_self_reported": "8.1",
        "field_of_study": "Computer Engineering",
        "end_year": 2026,
        "projects": [{"name": "FIXTURE", "technologies": ["python"]}],
        "skills": ["python", "sql", "not a skill"],
        "n_internships": 2,
        "ubs_placed": 1,
    }
    text, items, skills, ok = adapter.to_inputs(row, adapter.skill_lookup(taxonomy))
    assert ok
    assert "fixturova" not in text.casefold()  # name and its handle masked
    assert "@" not in text
    education = items[0]["data"]["fields"]
    assert education == {
        "cgpa": {"value": 8.1},
        "branch": {"value": "Computer Engineering"},
        "graduation_year": {"value": 2026},
    }
    assert [i["item_type"] for i in items].count("internship") == 2
    assert [name for name, _ in skills] == ["Python", "SQL"]  # unknown skills are dropped
    assert adapter.labelled_placed(row) is True
    (tmp_path / "records.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "dataset.json").write_text(json.dumps({"synthetic": False, "name": "FIXTURE"}))
    reg = adapter.registration(tmp_path)
    assert (reg["provenance"], reg["n_records"]) == ("real", 1)
    (tmp_path / "dataset.json").write_text(json.dumps({"synthetic": True}))
    with pytest.raises(adapter.AdapterError):
        adapter.registration(tmp_path)


def test_ml_service_is_private_in_compose() -> None:
    """No published port, only internal networks, and the service key is required to start."""
    import yaml

    compose = yaml.safe_load((Path(__file__).parents[1] / "docker-compose.yml").read_text())
    service = compose["services"]["ml-service"]
    assert "ports" not in service
    assert service["networks"] == ["ml_internal"]
    assert compose["networks"]["ml_internal"]["internal"] is True
    assert service["environment"]["ML_SERVICE_API_KEY"].startswith("${ML_SERVICE_API_KEY:?")
    published = {name for name, s in compose["services"].items() if s.get("ports")}
    assert published <= {"api", "web"}  # the public edge only
    ml_peers = {n for n, s in compose["services"].items() if "ml_internal" in s.get("networks", [])}
    assert "web" not in ml_peers  # the browser-facing service never reaches the ml-service


def test_api_client_sends_the_service_key(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from app.core.config import Settings
    from app.services.ml_client import HttpMlClient

    seen: list[urllib.request.Request] = []

    class Reply:
        def __enter__(self) -> "Reply":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            return b"{}"

    def urlopen(request: urllib.request.Request, timeout: float) -> Reply:
        seen.append(request)
        return Reply()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, ml_service_url="http://ml-service:8001", ml_service_api_key="FIXTURE-key"
    )
    HttpMlClient(settings)._send("GET", "/healthz", b"", "application/json")
    assert seen[0].get_header("X-service-key") == "FIXTURE-key"
