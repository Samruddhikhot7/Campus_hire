from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml.parsing.pipeline import ParserConfig
from ml.service import SimilarityResources, create_app
from ml.similarity.combine import EQUAL
from ml.skills.taxonomy import load_taxonomy
from tests.conftest import fixture_bytes
from tests.test_similarity import POSTING, HashEmbedding

TAXONOMY = load_taxonomy(Path(__file__).parent / "fixtures" / "FIXTURE_taxonomy.csv")


@pytest.fixture
def ml() -> Iterator[TestClient]:
    resources = SimilarityResources(embedder=HashEmbedding(), lexical=None, weights=EQUAL)
    with TestClient(create_app(ParserConfig(), similarity_resources=resources)) as client:
        yield client


def _push(client: TestClient) -> str:
    response = client.put("/taxonomy", json=TAXONOMY.to_payload())
    assert response.status_code == 200, response.text
    return str(response.json()["version"])


def test_ml_service_healthz() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["taxonomy_version"] is None


def test_taxonomy_round_trip(ml: TestClient) -> None:
    assert ml.get("/taxonomy").json() == {"version": None}
    version = _push(ml)
    assert version == TAXONOMY.version
    assert ml.get("/taxonomy").json() == {"version": version}


def test_invalid_taxonomy_is_422(ml: TestClient) -> None:
    response = ml.put("/taxonomy", json={"skills": [{"canonical_name": "X"}]})
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_taxonomy"


def test_stale_version_is_409(ml: TestClient) -> None:
    body = {"taxonomy_version": "tax-old", "text": "Python"}
    assert ml.post("/extract-skills", json=body).json()["code"] == "taxonomy_out_of_date"
    response = ml.post("/parse?file_type=txt&taxonomy_version=tax-old", content=b"FIXTURE")
    assert response.status_code == 409


def test_parse_matches_skills_with_taxonomy(ml: TestClient) -> None:
    version = _push(ml)
    data = fixture_bytes("FIXTURE_resume.txt")
    without = ml.post("/parse?file_type=txt", content=data).json()
    with_tax = ml.post(f"/parse?file_type=txt&taxonomy_version={version}", content=data).json()
    assert without["skills"] == []
    assert with_tax["skills"]
    assert with_tax["skill_matcher"].endswith(version)
    assert all("@" not in s["evidence"] for s in with_tax["skills"])


def test_extract_and_match(ml: TestClient) -> None:
    version = _push(ml)
    proposals = ml.post("/extract-skills", json={"taxonomy_version": version, "text": POSTING})
    assert proposals.status_code == 200
    skills = [
        {
            "canonical_name": p["skill"],
            "weight": p["weight"],
            "requirement_type": p["requirement_type"],
        }
        for p in proposals.json()["proposals"]
    ]
    body = {
        "taxonomy_version": version,
        "resume_sections": [{"section_type": "skills", "text": "Python and SQL"}],
        "posting_text": POSTING,
        "posting_skills": skills,
    }
    result = ml.post("/match", json=body).json()
    assert result["method"] == "layered:coverage+tfidf+semantic"
    assert result["weights_validated"] is False
    assert result["signals"]["coverage"]["score"] > 0
    assert result["model_version"].startswith("sim-1|taxonomy-matcher-1:")
