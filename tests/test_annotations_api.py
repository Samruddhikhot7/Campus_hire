"""Annotation tool, agreement report, exports, college résumé loading and the experiments
screen's API, against live postgres (make test-integration). FIXTURE data only."""

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models import Resume
from app.db.session import get_sessionmaker
from app.services import annotations as svc
from app.services import college_resumes, experiments
from ml.role_study.register import register
from tests.conftest import requires_services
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
from tests.test_resumes_api import API, InProcessParseClient

pytestmark = [pytest.mark.integration, requires_services]

SECOND_EDITOR = {"X-Dev-Admin-Id": str(uuid.UUID(int=0xE3)), "X-Dev-Role": "admin_editor"}
ROLE_LABEL = {"roles": ["backend", "data_ml"], "primary": "backend"}


def save(api: TestClient, headers: dict[str, str], **body: Any) -> Any:
    return api.post(f"{API}/admin/annotations", json=body, headers=headers)


def test_role_labels_are_saved_per_annotator(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    config = api.get(f"{API}/admin/annotations/config", headers=VIEWER).json()
    assert config["roles"] == get_settings().annotation_role_families
    assert api.get(f"{API}/admin/annotations/config").status_code == 403  # students

    viewer = save(api, VIEWER, task="role_labels", resume_id=rid, label=ROLE_LABEL)
    assert viewer.status_code == 403
    first = save(api, EDITOR, task="role_labels", resume_id=rid, label=ROLE_LABEL)
    assert first.status_code == 200, first.text
    again = save(api, EDITOR, task="role_labels", resume_id=rid, label={"roles": ["backend"]})
    assert again.json()["id"] == first.json()["id"]  # replaced, not duplicated
    assert again.json()["label"] == {"roles": ["backend"], "primary": None}

    items = api.get(f"{API}/admin/annotations/resumes", headers=SECOND_EDITOR).json()
    assert items[0]["n_annotators"] == 1
    assert items[0]["mine"] is None  # another annotator's label is never shown
    one = api.get(f"{API}/admin/annotations/resumes/{rid}", headers=EDITOR).json()
    assert one["mine"] == {"roles": ["backend"], "primary": None}
    assert "[NAME]" in one["text_masked"]
    assert "Fixturova" not in one["text_masked"]


@pytest.mark.parametrize(
    ("label", "code"),
    [
        ({"roles": ["astronaut"]}, "unknown_role"),
        ({"roles": ["backend"], "primary": "mobile"}, "invalid_label"),
        ({"roles": "backend"}, "invalid_label"),
    ],
)
def test_invalid_role_labels(api: TestClient, label: dict[str, Any], code: str) -> None:
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    response = save(api, EDITOR, task="role_labels", resume_id=rid, label=label)
    assert response.status_code == 422
    assert response.json()["code"] == code


def test_fit_ratings_and_agreement(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    pid = create_posting(api)["posting_id"]
    assert (
        save(api, EDITOR, task="fit_rating", resume_id=rid, label={"rating": 5}).status_code == 422
    )
    bad = save(api, EDITOR, task="fit_rating", resume_id=rid, posting_id=pid, label={"rating": 6})
    assert bad.status_code == 422
    for headers, rating in ((EDITOR, 5), (SECOND_EDITOR, 2)):
        ok = save(
            api, headers, task="fit_rating", resume_id=rid, posting_id=pid, label={"rating": rating}
        )
        assert ok.status_code == 200, ok.text
    save(api, EDITOR, task="role_labels", resume_id=rid, label=ROLE_LABEL)
    save(
        api,
        SECOND_EDITOR,
        task="role_labels",
        resume_id=rid,
        label={"roles": ["backend"], "primary": "backend"},
    )

    report = api.get(f"{API}/admin/annotations/agreement", headers=VIEWER).json()
    flagged = report["role_labels"]["flagged"]
    assert [f["resume_id"] for f in flagged] == [rid]
    assert flagged[0]["disputed_roles"] == ["data_ml"]
    assert report["fit_ratings"]["flagged"][0]["spread"] == 3
    assert report["fit_ratings"]["n_raters"] == 2

    with get_sessionmaker()() as session:
        ratings = svc.export_ratings(session, get_settings())
        roles = svc.export_roles(session, get_settings())
    assert ratings["synthetic"] is False
    assert {r["rating"] for r in ratings["ratings"]} == {2, 5}
    record = roles["records"][0]
    assert record["roles"] == ["backend"]  # both annotators chose backend; data_ml only one
    assert record["primary_role"] == "backend"
    assert "Fixturova" not in record["text_masked"]


def test_exports_register_as_datasets(api: TestClient, tmp_path: Path) -> None:
    import_fixture_taxonomy(api)
    rid = parsed_resume(api)
    save(api, EDITOR, task="role_labels", resume_id=rid, label=ROLE_LABEL)
    save(api, SECOND_EDITOR, task="role_labels", resume_id=rid, label=ROLE_LABEL)
    with get_sessionmaker()() as session:
        bundle = svc.export_roles(session, get_settings())
    dataset = register("role_labels", bundle, tmp_path / "role_labels", "FIXTURE consent")
    manifest = json.loads((dataset / "dataset.json").read_text())
    assert manifest["synthetic"] is False
    assert manifest["roles"] == get_settings().annotation_role_families
    assert manifest["n_records"] == 1


def test_college_records_load_as_parsed_resumes(api: TestClient) -> None:
    import_fixture_taxonomy(api)
    records = [
        {"resume_id": "RES9001", "text_masked": "[NAME]\nSKILLS\nPython, SQL\nFIXTURE record."},
        {"resume_id": "RES9002", "text_masked": "[NAME]\nSKILLS\nReact\nFIXTURE record."},
    ]
    with get_sessionmaker()() as session:
        first = college_resumes.load(session, records, "fixture_college", InProcessParseClient())
        second = college_resumes.load(session, records, "fixture_college", InProcessParseClient())
        refs = set(session.scalars(select(Resume.external_ref)))
    assert first["loaded"] == 2
    assert second["skipped_existing"] == 2
    assert refs == {"fixture_college:RES9001", "fixture_college:RES9002"}
    items = api.get(f"{API}/admin/annotations/resumes", headers=EDITOR).json()
    assert [i["external_ref"] for i in items] == sorted(r for r in refs if r)


def test_experiment_results_import_and_list(api: TestClient, tmp_path: Path) -> None:
    from ml.role_study import representations, run
    from tests.test_role_study import (
        FixtureHashEmbedding,
        FixtureWordVectors,
        register_fixture,
        small_config,
    )

    representations.register_resource("word2vec", FixtureWordVectors())
    representations.register_resource("bert", FixtureHashEmbedding())
    register_fixture(tmp_path / "data")
    cfg = small_config(
        tmp_path,
        tasks=["multilabel"],
        cv={"repeats": 1, "folds": 3, "inner_folds": 2},
        representations={"main": ["tfidf"], "extra": []},
        classifiers={"main": ["logreg"]},
    )
    run.run(cfg)
    representations.RESOURCES.clear()
    bundle = json.loads((tmp_path / "out" / "results.json").read_text())
    with get_sessionmaker()() as session:
        out = experiments.import_results(session, bundle)
        experiments.import_results(session, bundle)  # again: replaces, no duplicate
    assert out["cells"] == len(bundle["cells"])
    runs = api.get(f"{API}/admin/experiments", headers=VIEWER).json()
    assert len(runs) == 1
    cells = runs[0]["cells"]
    f1 = next(c for c in cells if c["metric"] == "macro_f1" and c["arm"] == "main")
    assert f1["ci_low"] is not None
    assert runs[0]["summary"]["tasks"][0]["comparison"]["verdict"]
    assert api.get(f"{API}/admin/experiments").status_code == 403

    synthetic = json.loads(json.dumps(bundle))
    synthetic["run"]["synthetic"] = True
    with get_sessionmaker()() as session, pytest.raises(experiments.ImportRefusedError):
        experiments.import_results(session, synthetic)
    shutil.rmtree(tmp_path / "out")


def test_college_load_needs_a_taxonomy(api: TestClient) -> None:
    with get_sessionmaker()() as session, pytest.raises(college_resumes.LoadRefusedError):
        college_resumes.load(
            session, [{"resume_id": "RES9", "text_masked": "x"}], "fx", InProcessParseClient()
        )
