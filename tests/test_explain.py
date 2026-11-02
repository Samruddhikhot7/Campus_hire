"""Explanations (ml/explain) on the TINY FIXTURE: section SHAP through the real serving pipeline
(efficiency, masking, stability), the companion model and its fidelity, the methods for other
model types, the wording, and the ml-service endpoint. FIXTURE data only.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

from ml.data import synthetic_ubs as su
from ml.explain import build, methods
from ml.explain import sections as sec
from ml.explain import serve as xs
from ml.explain.section_shap import explain_sections, section_game
from ml.placement_study import select
from ml.placement_study import serve as study_serve
from ml.role_study import representations as rs
from ml.similarity.embedding import CachedEmbedding
from tests import test_placement_study as tps

EIGHT_SECTIONS = """[NAME]
FIXTURE student | Computer Engineering
Education
FIXTURE Institute | B.E. Computer Engineering | CGPA: 8.4/10
Technical Skills
Python, SQL, Docker, React, machine learning
Languages: C, C++
Key Projects (2024-26)
Library system | Python, SQL
Crowd counting with deep learning | Python, PyTorch
Internship Experience
Software intern, FIXTURE Labs, 3 months, built REST APIs
Certifications
AWS Cloud Practitioner (FIXTURE)
Achievements
Winner, FIXTURE hackathon; class representative
Coding Profiles
LeetCode 400 problems solved; CodeChef 3-star
Hobbies
Chess, cricket
"""
EMBEDDING_NAMES = re.compile(r"\b(dim(ension)?|svd|pca|component|embedding)[ _#-]?\d+", re.I)


@pytest.fixture(scope="module")
def candidates(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The serving cell and, in folders of their own, the serving cell as it would be if
    serving.cell were changed to a structured or a TF-IDF linear model (one per method)."""
    tmp = tmp_path_factory.mktemp("explain")
    rs.register_resource("bert", CachedEmbedding(tps.CountingEmbedding()))
    cfg = tps.cfg_for(tmp, explain={"global_n": 12, "stability_n": 3})
    train, validation, test, info = su.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    name = next(iter(info.datasets))
    cfg["_dataset_name"], cfg["_fingerprint"] = name, info.datasets[name]["sha256"]
    frames = {"train": train, "validation": validation, "test": test}
    arms = {
        "section_shap": (
            "tfidf_bert__random_forest",
            {"max_features": "sqrt", "min_samples_leaf": 1},
        ),
        "structured_shap": ("structured__logreg", {"C": 1.0}),
        "tfidf_linear": ("tfidf__logreg", {"C": 1.0}),
    }
    outs = {}
    for method, (arm, params) in arms.items():
        cfg_m = {**cfg, "output_dir": str(tmp / method), "serving": {"cell": arm}}
        result = {"params": params, "validation": {"pr_auc": None}}
        select.finalize(arm, frames, cfg_m, result, None, tmp / method / "models")
        build.build(cfg_m, frames)
        outs[method] = tmp / method
    yield {"cfg": cfg, "frames": frames, "outs": outs, "out": outs["section_shap"]}
    rs.RESOURCES.clear()


def _load(c: dict[str, Any], method: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    out = c["outs"][method]
    record = json.loads((out / "models" / "registry_serving_choice.json").read_text())
    artifact = study_serve.load(out, record["artifact_uri"], record["artifact_sha256"])
    e = record["metrics"]["explanation"]
    return record, artifact, xs.load(out, e["artifact_uri"], e["artifact_sha256"])


def _predict(artifact: dict[str, Any]) -> Any:
    return lambda rows: np.asarray(artifact["pipeline"].predict_proba(list(rows)))[:, 1]


def _record(c: dict[str, Any], text: str | None = None) -> dict[str, Any]:
    r = dict(c["frames"]["validation"].records[0])
    return {**r, "model_text": text} if text is not None else r


# ----------------------------------------------------------------------------- sections


def test_split_owns_every_line_and_composes_back_exactly() -> None:
    s = sec.split(EIGHT_SECTIONS)
    assert s.players == list(sec.PLAYERS)  # all 8, in the fixed order
    assert sec.compose(s, sec.PLAYERS) == EIGHT_SECTIONS
    assert sec.compose(s, []) == ""
    owners = dict(zip((ln.strip() for ln in s.lines), s.owners, strict=True))
    assert owners["Key Projects (2024-26)"] == "projects"
    assert owners["Languages: C, C++"] == "skills"  # an inline list, not a heading
    assert owners["LeetCode 400 problems solved; CodeChef 3-star"] == "coding_profiles"
    assert owners["[NAME]"] == "other"
    assert owners["Software intern, FIXTURE Labs, 3 months, built REST APIs"] == "internships"


def test_a_masked_section_is_absent_from_the_text_the_model_sees(
    candidates: dict[str, Any],
) -> None:
    _, artifact, _ = _load(candidates, "section_shap")
    seen: list[str] = []

    def recording(rows: Any) -> np.ndarray:
        seen.extend(str(r["model_text"]) for r in rows)
        return np.asarray(_predict(artifact)(rows))

    record = _record(candidates, EIGHT_SECTIONS)
    explain_sections(recording, record, max_evals=64, seed=0)
    full = sec.split(EIGHT_SECTIONS)
    lines_of = {
        p: [ln for ln, o in zip(full.lines, full.owners, strict=True) if o == p]
        for p in sec.PLAYERS
    }
    assert "" in seen  # the baseline: the empty résumé
    assert len(set(seen)) > 8
    for text in seen:
        present = sec.split(text).players if text else []
        for player in sec.PLAYERS:
            if player not in present:
                assert not any(line in text for line in lines_of[player]), (player, text)
    # The pipeline itself reads only model_text: the masked text is what it embeds.
    players, value, _ = section_game(_predict(artifact), record)
    without_projects = np.array([[p != "projects" for p in players]], dtype=float)
    expected = sec.compose(full, [p for p in players if p != "projects"])
    assert "Library system" not in expected
    assert value(without_projects)[0] == pytest.approx(
        _predict(artifact)([{**record, "model_text": expected}])[0], abs=1e-12
    )


def test_efficiency_in_the_exact_case(candidates: dict[str, Any]) -> None:
    _, artifact, _ = _load(candidates, "section_shap")
    record = _record(candidates)
    result = explain_sections(_predict(artifact), record, exact_max_sections=6)
    assert 1 <= len(result["players"]) <= 6
    assert result["algorithm"].startswith("exact Shapley values")
    total = result["baseline"] + sum(result["contributions"].values())
    assert abs(total - result["output"]) <= 1e-6
    # The output is the serving pipeline's real calibrated probability for the résumé.
    assert result["output"] == pytest.approx(_predict(artifact)([record])[0], abs=1e-12)
    assert result["baseline"] == pytest.approx(
        _predict(artifact)([{**record, "model_text": ""}])[0], abs=1e-12
    )


def test_permutation_is_additive_and_its_ranking_is_stable_across_seeds(
    candidates: dict[str, Any],
) -> None:
    _, artifact, _ = _load(candidates, "section_shap")
    record = _record(candidates, EIGHT_SECTIONS)
    runs = [explain_sections(_predict(artifact), record, max_evals=64, seed=s) for s in range(5)]
    assert all(r["algorithm"].startswith("shap.PermutationExplainer") for r in runs)
    assert all(r["additivity_gap"] <= 1e-6 for r in runs)
    vectors = [np.array([r["contributions"][p] for p in sec.PLAYERS]) for r in runs]
    rhos = [float(spearmanr(vectors[0], v).statistic) for v in vectors[1:]]
    # 8 sections and 64 evaluations: the ranking is moderately stable on this FIXTURE model
    # (observed 0.6 to 0.93); the build reports the stability measured on the real study.
    assert min(rhos) >= 0.5
    assert float(np.mean(rhos)) >= 0.6


# ----------------------------------------------------------------------------- serving


def test_serving_explanation_and_companion_fidelity(candidates: dict[str, Any]) -> None:
    record, artifact, bundle = _load(candidates, "section_shap")
    assert bundle["method"] == "section_shap"
    out = xs.explain(artifact, bundle, _record(candidates, EIGHT_SECTIONS))
    assert out["data_provenance"] == "synthetic"
    assert out["banner"].startswith("SIMULATION: synthetic data")
    primary = out["primary"]
    assert {i["section"] for i in primary["contributions"]} == set(sec.PLAYERS)
    assert primary["sentences"][-1] == methods.SIMULATED_NOTE
    assert any("is associated with" in t for t in primary["sentences"])
    assert "not reasons tied to particular words" in primary["note"]
    assert primary["global"]["n"] == 12
    companion = out["companion"]
    fidelity = record["metrics"]["explanation"]["fidelity"]
    assert (
        companion["label"]
        == f"explained by a companion model, fidelity = {fidelity['spearman']:.2f}"
    )
    assert fidelity["kind"] == "companion"
    assert fidelity["split"] == "validation"
    assert -1 <= fidelity["spearman"] <= 1
    assert 0 <= fidelity["label_agreement"] <= 1
    assert len(companion["top_positive"]) <= 5
    assert len(companion["top_negative"]) <= 5
    assert companion["sentences"][-1] == methods.SIMULATED_NOTE
    for item in companion["top_positive"] + companion["top_negative"]:
        assert item["value"]  # the student's own value
        if item["academic"]:
            assert "as stated on your résumé" in item["label"]


def test_no_explanation_names_an_embedding_dimension(candidates: dict[str, Any]) -> None:
    for method in ("section_shap", "structured_shap", "tfidf_linear"):
        _, artifact, bundle = _load(candidates, method)
        text = json.dumps(xs.explain(artifact, bundle, _record(candidates, EIGHT_SECTIONS)))
        assert not EMBEDDING_NAMES.search(text), method
        assert "svd" not in text.casefold()
        assert "pca" not in text.casefold()


def test_methods_for_other_serving_types(candidates: dict[str, Any]) -> None:
    assert methods.choose_method("tfidf_bert__random_forest") == "section_shap"
    assert methods.choose_method("word2vec__logreg") == "section_shap"
    assert methods.choose_method("hybrid__logreg") == "section_shap"
    assert methods.choose_method("tfidf__logreg") == "tfidf_linear"
    assert methods.choose_method("tfidf__svc", {"kernel": "linear"}) == "tfidf_linear"
    assert methods.choose_method("tfidf__svc", {"kernel": "rbf"}) == "section_shap"
    assert methods.choose_method("structured__gradient_boosting") == "structured_shap"

    record = _record(candidates, EIGHT_SECTIONS)
    rec, artifact, bundle = _load(candidates, "structured_shap")
    assert rec["metrics"]["explanation"]["fidelity"]["kind"] == "exact"
    out = xs.explain(artifact, bundle, record)
    assert out["companion"] is None
    primary = out["primary"]
    assert primary["algorithm"] == "shap.LinearExplainer"
    assert primary["sentences"][-1] == methods.SIMULATED_NOTE
    clf = study_serve.raw_classifier(artifact["pipeline"]).estimator
    X = artifact["pipeline"][:-1].transform([record])
    from ml.explain import structured as st

    base, values = st.linear_shap(clf, np.asarray(X), bundle["background"])
    assert base + values.sum() == pytest.approx(float(clf.decision_function(X)[0]), abs=1e-6)

    _, artifact, bundle = _load(candidates, "tfidf_linear")
    out = xs.explain(artifact, bundle, record)
    p = out["primary"]
    assert p["method"] == "tfidf_linear"
    items = p["top_positive"] + p["top_negative"]
    assert all(i["feature"].startswith("term: ") for i in items)
    full = st.tfidf_linear(
        artifact["pipeline"], study_serve.raw_classifier(artifact["pipeline"]).estimator, record
    )
    assert full["baseline"] + sum(full["contributions"].values()) == pytest.approx(
        full["output"], abs=1e-9
    )


def test_ml_service_explains_with_the_registered_bundle(
    candidates: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from ml.parsing.pipeline import ParserConfig
    from ml.service import create_app

    record, _, _ = _load(candidates, "section_shap")
    monkeypatch.setenv("PLACEMENT_STUDY_MODEL_DIR", str(candidates["out"]))
    e = record["metrics"]["explanation"]
    body = {
        "artifact_uri": record["artifact_uri"],
        "artifact_sha256": record["artifact_sha256"],
        "explainer_uri": e["artifact_uri"],
        "explainer_sha256": e["artifact_sha256"],
        "record": _record(candidates),
    }
    ml = TestClient(create_app(ParserConfig()))
    out = ml.post("/placement/explain", json=body)
    assert out.status_code == 200, out.text
    assert out.json()["method"] == "section_shap"
    wrong = ml.post("/placement/explain", json={**body, "explainer_sha256": "0" * 64})
    assert wrong.status_code == 404
