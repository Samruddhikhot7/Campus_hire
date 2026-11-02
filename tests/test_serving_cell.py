"""The registered serving_choice artifact of the SIMULATION study reproduces the study's
validation probabilities. Local only: it needs the simulated dataset, the study outputs and the
cached BERT embeddings (data/ and results/ are gitignored), so it runs with
RUN_SIMULATION_DATA=1. tests/test_placement_study.py runs the same check on the TINY FIXTURE.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results" / "placement_study"
REGISTRY = STUDY / "models" / "registry_serving_choice.json"

pytestmark = pytest.mark.skipif(
    not REGISTRY.is_file() or os.environ.get("RUN_SIMULATION_DATA") != "1",
    reason="needs the local simulation study outputs; RUN_SIMULATION_DATA=1",
)


def test_serving_artifact_reproduces_50_study_validation_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ml.data import synthetic_ubs
    from ml.placement_study import serve
    from ml.role_study.representations import RESOURCES

    monkeypatch.chdir(REPO)  # the artifact's BERT model and cache paths are repository-relative
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    record = json.loads(REGISTRY.read_text())
    RESOURCES.clear()
    serve._load.cache_clear()
    try:
        artifact = serve.load(STUDY, record["artifact_uri"], record["artifact_sha256"])
        _, validation, _, _ = synthetic_ubs.load(provenance="synthetic")
        idx = np.sort(np.random.default_rng(0).choice(len(validation), 50, replace=False))
        records = [validation.records[i] for i in idx]
        assert [artifact["validation_ids"][i] for i in idx] == [validation.ids[i] for i in idx]
        pipeline = artifact["pipeline"]
        raw = serve.raw_classifier(pipeline).predict_proba(pipeline[:-1].transform(records))[:, 1]
        study = np.load(STUDY / "tfidf_bert__random_forest" / "scores.npz")["validation"][idx]
        assert np.max(np.abs(raw - study)) <= 1e-6
        calibrated = pipeline.predict_proba(records)[:, 1]
        assert np.max(np.abs(calibrated - artifact["validation_probabilities"][idx])) <= 1e-6
        assert (
            artifact["embedding_model"]["revision"]
            == (REPO / "data/models/hf/bert-base-uncased/REVISION").read_text().strip()
        )
    finally:
        RESOURCES.clear()
        serve._load.cache_clear()
