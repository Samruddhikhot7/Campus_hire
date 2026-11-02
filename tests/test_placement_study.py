"""The placement study on the TINY FIXTURE (tests/fixtures/FIXTURE_placement_study, invented
résumés): loader and manifest, masking, scenarios, leakage, threshold, test-once, selection,
widening, provenance on every artifact, and the whole study end to end (well under 2 minutes).
"""

import builtins
import csv
import io
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.curation.college_import import write_manifest
from ml.data import synthetic_ubs as su
from ml.datasets import DatasetRefusedError
from ml.placement_study import cells as cl
from ml.placement_study import metrics as pm
from ml.placement_study import report, run, select
from ml.placement_study.features import StructuredFeatures
from ml.role_study import representations as rs
from tests.test_role_study import FixtureHashEmbedding, FixtureWordVectors

FIXTURE = Path(__file__).parent / "fixtures" / "FIXTURE_placement_study"
REPO = Path(__file__).resolve().parents[1]


def register(tmp: Path) -> tuple[Path, Path]:
    dirs = []
    for part in ("train", "test"):
        d = tmp / f"ubs_{part}"
        shutil.copytree(FIXTURE / part, d)
        write_manifest(
            d,
            "FIXTURE_records.json",
            name=f"fixture_ubs_{part}",
            consent_basis="synthetic: no persons",
            label_definition="FIXTURE",
        )
        manifest = json.loads((d / "dataset.json").read_text())
        manifest.update(synthetic=True, provenance="synthetic")
        (d / "dataset.json").write_text(json.dumps(manifest))
        dirs.append(d)
    return dirs[0], dirs[1]


def cfg_for(tmp: Path, **overrides: Any) -> dict[str, Any]:
    train_dir, test_dir = (
        register(tmp) if not (tmp / "ubs_train").exists() else (tmp / "ubs_train", tmp / "ubs_test")
    )
    small = {
        "output_dir": str(tmp / "out"),
        "data": {"train_dir": str(train_dir), "test_dir": str(test_dir)},
        "skills_min_df": 2,
        "representations": {"svd_components": 16, "pca_components": 8},
        "grids": {
            "logreg": {"C": [0.1, 1.0, 10.0]},
            "random_forest": {"max_features": ["sqrt"], "min_samples_leaf": [1, 3]},
            "svc": [{"kernel": ["linear"], "C": [0.1, 1.0]}],
            "gradient_boosting": {"learning_rate": [0.1], "max_leaf_nodes": [15]},
        },
        "random_forest": {"n_estimators": 15},
        "bootstrap": {"samples": 100, "validation_samples": 100},
        "calibration_interval_samples": 20,
    }
    base = run.load_config(REPO / "configs" / "placement_study.yaml", small)
    from ml.role_study.config import _merge

    return _merge(base, overrides)


@pytest.fixture(autouse=True)
def fixture_resources() -> Any:
    rs.register_resource("word2vec", FixtureWordVectors())
    rs.register_resource("bert", FixtureHashEmbedding())
    run.GUARD.calls.clear()
    yield
    rs.RESOURCES.clear()


def load(tmp: Path) -> tuple[su.Frame, su.Frame, su.Frame, Any]:
    cfg = cfg_for(tmp)
    return su.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )


# ----------------------------------------------------------------------------- loader


def test_loader_uses_the_manifest_exactly(tmp_path: Path) -> None:
    train, validation, test, info = load(tmp_path)
    assert (len(train), len(validation), len(test)) == (240, 80, 80)
    ids = train.ids + validation.ids + test.ids
    assert len(ids) == len(set(ids))  # no id in two splits
    manifest = json.loads((tmp_path / "ubs_train" / "split_manifest.json").read_text())["split"]
    for frame in (train, validation, test):
        assert {manifest[i] for i in frame.ids} == {frame.split}
    assert info.provenance == "synthetic"


def test_a_manifest_that_disagrees_is_refused(tmp_path: Path) -> None:
    cfg_for(tmp_path)
    path = tmp_path / "ubs_train" / "split_manifest.json"
    payload = json.loads(path.read_text())
    first = next(iter(payload["split"]))
    payload["split"][first] = "validation" if payload["split"][first] == "train" else "train"
    path.write_text(json.dumps(payload))
    with pytest.raises(su.ManifestError):
        load(tmp_path)


def test_synthetic_loader_refuses_real_provenance(tmp_path: Path) -> None:
    with pytest.raises(DatasetRefusedError):
        su.load(provenance="real")


@pytest.mark.skipif(
    not (REPO / "data/datasets/ubs_simulation_train/split_manifest.json").is_file()
    or os.environ.get("RUN_SIMULATION_DATA") != "1",
    reason="the simulated dataset is local only (data/ is gitignored); RUN_SIMULATION_DATA=1",
)
def test_real_simulation_files_have_17000_3000_4000_rows() -> None:
    train, validation, test, _ = su.load(provenance="synthetic")
    assert (len(train), len(validation), len(test)) == (17000, 3000, 4000)
    assert len(set(train.ids) | set(validation.ids) | set(test.ids)) == 24000


def test_audit_and_trace_files_are_never_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_for(tmp_path)
    opened: list[str] = []
    real_open, real_read_bytes, real_read_text = builtins.open, Path.read_bytes, Path.read_text

    def spy_open(file: Any, *a: Any, **k: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)

    def spy_read_bytes(self: Path) -> bytes:
        opened.append(str(self))
        return real_read_bytes(self)

    def spy_read_text(self: Path, *a: Any, **k: Any) -> str:
        opened.append(str(self))
        return real_read_text(self, *a, **k)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    monkeypatch.setattr(Path, "read_text", spy_read_text)
    load(tmp_path)
    assert opened, "the spy saw nothing"
    assert not [p for p in opened if Path(p).name in su.FORBIDDEN_FILES]


def test_no_ml_code_names_the_audit_or_trace_files_outside_the_deny_list() -> None:
    for path in (REPO / "ml").rglob("*.py"):
        text = path.read_text()
        for name in su.FORBIDDEN_FILES:
            if name in text:
                assert path.name == "synthetic_ubs.py", f"{path} names {name}"


# ----------------------------------------------------------------------------- masking


def test_name_college_school_city_never_reach_model_text_or_features(tmp_path: Path) -> None:
    train, validation, test, _ = load(tmp_path)
    truth = {t["resume_id"]: t for t in json.loads((FIXTURE / "truth.json").read_text())}
    for frame in (train, validation, test):
        for rid, r in zip(frame.ids, frame.records, strict=True):
            t = truth[rid]
            for key in ("name", "college", "school", "city"):
                assert t[key] not in r["model_text"], (rid, key)
            for part in t["name"].split():
                assert part not in r["model_text"]
            assert "@example.com" not in r["model_text"]
            assert "CGPA" in r["model_text"]  # education lines stay
            assert set(r) == {"model_text", "numeric", "categorical", "skills", "academics_stated"}
    names = StructuredFeatures(2).fit(train.records).feature_names()
    banned = ("name", "email", "phone", "college", "school", "city", "institution")
    assert not [n for n in names if any(b in n.casefold() for b in banned)]


def test_academics_come_from_the_records_own_education_block(tmp_path: Path) -> None:
    train, *_ = load(tmp_path)
    raw = json.loads((FIXTURE / "train" / "FIXTURE_records.json").read_text())["records"]
    by_id = {r["resume_id"]: r for r in raw}
    for rid, r in zip(train.ids, train.records, strict=True):
        assert r["numeric"]["cgpa"] == by_id[rid]["X"]["numeric_raw"]["cgpa"]
        assert r["categorical"]["branch"] == by_id[rid]["X"]["categorical"]["branch"]


# ----------------------------------------------------------------------------- scenarios


def test_scenarios_b_and_c_and_missing_indicators(tmp_path: Path) -> None:
    train, _, test, _ = load(tmp_path)
    stripped = su.without_academics(test)
    for r in stripped.records:
        assert r["numeric"]["cgpa"] is None
        assert r["categorical"]["branch"] is None
        assert "CGPA" not in r["model_text"]
        assert "Percentage" not in r["model_text"]
        assert "Education" not in r["model_text"]
    stressed, chosen = su.stress(test, 0.3, seed=1)
    assert len(chosen) == round(0.3 * len(test))
    assert su.stress(test, 0.3, seed=1)[1] == chosen  # seeded
    blank = [i for i, r in enumerate(stressed.records) if r["numeric"]["cgpa"] is None]
    assert len(blank) == len(chosen)
    sf = StructuredFeatures(2).fit(train.records)
    names = sf.feature_names()
    X = sf.transform(stressed.records)
    col = names.index("missing__cgpa")
    assert X[blank, col].tolist() == [1.0] * len(blank)
    assert X[:, col].sum() == len(blank)


# ----------------------------------------------------------------------------- leakage


def test_every_vectoriser_is_fitted_once_on_train_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = cfg_for(tmp_path, learning_curve=[1.0])
    train, validation, test, _ = load(tmp_path)
    frames = {"train": train, "validation": validation, "test": test}
    fits: list[frozenset[str]] = []

    class RecordingTfidf(TfidfVectorizer):
        def fit(self, raw_documents: Any, y: Any = None) -> Any:
            fits.append(frozenset(raw_documents))
            return super().fit(raw_documents, y)

        def fit_transform(self, raw_documents: Any, y: Any = None) -> Any:
            fits.append(frozenset(raw_documents))
            return super().fit_transform(raw_documents, y)

    structured_fits: list[int] = []
    original = StructuredFeatures.fit

    def recording_fit(self: StructuredFeatures, X: Any, y: Any = None) -> Any:
        structured_fits.append(len(X))
        return original(self, X, y)

    monkeypatch.setattr(rs, "TfidfVectorizer", RecordingTfidf)
    monkeypatch.setattr(StructuredFeatures, "fit", recording_fit)
    train_texts = frozenset(r["model_text"] for r in train.records)
    for name in ("tfidf__logreg", "tfidf_word2vec__svc", "structured__logreg"):
        fits.clear()
        structured_fits.clear()
        run.run_arm(name, frames, cfg, tmp_path / "out", guard=run.TestSplitGuard())
        if name.startswith("tfidf"):
            assert fits == [train_texts], name  # once, on exactly the training texts
        else:
            assert structured_fits == [len(train)]


def test_threshold_is_chosen_on_validation_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = cfg_for(tmp_path, learning_curve=[1.0])
    train, validation, test, _ = load(tmp_path)
    seen: list[np.ndarray] = []
    original = pm.best_f1_threshold

    def spy(y: np.ndarray, p: np.ndarray) -> float:
        seen.append(np.asarray(y))
        return original(y, p)

    monkeypatch.setattr(pm, "best_f1_threshold", spy)
    run.run_arm(
        "tfidf__logreg",
        {"train": train, "validation": validation, "test": test},
        cfg,
        tmp_path / "out",
        guard=run.TestSplitGuard(),
    )
    assert seen
    assert all(np.array_equal(y, validation.y) for y in seen)


def test_the_test_split_is_scored_once_per_cell_and_scenario(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, learning_curve=[1.0])
    train, validation, test, _ = load(tmp_path)
    guard = run.TestSplitGuard()
    frames = {"train": train, "validation": validation, "test": test}
    run.run_arm("tfidf__logreg", frames, cfg, tmp_path / "out", guard=guard)
    assert guard.calls == [("tfidf__logreg", "a"), ("tfidf__logreg", "b"), ("tfidf__logreg", "c")]
    with pytest.raises(RuntimeError, match="already scored"):
        run.run_arm("tfidf__logreg", frames, cfg, tmp_path / "out", guard=guard)


# ----------------------------------------------------------------------------- selection, widening


def _result(pr: float, se: float, kind: str = "cell") -> dict[str, Any]:
    return {"kind": kind, "validation": {"pr_auc": pr, "pr_auc_bootstrap_se": se}}


def test_selection_rule_with_a_deliberate_tie() -> None:
    results = {
        "tfidf_bert__svc": _result(0.62, 0.05),  # best
        "tfidf__random_forest": _result(0.60, 0.04),  # within one SE
        "tfidf__logreg": _result(0.58, 0.04),  # within one SE: logistic regression is simpler
        "word2vec__logreg": _result(0.40, 0.04),  # outside
        "structured__logreg": _result(0.50, 0.03, "reference"),  # outside (0.50 < 0.57)
        "majority": _result(0.99, 0.0, "reference"),  # a baseline: never chosen
    }
    decision = select.choose(results)
    assert decision is not None
    assert decision["best"] == "tfidf_bert__svc"
    # simplicity order: logistic regression, then SVC, then Random Forest
    assert decision["tied"] == ["tfidf__logreg", "tfidf_bert__svc", "tfidf__random_forest"]
    assert decision["winner"] == "tfidf__logreg"
    results["structured__logreg"] = _result(0.59, 0.03, "reference")
    simplest = select.choose(results)
    assert simplest is not None
    assert simplest["winner"] == "structured__logreg"  # the simplest of all
    text_only = select.choose(results, cl.TEXT_CELLS)
    assert text_only is not None
    assert text_only["winner"] == "tfidf__logreg"
    assert select.simplicity("tfidf__logreg") < select.simplicity("tfidf_bert__logreg")
    assert select.simplicity("hybrid__logreg") < select.simplicity("tfidf__svc")


def test_grid_edge_widening(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] + 0.1 * rng.normal(size=200) > 1).astype(int)
    cfg = cfg_for(tmp_path, grids={"logreg": {"C": [1e-5, 1e-4]}})  # C will want to be larger
    _, table, warnings = run.search(
        cl.arm("structured__logreg"), X[:150], y[:150], X[150:], y[150:], cfg, 0
    )
    assert warnings, "a choice on the edge must be logged"
    assert warnings[0]["edge"] in ("low", "high")
    assert "widened" in warnings[0]["action"]
    assert len(table) > 2  # the grid really grew and the new points were tried


# ----------------------------------------------------------------------------- metrics


def test_metrics_match_sklearn() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.1).astype(int)
    s = np.round(rng.random(500) + y * 0.4, 2)
    assert pm.average_precision(y, s) == pytest.approx(average_precision_score(y, s))
    assert pm.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))
    m = pm.compute(y, s, 0.8)
    assert m["accuracy_all_not_placed"] == pytest.approx(1 - y.mean())  # always beside accuracy


# ----------------------------------------------------------------------------- the runner


def test_runner_refuses_without_provenance(capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main([]) == run.EXIT_REFUSED
    assert "--provenance" in capsys.readouterr().err
    assert run.main(["--provenance", "real"]) == run.EXIT_REFUSED


@pytest.fixture(scope="module")
def whole_study(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    tmp = tmp_path_factory.mktemp("study")
    rs.register_resource("word2vec", FixtureWordVectors())
    rs.register_resource("bert", FixtureHashEmbedding())
    cfg = cfg_for(tmp)
    run.GUARD.calls.clear()
    run.run(cfg)
    report.aggregate(cfg)
    assert select.main(["--provenance", "synthetic", "--config", str(_write_cfg(cfg, tmp))]) == 0
    return cfg, Path(cfg["output_dir"])


def _write_cfg(cfg: dict[str, Any], tmp: Path) -> Path:
    path = tmp / "cfg.yaml"
    path.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    return path


def test_whole_study_writes_every_output(whole_study: tuple[dict[str, Any], Path]) -> None:
    _, out = whole_study
    for name in (
        "summary.json",
        "report.md",
        "per_cell_validation.csv",
        "comparison_matrix.json",
        "selection.json",
    ):
        assert (out / name).is_file(), name
    for arm in cl.ALL_ARMS:
        for name in ("cell.json", "curves.json", "scores.npz"):
            assert (out / arm / name).is_file(), (arm, name)
    curves = json.loads((out / "tfidf__logreg" / "curves.json").read_text())
    for key in (
        "roc",
        "pr",
        "calibration_bins",
        "threshold_sweep",
        "confusion_matrix",
        "validation_score_distribution",
        "top_false_positive_ids",
        "lowest_false_negative_ids",
        "learning_curve",
        "academic_scenarios",
    ):
        assert key in curves, key
    assert len(curves["threshold_sweep"]) == 101
    assert set(curves["academic_scenarios"]) == {"a", "b", "c"}
    assert [c["fraction"] for c in curves["learning_curve"]] == [0.1, 0.25, 0.5, 1.0]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["similarity_ablation"].startswith("not evaluated on synthetic data")
    assert summary["selection"]["overall"]["winner"] in cl.TEXT_CELLS + cl.REFERENCE_ARMS
    pairs = json.loads((out / "comparison_matrix.json").read_text())["pairs"]
    n = len([a for a in cl.ALL_ARMS if a not in cl.CONTROL_ARMS])
    assert len(pairs) == n * (n - 1) // 2
    assert all("p_holm" in p["pr_auc"] for p in pairs)


def test_every_artifact_carries_data_provenance(whole_study: tuple[dict[str, Any], Path]) -> None:
    _, out = whole_study
    for path in out.rglob("*.json"):
        assert json.loads(path.read_text()).get("data_provenance") == "synthetic", path
    with (out / "per_cell_validation.csv").open() as fh:
        assert {row["data_provenance"] for row in csv.DictReader(fh)} == {"synthetic"}
    for path in out.rglob("scores.npz"):
        assert str(np.load(path)["data_provenance"]) == "synthetic"
    assert "SIMULATION: synthetic data, labels are simulated" in (out / "report.md").read_text()
    import joblib

    for path in (out / "models").glob("*.joblib"):
        assert joblib.load(path)["data_provenance"] == "synthetic"


def test_shuffled_labels_score_near_the_placed_rate(
    whole_study: tuple[dict[str, Any], Path],
) -> None:
    _, out = whole_study
    shuffled = json.loads((out / "shuffled__tfidf__logreg" / "cell.json").read_text())["test"]["a"]
    real = json.loads((out / "tfidf__logreg" / "cell.json").read_text())["test"]["a"]
    assert abs(shuffled["pr_auc"] - shuffled["placed_rate"]) < 0.15
    assert real["pr_auc"] > shuffled["pr_auc"] + 0.2


def test_only_the_serving_cell_is_registered(whole_study: tuple[dict[str, Any], Path]) -> None:
    _, out = whole_study
    assert sorted(p.name for p in (out / "models").glob("registry_*.json")) == [
        "registry_serving_choice.json"
    ]
    assert sorted(p.name for p in (out / "models").glob("*.joblib")) == ["serving_choice.joblib"]
    for label in (select.SERVING_LABEL,):
        record = json.loads((out / "models" / f"registry_{label}.json").read_text())
        assert record["status"] == "candidate"
        assert record["data_provenance"] == "synthetic"
        m = record["metrics"]
        assert 0 <= m["validation_precision"] <= 1
        assert 0 <= m["validation_recall"] <= 1
        assert m["gate"]["display_status"] == "passed (synthetic: not evidence for real students)"


def test_serving_code_never_fits() -> None:
    for path in (
        "ml/placement_study/serve.py",
        "ml/placement_study/real_record.py",
        "ml/service.py",
        "backend/app/services/predictions.py",
        "backend/app/services/prediction_job.py",
    ):
        source = (REPO / path).read_text()
        assert ".fit(" not in source, path
        assert "fit_transform(" not in source, path


def test_real_record_matches_the_training_record_shape() -> None:
    from datetime import date

    from ml.placement_study import real_record

    items = [
        {
            "item_type": "education",
            "data": {
                "fields": {
                    "institution": {"value": "Fixture Institute of Technology"},
                    "cgpa": {"value": 8.1},
                    "branch": {"value": "Computer Engineering"},
                    "graduation_year": {"value": 2026},
                }
            },
        },
        {
            "item_type": "project",
            "data": {"fields": {"technologies": {"value": ["python", "sql"]}}},
        },
    ]
    rec = real_record.build(
        "[NAME]\nStudied at Fixture Institute of Technology",
        items,
        [("python", "programming_language"), ("teamwork", "soft_skill")],
        date(2026, 1, 1),
    )
    assert set(rec["numeric"]) == set(su.NUMERIC)
    assert set(rec["categorical"]) == set(su.CATEGORICAL)
    assert "Fixture Institute" not in rec["model_text"]
    assert rec["numeric"]["cgpa"] == 8.1
    assert rec["numeric"]["n_projects"] == 1.0
    assert rec["numeric"]["n_programming_languages"] == 1.0
    assert rec["categorical"]["graduation_year"] == "2026"
    assert rec["academics_stated"] is True


# ----------------------------------------------------------------------------- serving cell


class CountingEmbedding(FixtureHashEmbedding):
    """The FIXTURE hash embedding, recording every text it encodes."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.texts.extend(texts)
        return super().embed(list(texts))


def _registry(out: Path, label: str) -> dict[str, Any]:
    return dict(json.loads((out / "models" / f"registry_{label}.json").read_text()))


def test_config_fixes_the_serving_cell_and_its_spec() -> None:
    cfg = run.load_config(REPO / "configs" / "placement_study.yaml")
    assert select.serving_cell(cfg) == "tfidf_bert__random_forest"
    reps = cfg["representations"]
    assert (reps["svd_components"], reps["pca_components"]) == (256, 128)
    assert cfg["random_forest"] == {"n_estimators": 500, "class_weight": "balanced_subsample"}
    assert set(cfg["grids"]["random_forest"]) == {"max_features", "min_samples_leaf"}
    # The serving choice does not change any arm's results, so it is not in their hash.
    other = {**cfg, "serving": {"cell": "tfidf__logreg"}}
    assert run.config_hash(cfg, "tfidf_bert__random_forest") == run.config_hash(
        other, "tfidf_bert__random_forest"
    )
    rf = {**cfg, "random_forest": {"n_estimators": 10}}
    assert run.config_hash(cfg, "tfidf__logreg") == run.config_hash(rf, "tfidf__logreg")
    assert run.config_hash(cfg, "tfidf__random_forest") != run.config_hash(
        rf, "tfidf__random_forest"
    )


def test_the_image_bakes_the_pinned_bert() -> None:
    cfg = run.load_config(REPO / "configs" / "placement_study.yaml")
    dockerfile = (REPO / "infra" / "docker" / "ml.Dockerfile").read_text()
    bert = cfg["representations"]["bert"]
    assert f"ARG BERT_REPO={bert['repo']}" in dockerfile
    assert f"ARG BERT_REVISION={bert['revision']}" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile


def test_serving_artifact_reproduces_the_study_validation_probabilities(
    whole_study: tuple[dict[str, Any], Path],
) -> None:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    from ml.placement_study import serve

    cfg, out = whole_study
    record = _registry(out, "serving_choice")
    serve._load.cache_clear()
    artifact = serve.load(out, record["artifact_uri"], record["artifact_sha256"])
    pipeline = artifact["pipeline"]
    # ONE fitted Pipeline: TF-IDF -> SVD -> L2 and BERT -> PCA -> L2, concatenated; then the
    # Random Forest inside the sigmoid calibrator.
    union = pipeline.named_steps["features"].named_steps["features"]
    assert [n for n, _ in union.transformer_list] == ["tfidf_svd", "bert"]
    assert [n for n, _ in union.transformer_list[0][1].steps] == ["tfidf", "svd", "l2"]
    assert [n for n, _ in union.transformer_list[1][1].steps] == ["bert", "pca", "l2"]
    assert isinstance(pipeline[-1], CalibratedClassifierCV)
    assert pipeline[-1].method == "sigmoid"
    forest = serve.raw_classifier(pipeline).estimator
    assert isinstance(forest, RandomForestClassifier)
    assert forest.class_weight == "balanced_subsample"

    _, validation, _, _ = su.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    idx = np.sort(np.random.default_rng(0).choice(len(validation), 50, replace=False))
    records = [validation.records[i] for i in idx]
    assert [artifact["validation_ids"][i] for i in idx] == [validation.ids[i] for i in idx]
    raw = serve.raw_classifier(pipeline).predict_proba(pipeline[:-1].transform(records))[:, 1]
    study = np.load(out / "tfidf_bert__random_forest" / "scores.npz")["validation"][idx]
    assert np.max(np.abs(raw - study)) <= 1e-6
    calibrated = pipeline.predict_proba(records)[:, 1]
    assert np.max(np.abs(calibrated - artifact["validation_probabilities"][idx])) <= 1e-6
    assert record["metrics"]["study_reproduction"]["max_abs_difference"] <= 1e-6


def test_registry_holds_the_serving_cell_with_its_comparison(
    whole_study: tuple[dict[str, Any], Path],
) -> None:
    _, out = whole_study
    selection = json.loads((out / "selection.json").read_text())
    serving = _registry(out, "serving_choice")
    assert serving["metrics"]["arm"] == "tfidf_bert__random_forest"
    assert serving["representation"] == "tfidf_bert"
    assert selection["serving_default"] == "serving_choice"
    assert [c["name"] for c in selection["candidates"]] == ["serving_choice"]
    # The written rule is still computed, as information only.
    assert selection["decision"]["overall"]["winner"] in cl.TEXT_CELLS + cl.REFERENCE_ARMS
    m = serving["metrics"]
    assert m["calibration"]["method"].startswith("sigmoid")
    assert 0 <= m["validation_precision"] <= 1
    assert 0 <= m["validation_recall"] <= 1
    assert m["embedding_model"]["revision"] == "86b5e0934494bd15c9632b12f734a8a67f723594"
    assert m["embedding_model"]["name"] == "google-bert/bert-base-uncased"
    chosen = m["chosen_model"]
    assert chosen["serving_cell"] == "tfidf_bert__random_forest"
    assert chosen["pool"] == list(cl.TEXT_CELLS + cl.REFERENCE_ARMS)
    assert chosen["status"] in report.STATEMENTS
    for scores in chosen["arms"].values():
        assert 1 <= scores["validation_rank"] <= chosen["pool_size"]
        assert 1 <= scores["test_rank"] <= chosen["pool_size"]
        assert scores["validation_pr_auc_se"] is not None
        assert scores["test_pr_auc_ci95"] is not None


def _statements(best: str) -> list[str]:
    return [t.format(best=best) for t in report.STATEMENTS.values()]


def test_report_states_the_chosen_model_against_the_best(
    whole_study: tuple[dict[str, Any], Path],
) -> None:
    _, out = whole_study
    text = (out / "report.md").read_text()
    section = text.split("## Chosen model: the serving cell", 1)[1].split("\n## ", 1)[0]
    chosen = json.loads((out / "selection.json").read_text())["chosen_model"]
    found = [v for v in _statements(chosen["best_by_test"]) if v in text]
    assert found == [chosen["statement"]]
    assert text.count(found[0]) == 1
    assert found[0] in section
    assert "Holm-adjusted" in section or chosen["status"] == "best"
    assert "Calibration curve on test" in section
    assert "Brier on test" in section
    # Never "best" unless it is the best or tied with it.
    if chosen["status"] == "behind":
        assert "serving cell is the best" not in text.casefold()
    assert "## The written selection rule (information only)" in text
    assert "rule_winner" not in text
    assert "best_of_12" not in text


def test_chosen_model_statement_follows_the_holm_adjusted_test() -> None:
    def result(val: float, test: float) -> dict[str, Any]:
        return {
            "validation": {"pr_auc": val, "pr_auc_bootstrap_se": 0.01},
            "test": {"a": {"pr_auc": test, "roc_auc": 0.5, "n_positives": 10}},
        }

    pool = cl.TEXT_CELLS + cl.REFERENCE_ARMS
    results = {n: result(0.1, 0.1) for n in pool}
    results["tfidf__svc"] = result(0.3, 0.4)
    serving = "tfidf_bert__random_forest"

    def pairs(p_holm: float) -> list[dict[str, Any]]:
        diff = {"difference": -0.3, "ci95": [-0.5, -0.1], "p": p_holm, "p_holm": p_holm}
        return [{"a": "tfidf__svc", "b": serving, "pr_auc": {**diff, "difference": 0.3}}]

    tied = report.chosen_model(serving, results, pairs(0.20))
    assert tied is not None
    assert (tied["status"], tied["best_by_test"]) == ("tied", "tfidf__svc")
    assert tied["paired_test_difference"]["difference"] == pytest.approx(-0.3)
    behind = report.chosen_model(serving, results, pairs(0.01))
    assert behind is not None
    assert behind["status"] == "behind"
    results[serving] = result(0.2, 0.5)
    best = report.chosen_model(serving, results, [])
    assert best is not None
    assert best["status"] == "best"
    assert best["arms"][serving]["test_rank"] == 1


def test_embedding_is_computed_once_and_then_reused(
    whole_study: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from ml.parsing.pipeline import ParserConfig
    from ml.placement_study import serve
    from ml.service import create_app
    from ml.similarity.embedding import CachedEmbedding

    cfg, out = whole_study
    counting = CountingEmbedding()
    rs.register_resource("bert", CachedEmbedding(counting))
    serve._load.cache_clear()
    monkeypatch.setenv("PLACEMENT_STUDY_MODEL_DIR", str(out))
    record = _registry(out, "serving_choice")
    _, validation, _, _ = su.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    new = {**validation.records[0], "model_text": "FIXTURE résumé never seen: python sql docker"}
    body = {
        "artifact_uri": record["artifact_uri"],
        "artifact_sha256": record["artifact_sha256"],
        "record": new,
    }
    ml = TestClient(create_app(ParserConfig()))
    status = ml.post("/placement/embedding", json=body).json()
    assert (status["needed"], status["cached"]) == (True, False)
    assert counting.texts == []  # a status call computes nothing
    first = ml.post("/placement/embedding", json={**body, "compute": True}).json()
    assert first["computed"] is True
    again = ml.post("/placement/embedding", json={**body, "compute": True}).json()
    assert (again["cached"], again["computed"]) == (True, False)
    assert counting.texts == [new["model_text"]]
    answer = ml.post("/placement/predict", json=body).json()
    assert 0 <= answer["probability"] <= 1
    assert answer["data_provenance"] == "synthetic"
    assert counting.texts == [new["model_text"]]  # the prediction reused the cached vector


def test_a_bert_model_that_differs_from_the_registry_pin_is_refused(
    whole_study: tuple[dict[str, Any], Path],
) -> None:
    from ml.placement_study import serve

    _, out = whole_study
    record = _registry(out, "serving_choice")

    class OtherBert(FixtureHashEmbedding):
        model_version = "bert-base-uncased@000000000000:meanpool-512"

    rs.register_resource("bert", OtherBert())
    serve._load.cache_clear()
    with pytest.raises(serve.ArtifactError, match="registry pins"):
        serve.load(out, record["artifact_uri"], record["artifact_sha256"])
    serve._load.cache_clear()
