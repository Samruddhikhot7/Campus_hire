"""The role study end to end on the 36-record FIXTURE dataset (tests/fixtures/
FIXTURE_role_study.jsonl, invented texts), with small grids and folds so CI stays fast.

Pretrained resources are stand-ins registered by key: a tiny FIXTURE word-vector table and a
deterministic hash embedding instead of BERT. No real model, no real data.
"""

import csv
import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef

from ml.curation.college_import import write_manifest
from ml.datasets import DatasetRefusedError
from ml.role_study import agreement, metrics, representations, run, stats
from ml.role_study import config as study_config
from ml.role_study.groups import GroupConfig, split_groups
from ml.role_study.protocol import Cell, fit_predict_fold, outer_splits, stratify_labels

FIXTURES = Path(__file__).parent / "fixtures"
DATA = FIXTURES / "FIXTURE_role_study.jsonl"
ROLES = ["backend", "web_frontend", "data_ml"]
DIM = 16


class FixtureWordVectors:
    """Minimal KeyedVectors stand-in: role words point along their role's axis."""

    vector_size = DIM

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        self.vectors: dict[str, np.ndarray] = {}
        for axis, words in enumerate(
            [
                ["node.js", "express", "postgresql", "rest", "api", "microservices", "django"],
                ["react", "css", "html", "tailwind", "next.js", "javascript", "figma"],
                ["pandas", "scikit-learn", "tensorflow", "numpy", "machine", "learning", "nlp"],
            ]
        ):
            for w in words:
                v = rng.normal(0, 0.3, DIM)
                v[axis] += 3.0
                self.vectors[w] = v
        for w in ["git", "teamwork", "communication", "github", "linux", "fixture", "built"]:
            self.vectors[w] = rng.normal(0, 1, DIM)
        self.key_to_index = {w: i for i, w in enumerate(self.vectors)}

    def __getitem__(self, key: str) -> np.ndarray:
        return self.vectors[key]


class FixtureHashEmbedding:
    model_version = "fixture-hash-embedding"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 32))
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, int(hashlib.sha256(word.encode()).hexdigest(), 16) % 32] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@pytest.fixture(autouse=True)
def fixture_resources() -> Iterator[None]:
    representations.register_resource("word2vec", FixtureWordVectors())
    representations.register_resource("bert", FixtureHashEmbedding())
    yield
    representations.RESOURCES.clear()


def register_fixture(directory: Path, *, synthetic: bool = False) -> Path:
    directory.mkdir(parents=True)
    shutil.copyfile(DATA, directory / "records.jsonl")
    write_manifest(
        directory,
        "records.jsonl",
        name="fixture_role_labels",
        consent_basis="FIXTURE: invented records, no consent needed",
        label_definition="FIXTURE labels",
        roles=ROLES,
        agreement={"kappa_per_role": {"backend": 0.81, "web_frontend": 0.7, "data_ml": 0.9}},
    )
    if synthetic:
        manifest = json.loads((directory / "dataset.json").read_text())
        manifest["synthetic"] = True
        (directory / "dataset.json").write_text(json.dumps(manifest))
    return directory


def small_config(tmp: Path, **overrides: Any) -> dict[str, Any]:
    base = {
        "dataset": str(tmp / "data"),
        "output_dir": str(tmp / "out"),
        "min_positives_per_role": 5,
        "min_records": 20,
        "cv": {"repeats": 2, "folds": 3, "inner_folds": 2},
        "representations": {
            "extra": ["word2vec_fold_trained"],
            "word2vec_fold_trained": {"vector_size": 8, "epochs": 5, "min_count": 1},
        },
        "classifiers": {
            "logreg": {"grid": {"C": [0.1, 10.0]}},
            "random_forest": {"n_estimators": 10, "n_jobs": 1, "grid": {"max_features": ["sqrt"]}},
            "svc": {"grid": [{"kernel": ["linear"], "C": [1.0]}]},
        },
        "bootstrap": {"samples": 50},
        "learning_curve": {"fractions": [0.5, 1.0], "repeats": 1, "cells": [["tfidf", "logreg"]]},
    }
    return study_config.load(None, study_config._merge(base, overrides))


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    tmp = tmp_path_factory.mktemp("study")
    register_fixture(tmp / "data")
    representations.register_resource("word2vec", FixtureWordVectors())
    representations.register_resource("bert", FixtureHashEmbedding())
    return run.run(small_config(tmp)), tmp / "out"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _cell(task: dict[str, Any], rep: str, alg: str, metric: str) -> dict[str, Any]:
    return next(
        c
        for c in task["cells"]
        if c["representation"] == rep and c["algorithm"] == alg and c["metric"] == metric
    )


# ----------------------------------------------------------------------------- end to end


def test_full_study_runs_on_the_fixture(study: tuple[dict[str, Any], Path]) -> None:
    summary, out = study
    for name in (
        "per_fold.csv",
        "folds.csv",
        "summary.json",
        "results.json",
        "run.json",
        "report.md",
        "learning_curve.csv",
        "best_params.jsonl",
    ):
        assert (out / name).is_file(), name
    multilabel = next(t for t in summary["tasks"] if t["task"] == "multilabel")
    main = {
        (c["representation"], c["algorithm"]) for c in multilabel["cells"] if c["arm"] == "main"
    }
    assert len(main) == 12
    assert {"majority", "keyword_rules", "shuffled_labels"} <= {
        c["representation"] for c in multilabel["cells"] if c["arm"] == "control"
    }
    report = (out / "report.md").read_text()
    assert "Sample size: 36 résumés" in report
    assert "Cohen's κ" in report
    assert "Learning curve" in report
    assert ("no clear winner" in report) or ("is better than every other cell" in report)
    rows = read_csv(out / "per_fold.csv")
    assert {r["dataset_sha256"] for r in rows} == {summary["dataset"]["sha256"]}
    assert {r["seed"] for r in rows} == {str(summary["seed"])}
    folds = read_csv(out / "folds.csv")
    assert (
        len([f for f in folds if f["task"] == "multilabel"]) == 36 * 2
    )  # every résumé, per repeat


def test_accuracy_only_for_the_primary_arm(study: tuple[dict[str, Any], Path]) -> None:
    summary, out = study
    by_task = {t["task"]: {c["metric"] for c in t["cells"]} for t in summary["tasks"]}
    assert "accuracy" not in by_task["multilabel"]
    assert {"accuracy", "macro_f1", "balanced_accuracy", "mcc"} <= by_task["primary"]
    rows = read_csv(out / "per_fold.csv")
    assert all(r["task"] == "primary" for r in rows if r["metric"] == "accuracy")


def test_shuffled_labels_score_at_chance(study: tuple[dict[str, Any], Path]) -> None:
    summary, _ = study
    multilabel = next(t for t in summary["tasks"] if t["task"] == "multilabel")
    real = _cell(multilabel, "tfidf", "logreg", "balanced_accuracy")["mean"]
    shuffled = _cell(multilabel, "shuffled_labels", "tfidf+logreg", "balanced_accuracy")["mean"]
    assert real > 0.85
    assert abs(shuffled - 0.5) < 0.15
    assert multilabel["shuffled_check"]["at_chance"] is True


def test_intervals_and_statistics_are_reported(study: tuple[dict[str, Any], Path]) -> None:
    summary, _ = study
    task = summary["tasks"][0]
    f1 = _cell(task, "tfidf", "logreg", "macro_f1")
    assert f1["ci_low"] is not None
    assert f1["ci_low"] <= f1["ci_high"]
    assert f1["n_folds"] == 6
    comp = task["comparison"]
    assert comp["friedman"] is not None
    assert len(comp["pairs"]) == 66  # all pairs of the 12 cells
    assert all("p_holm" in p for p in comp["pairs"])


# ----------------------------------------------------------------------------- leakage


def _record(calls: list[frozenset[str]]) -> Callable[[Any], Any]:
    def wrap(original: Any) -> Any:
        def fit(self: Any, X: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append(frozenset(str(x) for x in X))
            return original(self, X, *args, **kwargs)

        return fit

    return wrap


@pytest.mark.parametrize("rep", ["tfidf", "word2vec", "tfidf_word2vec", "tfidf_bert"])
def test_each_vectoriser_is_refitted_once_per_training_fold(
    rep: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, list[frozenset[str]]] = {}

    class RecordingTfidf(TfidfVectorizer):
        def fit(self, raw_documents: Any, y: Any = None) -> Any:
            calls.setdefault("TfidfVectorizer", []).append(frozenset(raw_documents))
            return super().fit(raw_documents, y)

        def fit_transform(self, raw_documents: Any, y: Any = None) -> Any:
            calls.setdefault("TfidfVectorizer", []).append(frozenset(raw_documents))
            return super().fit_transform(raw_documents, y)

    monkeypatch.setattr(representations, "TfidfVectorizer", RecordingTfidf)
    for cls in (
        representations.Word2VecMean,
        representations.IdfWeightedWord2Vec,
        representations.CappedTruncatedSVD,
        representations.CappedPCA,
        representations.BertFeatures,
    ):
        monkeypatch.setattr(cls, "fit", _record(calls.setdefault(cls.__name__, []))(cls.fit))

    data = run.load_data(register_fixture(tmp_path / "data"), small_config(tmp_path))
    groups, _ = split_groups(list(data.texts), data.project_names, GroupConfig(), 1)
    strat = stratify_labels(data.Y, data.primary)
    cfg = small_config(tmp_path)
    cell = Cell("multilabel", rep, "logreg")
    for train, test in outer_splits(strat, groups, 1, 3, 7)[0]:
        for log in calls.values():
            log.clear()
        fit_predict_fold(cell, data.texts, data.Y, data.roles, strat, groups, train, test, cfg, 7)
        train_docs = frozenset(str(t) for t in data.texts[train])
        test_docs = frozenset(str(t) for t in data.texts[test])
        fitted = {name: log for name, log in calls.items() if log}
        assert fitted, "no vectoriser was fitted"
        for name, log in fitted.items():
            # Images of the TF-IDF matrix (SVD, PCA) are recorded by row text too.
            if name in ("CappedTruncatedSVD", "CappedPCA"):
                continue
            assert sum(docs == train_docs for docs in log) == 1, name  # one fit on the fold
            assert all(not (docs & test_docs) for docs in log), name  # never sees test résumés


def test_svd_and_pca_are_fitted_inside_the_fold(tmp_path: Path) -> None:
    data = run.load_data(register_fixture(tmp_path / "data"), small_config(tmp_path))
    pipe = representations.build("tfidf_bert", small_config(tmp_path)["representations"], 0)
    train = np.arange(20)
    pipe.fit(data.texts[train])
    svd = pipe.transformer_list[0][1].named_steps["svd"].svd_
    pca = pipe.transformer_list[1][1].named_steps["pca"].pca_
    assert svd.n_components <= 19  # capped by the fold size
    assert pca.n_components_ <= 19


# ----------------------------------------------------------------------------- refusals


def test_refuses_a_dataset_tagged_synthetic(tmp_path: Path) -> None:
    register_fixture(tmp_path / "data", synthetic=True)
    cfg = small_config(tmp_path)
    with pytest.raises(DatasetRefusedError, match="synthetic"):
        run.run(cfg)
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(json.dumps(cfg))
    assert run.main(["--config", str(config_file)]) == 2
    assert "refused" in (tmp_path / "out" / "report.md").read_text()


def test_missing_dataset_writes_what_is_needed(tmp_path: Path) -> None:
    config_file = tmp_path / "cfg.yaml"
    config_file.write_text(json.dumps(small_config(tmp_path)))
    assert run.main(["--config", str(config_file)]) == 2
    text = (tmp_path / "out" / "report.md").read_text()
    assert "not run" in text
    assert "make role-labels-export" in text


def test_minilm_is_refused() -> None:
    with pytest.raises(study_config.ConfigError, match="MiniLM"):
        study_config.load(None, {"representations": {"bert": {"model_dir": "x/all-MiniLM-L6"}}})


# ----------------------------------------------------------------------------- determinism


def test_fixed_seed_gives_identical_scores(tmp_path: Path) -> None:
    narrow = {
        "tasks": ["multilabel"],
        "representations": {"main": ["tfidf", "tfidf_word2vec"], "extra": []},
        "classifiers": {"main": ["logreg", "random_forest"]},
        "learning_curve": {"fractions": [1.0], "cells": [["tfidf", "logreg"]]},
    }
    register_fixture(tmp_path / "data")
    outputs = []
    for name in ("a", "b"):
        cfg = small_config(tmp_path, output_dir=str(tmp_path / name), **narrow)
        run.run(cfg)
        rows = read_csv(tmp_path / name / "per_fold.csv")
        outputs.append([r for r in rows if not r["metric"].endswith("_seconds")])
    assert outputs[0] == outputs[1]
    assert (tmp_path / "a" / "folds.csv").read_text() == (tmp_path / "b" / "folds.csv").read_text()


# ----------------------------------------------------------------------------- units


def test_metrics_match_sklearn() -> None:
    rng = np.random.default_rng(3)
    Y = rng.integers(0, 2, (40, 3))
    P = rng.integers(0, 2, (40, 3))
    m = metrics.multilabel(Y, P, None, ROLES)
    assert m["macro_f1"] == pytest.approx(f1_score(Y, P, average="macro"))
    assert m["mcc"] == pytest.approx(
        np.mean([matthews_corrcoef(Y[:, j], P[:, j]) for j in range(3)])
    )
    y, p = rng.integers(0, 3, 40), rng.integers(0, 3, 40)
    s = metrics.single_label(y, p, None, ROLES)
    assert s["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert s["mcc"] == pytest.approx(matthews_corrcoef(y, p))
    assert s["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))


def test_absent_role_is_not_scored_as_zero() -> None:
    Y = np.array([[1, 0], [1, 0], [0, 0]])
    m = metrics.multilabel(Y, Y.copy(), None, ["a", "b"])
    assert m["macro_f1"] == 1.0
    assert m["recall:b"] is None


def test_holm_and_wilcoxon() -> None:
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.wilcoxon_p(np.ones(10), np.ones(10)) == 1.0


def test_cohen_kappa_matches_sklearn() -> None:
    a = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    b = [1, 0, 0, 1, 0, 1, 1, 0, 1, 1]
    assert agreement.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    assert agreement.cohen_kappa([1, 1], [1, 1]) is None


def test_role_agreement_flags_disagreement() -> None:
    labels = []
    for i in range(6):
        roles_a = frozenset({"backend"})
        roles_b = frozenset({"backend", "data_ml"}) if i == 0 else roles_a
        labels.append(agreement.RoleLabel(f"r{i}", "ann-a", roles_a, "backend"))
        labels.append(agreement.RoleLabel(f"r{i}", "ann-b", roles_b, "backend"))
    report = agreement.role_agreement(labels, ["backend", "data_ml"])
    assert [f["resume_id"] for f in report["flagged"]] == ["r0"]
    assert report["flagged"][0]["disputed_roles"] == ["data_ml"]
    assert report["kappa_per_role"]["backend"] is None  # everyone said backend: undefined
    assert report["pairs"][0]["n_shared"] == 6
    per = {lab.annotator_id: lab for lab in labels if lab.item_id == "r0"}
    assert agreement.consensus(per, ["backend", "data_ml"])["roles"] == ["backend"]


def test_rating_agreement() -> None:
    ratings = [
        agreement.Rating("p1", "x", 5),
        agreement.Rating("p1", "y", 5),
        agreement.Rating("p2", "x", 1),
        agreement.Rating("p2", "y", 4),
    ]
    report = agreement.rating_agreement(ratings)
    assert report["flagged"] == [{"pair": "p2", "ratings": [1, 4], "spread": 3}]
    assert report["krippendorff_alpha_ordinal"] is not None


def test_team_project_and_near_duplicates_share_a_group() -> None:
    records = [json.loads(line) for line in DATA.read_text().splitlines()]
    groups, info = split_groups(
        [r["text_masked"] for r in records], [r["project_names"] for r in records], GroupConfig(), 1
    )
    assert groups[0] == groups[1]  # shared team project
    assert groups[2] == groups[3]  # near-duplicate text
    assert info["shared_project_links"] >= 1
    assert info["near_duplicate_links"] >= 1
    assert len(set(groups)) == info["n_groups"] < len(records)


def test_word2vec_loads_from_a_local_text_file(tmp_path: Path) -> None:
    from ml.role_study.resources import ResourceError, load_word2vec

    path = tmp_path / "FIXTURE_vectors.txt"
    path.write_text("3 4\nreact 1 0 0 0\npython 0 1 0 0\nsql 0 0 1 0\n")
    kv = load_word2vec({"source": str(path), "limit": 2})
    assert kv.vector_size == 4
    assert list(kv.key_to_index) == ["react", "python"]
    with pytest.raises(ResourceError, match="not found"):
        load_word2vec({"source": str(tmp_path / "missing.bin")})
