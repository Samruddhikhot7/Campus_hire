"""ml/placement on the 160-application FIXTURE (tests/fixtures/FIXTURE_placement.jsonl,
invented data): gate logic, leakage audit, readiness, SMOTE-NC inside folds, the gated
training CLI and serving. The default gate is never passed by the fixture; the training-path
test lowers the thresholds in its own config (thresholds come from config)."""

import ast
import copy
import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.curation.college_import import write_manifest
from ml.placement import config as placement_config
from ml.placement import gate, leakage, readiness, serve, train
from ml.placement import metrics as pm
from ml.placement.estimators import SmoteNCClassifier, build
from ml.placement.features import feature_row, internship_months
from ml.placement.matrix import to_matrix
from ml.similarity.coverage import PostingSkill

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "fixtures" / "FIXTURE_placement.jsonl"
THRESHOLDS = {
    "min_positives_overall": 150,
    "min_positives_holdout": 30,
    "min_positives_per_predictor": 10,
}


def rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATA.read_text().splitlines()]


def register(
    directory: Path, data: list[dict[str, Any]] | None = None, *, synthetic: bool = False
) -> Path:
    directory.mkdir(parents=True)
    if data is None:
        shutil.copyfile(DATA, directory / "records.jsonl")
    else:
        (directory / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    write_manifest(
        directory,
        "records.jsonl",
        name="fixture_placement",
        consent_basis="FIXTURE: invented records",
        label_definition="FIXTURE labels",
        companies=[f"FIXTURE Company {i}" for i in range(4)],
    )
    if synthetic:
        manifest = json.loads((directory / "dataset.json").read_text())
        manifest["synthetic"] = True
        (directory / "dataset.json").write_text(json.dumps(manifest))
    return directory


def cfg_for(tmp: Path, **overrides: Any) -> dict[str, Any]:
    fast = {
        "dataset": str(tmp / "data"),
        "output_dir": str(tmp / "out"),
        "cv": {"outer_folds": 3, "inner_folds": 2},
        "models": {
            "logreg": {"grid": {"C": [0.1, 1.0]}},
            "random_forest": {"n_estimators": 30, "grid": {"max_depth": [4]}},
            "xgboost": {"grid": {"max_depth": [2], "learning_rate": [0.1], "n_estimators": [50]}},
            "smote_nc_logreg": {"enabled": True, "k_neighbors": 3, "grid": {"C": [1.0]}},
        },
        "bootstrap": {"samples": 60, "prediction_models": 5},
    }
    return placement_config.load(
        None, placement_config._merge(fast, overrides) if overrides else fast
    )


# ----------------------------------------------------------------------------- the gate


@pytest.mark.parametrize(
    ("holdout", "training", "predictors", "passed", "failing"),
    [
        # overall threshold (150): 149 below, 150 at, 151 above
        (30, 119, 10, False, {"overall"}),
        (30, 120, 10, True, set()),
        (30, 121, 10, True, set()),
        # hold-out threshold (30)
        (29, 200, 10, False, {"holdout"}),
        (30, 200, 10, True, set()),
        (31, 200, 10, True, set()),
        # per-predictor threshold (10): 12 predictors need 120 training positives
        (40, 119, 12, False, {"per_predictor"}),
        (40, 120, 12, True, set()),
        (40, 121, 12, True, set()),
    ],
)
def test_gate_below_at_and_above_each_threshold(
    holdout: int, training: int, predictors: int, passed: bool, failing: set[str]
) -> None:
    result = gate.evaluate(holdout, training, predictors, THRESHOLDS)
    assert result.passed is passed
    assert {k for k, v in result.needed_by_criterion.items() if v > 0} == failing


def test_gate_names_exactly_how_many_more_positives_are_needed() -> None:
    result = gate.evaluate(
        positives_holdout=10, positives_training=20, n_predictors=14, thresholds=THRESHOLDS
    )
    assert result.needed_by_criterion == {"overall": 120, "holdout": 20, "per_predictor": 120}
    assert result.more_positives_needed == 140  # 20 more in the hold-out + 120 more for training
    assert "140 more positive applications are needed" in result.message()


def test_gate_thresholds_come_from_config(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path, gate={"min_positives_overall": 5})
    assert cfg["gate"]["min_positives_overall"] == 5
    assert gate.evaluate(5, 0, 0, {**cfg["gate"], "min_positives_holdout": 0}).passed


# ----------------------------------------------------------------------------- leakage audit


def _audit(data: list[dict[str, Any]], tmp: Path) -> leakage.AuditResult:
    return leakage.audit(data, cfg_for(tmp), [f"FIXTURE Company {i}" for i in range(4)])


def test_clean_fixture_passes_the_audit(tmp_path: Path) -> None:
    assert _audit(rows(), tmp_path).passed


@pytest.mark.parametrize(
    ("mutate", "kind"),
    [
        (lambda r: r["features"].update(offer_received=1), "undeclared_feature"),
        (lambda r: r["features"].update(gender="F"), "excluded_feature"),
        (lambda r: r.update(resume_snapshot_date=r["drive_date"]), "snapshot_after_drive"),
        (
            lambda r: r.update(text_masked=r["text_masked"] + " Got placed at FIXTURE Corp."),
            "offer_word_in_text",
        ),
        (
            lambda r: r.update(text_masked=r["text_masked"] + f" Intern at {r['company']}."),
            "employer_in_text",
        ),
    ],
)
def test_leakage_audit_catches_a_bad_fixture_feature(
    mutate: Any, kind: str, tmp_path: Path
) -> None:
    data = rows()
    mutate(data[7])
    result = _audit(data, tmp_path)
    assert not result.passed
    assert kind in {p["kind"] for p in result.problems}


def test_audit_fails_on_a_feature_not_available_before_the_drive(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path)
    bad = copy.deepcopy(cfg)
    bad["features"]["numeric"]["cgpa"]["available"] = "post_drive"
    result = leakage.audit(rows(), bad, [])
    assert "not_pre_drive" in {p["kind"] for p in result.problems}


def test_other_employers_are_only_warnings(tmp_path: Path) -> None:
    data = rows()
    data[0]["text_masked"] += " Used FIXTURE Company 3 cloud credits."
    data[0]["company"] = "FIXTURE Company 1"
    result = _audit(data, tmp_path)
    assert result.passed
    assert result.warnings == [{"row": data[0]["application_id"], "company": "FIXTURE Company 3"}]


# ----------------------------------------------------------------------------- acceptance


def test_below_the_gate_nothing_is_trained_and_the_message_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    register(tmp_path / "data")
    cfg = cfg_for(tmp_path)  # default gate: 150 / 30 / 10
    config_file = tmp_path / "placement.yaml"
    config_file.write_text(json.dumps(cfg))
    assert train.main(["--config", str(config_file)]) == train.EXIT_GATE
    err = capsys.readouterr().err
    # 57 positives (22 in the 2026 hold-out, 35 for training), 16 predictors (12 numeric +
    # 2 + 2 categorical levels): 8 more in the hold-out + 125 more for training = 133.
    assert "133 more positive applications are needed" in err
    assert "Hold-out batch: 22 positives, 30 required (8 more)." in err
    assert "Per predictor: 35 training positives for 16 predictors, 160 required" in err
    run = next((tmp_path / "out").iterdir())
    record = json.loads((run / "registry.json").read_text())
    assert record["status"] == "gate_failed"
    assert record["data_gate_status"] == "failed"
    assert record["metrics"]["gate"]["more_positives_needed"] == 133
    assert record["artifact_uri"] is None
    assert not (run / "model.joblib").exists()
    assert "133 more positive applications are needed" in (run / "report.md").read_text()


def test_synthetic_dataset_is_refused(tmp_path: Path) -> None:
    register(tmp_path / "data", synthetic=True)
    with pytest.raises(train.TrainingRefusedError, match="synthetic") as info:
        train.train(cfg_for(tmp_path))
    assert info.value.code == train.EXIT_DATA


def test_leakage_failure_stops_training(tmp_path: Path) -> None:
    data = rows()
    data[3]["features"]["offer_received"] = 1
    register(tmp_path / "data", data)
    with pytest.raises(train.TrainingRefusedError) as info:
        train.train(cfg_for(tmp_path))
    assert info.value.code == train.EXIT_LEAKAGE


# ----------------------------------------------------------------------------- training path


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    tmp = tmp_path_factory.mktemp("placement")
    register(tmp / "data")
    low = {
        "min_positives_overall": 20,
        "min_positives_holdout": 5,
        "min_positives_per_predictor": 1,
    }
    record = train.train(cfg_for(tmp, gate=low))
    return record, tmp / "out" / record["artifact_uri"].split("/")[0]


def test_gate_passed_path_writes_a_candidate(trained: tuple[dict[str, Any], Path]) -> None:
    record, run = trained
    assert record["status"] == "candidate"
    assert record["data_gate_status"] == "passed"
    m = record["metrics"]
    assert m["chosen"] in ("logreg", "random_forest", "xgboost")
    assert set(m["models"]) == {
        "baseline_prevalence",
        "baseline_cgpa",
        "logreg",
        "random_forest",
        "xgboost",
        "smote_nc_logreg",
    }
    assert m["models"]["smote_nc_logreg"]["kind"] == "experimental"
    hold = m["models"][m["chosen"]]["holdout"]
    for key in (
        "pr_auc",
        "prevalence",
        "roc_auc",
        "brier",
        "calibration_slope",
        "calibration_intercept",
        "f1",
        "n_positives",
    ):
        assert key in hold
    assert hold["ci95"]["pr_auc"][0] is not None
    assert hold["n_positives"] == 22
    for name in ("model.joblib", "metrics.json", "model_card.md", "registry.json"):
        assert (run / name).is_file()


def test_no_accuracy_anywhere(trained: tuple[dict[str, Any], Path]) -> None:
    _, run = trained
    for name in ("metrics.json", "model_card.md", "registry.json"):
        assert "accuracy" not in (run / name).read_text().casefold()


def test_threshold_is_chosen_on_validation_not_holdout(
    trained: tuple[dict[str, Any], Path],
) -> None:
    record, _ = trained
    m = record["metrics"]
    assert m["models"][m["chosen"]]["holdout"]["threshold"] == m["threshold"]
    assert m["models"][m["chosen"]]["validation_oof"]["threshold"] == m["threshold"]


def test_ablation_reports_effect_only_with_an_interval(
    trained: tuple[dict[str, Any], Path],
) -> None:
    record, run = trained
    ab = record["metrics"]["ablation"]
    assert ab["dropped_features"] == ["lexical_similarity", "semantic_similarity", "skill_coverage"]
    for d in ab["holdout"].values():
        lo, hi = d["ci"]
        assert d["effect"] == (lo > 0 or hi < 0)
    assert "Ablation" in (run / "model_card.md").read_text()


def test_served_prediction_has_interval_and_band(trained: tuple[dict[str, Any], Path]) -> None:
    record, run = trained
    artifact = serve.load(run.parent, record["artifact_uri"], record["artifact_sha256"])
    out = serve.predict(artifact, rows()[0]["features"])
    assert 0 <= out["probability"] <= 1
    assert out["ci_low"] <= out["ci_high"]
    assert out["band"] in ("low", "medium", "high")
    with pytest.raises(serve.ArtifactError, match="fingerprint"):
        serve.load(run.parent, record["artifact_uri"], "0" * 64)


# ----------------------------------------------------------------------------- serving: no fit


SERVING = [
    "ml/placement/serve.py",
    "ml/placement/matrix.py",
    "ml/placement/readiness.py",
    "ml/placement/features.py",
    "ml/placement/gate.py",
    "backend/app/services/predictions.py",
    "backend/app/api/predictions.py",
]


@pytest.mark.parametrize("path", SERVING)
def test_serving_path_contains_no_fit(path: str) -> None:
    source = (REPO / path).read_text()
    assert ".fit(" not in source
    calls = [
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("fit", "fit_transform", "partial_fit")
    ]
    assert calls == []


def test_ml_service_placement_endpoint_has_no_fit() -> None:
    source = (REPO / "ml/service.py").read_text()
    endpoint = source[source.index("async def placement_predict") :]
    endpoint = endpoint[: endpoint.index("return app")]
    assert ".fit(" not in endpoint


# ----------------------------------------------------------------------------- units


def test_smote_nc_only_uses_the_training_rows() -> None:
    data = rows()
    from ml.placement.features import columns

    numeric, categorical = columns(cfg_for(Path("/nonexistent")))
    train_rows = data[:60]
    X = to_matrix([r["features"] for r in train_rows], numeric, categorical)
    y = np.array([r["label"] for r in train_rows])
    inner, _ = build("logreg", numeric, categorical, {"models": {}}, 0)
    model = SmoteNCClassifier(inner, len(numeric), 3, 0).fit(X, y)
    assert model.n_synthetic_ == int((y == 0).sum() - (y == 1).sum())
    X_aug, _ = model._oversample(X, y)
    synthetic = X_aug[len(y) :]
    cgpa = numeric.index("cgpa")
    minority_cgpa = X[y == 1, cgpa].astype(float)
    assert synthetic[:, cgpa].astype(float).min() >= minority_cgpa.min() - 1e-9
    assert synthetic[:, cgpa].astype(float).max() <= minority_cgpa.max() + 1e-9
    branch = len(numeric) + categorical.index("branch")
    assert set(synthetic[:, branch]) <= set(X[y == 1, branch])


def test_calibration_slope_and_intercept() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 4000)
    y = (rng.random(4000) < p).astype(int)
    slope, intercept = pm.calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.12)
    assert intercept == pytest.approx(0.0, abs=0.12)
    over, _ = pm.calibration_slope_intercept(y, np.clip(p * 1.6, 0, 0.99))
    assert over is not None


def test_readiness_rules_and_published_weights() -> None:
    skills = [
        PostingSkill("Python", 1.0),
        PostingSkill("SQL", 1.0),
        PostingSkill("Docker", 0.5, "preferred"),
    ]
    rules = {"min_cgpa": 7.0, "branches": ["CSE", "IT"]}
    ok = readiness.readiness(rules, {"cgpa": 8.0, "branch": "IT"}, {"Python"}, skills, "tax-x")
    assert ok["eligibility"] == "eligible"
    assert ok["label"] == "indicative, not a prediction"
    # 100 * (0.7 * 1/2.5 + 0.3 * 1/2) = 43.0
    assert ok["score"] == pytest.approx(43.0)
    assert ok["weights"] == readiness.READINESS_WEIGHTS
    low = readiness.readiness(rules, {"cgpa": 6.5, "branch": "ENTC"}, set(), skills, None)
    assert low["eligibility"] == "not_eligible"
    assert len(low["eligibility_reasons"]) == 2
    assert all("as stated on your résumé (unverified)" in r for r in low["eligibility_reasons"])
    silent = readiness.readiness(rules, {}, {"Python"}, skills, None)
    assert silent["eligibility"] == "cannot_check"  # neither CGPA nor branch stated
    assert silent["academics_source"] == "as stated on your résumé (unverified)"
    only_branch = readiness.readiness({"min_cgpa": 7.0}, {"branch": "IT"}, set(), skills, None)
    assert only_branch["eligibility_reasons"] == [
        "CGPA cut-off: cannot check (the résumé states no CGPA)"
    ]


def test_feature_row_from_snapshot() -> None:
    items = [
        {"item_type": "internship", "data": {"start": "2025-05", "end": "2025-07"}},
        {"item_type": "internship", "data": {"start": "2026-01", "end": "present"}},
        {"item_type": "project", "data": {"title": "x"}},
    ]
    assert internship_months(items, date(2026, 3, 10)) == 6.0
    row = feature_row(
        {"cgpa": 8.0, "branch": "IT"},
        items,
        "github.com/x and LeetCode 300 problems",
        {
            "signals": {
                "coverage": {"score": 0.5},
                "lexical": {"score": 0.1},
                "semantic": {"score": 0.7},
            }
        },
        {"role_family": "backend"},
        date(2026, 3, 10),
    )
    assert row["n_internships"] == 2
    assert row["n_projects"] == 1
    assert row["coding_evidence"] == 2
    assert row["skill_coverage"] == 0.5
    assert row["role_family"] == "backend"
