"""Admin dashboard reports (app/services/admin_reports.py) on FIXTURE files. No database."""

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from app.core.problems import ProblemError
from app.services import admin_reports

BANNER = "SIMULATION: synthetic data, labels are simulated, not real placements"
METRICS = {"n": 10, "n_positives": 2, "placed_rate": 0.2, "pr_auc": 0.5, "accuracy": 0.8}


def write(path: Path, payload: Mapping[str, object]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    name = "summary.json" if "arms" in payload else "quality_report.json"
    (path / name).write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_study_lists_every_arm_with_provenance(tmp_path: Path) -> None:
    summary = {
        "data_provenance": "synthetic",
        "banner": BANNER,
        "arms": {
            "tfidf_bert__random_forest": {
                "kind": "cell",
                "validation": METRICS,
                "test": {"a": {**METRICS, "ci95": {"pr_auc": [0.1, 0.9]}}},
            },
            "majority": {"kind": "reference", "validation": METRICS, "test": {}},
        },
        "chosen_model": {
            "serving_cell": "tfidf_bert__random_forest",
            "statement": "FIXTURE statement",
            "arms": {"tfidf_bert__random_forest": {"validation_rank": 1, "test_rank": 2}},
        },
    }
    out = admin_reports.study(write(tmp_path, summary))
    assert out["data_provenance"] == "synthetic"
    assert out["banner"] == BANNER
    serving, majority = out["arms"]
    assert serving["is_serving_cell"] is True
    assert serving["test"]["ci95"] == {"pr_auc": [0.1, 0.9]}
    assert serving["validation"]["accuracy_all_not_placed"] is None  # shown as missing, not 0
    assert serving["test_rank"] == 2
    assert majority["is_serving_cell"] is False
    assert majority["test"] is None


def test_study_refuses_a_summary_that_is_not_synthetic(tmp_path: Path) -> None:
    with pytest.raises(ProblemError) as exc:
        admin_reports.study(write(tmp_path, {"data_provenance": "real", "arms": {}}))
    assert exc.value.code == "unexpected_provenance"


def test_missing_report_is_404(tmp_path: Path) -> None:
    with pytest.raises(ProblemError) as exc:
        admin_reports.college_check(str(tmp_path))
    assert exc.value.status == 404


def test_college_check_leaves_out_record_ids(tmp_path: Path) -> None:
    report = {
        "dataset": "FIXTURE",
        "n_records": 4,
        "label": {"field": "placed", "positives": 1, "positive_ids": ["FIX1"], "definition": "x"},
        "data_gate": {"passed": False, "reasons": ["1 positive overall, gate needs 150"]},
        "flagged_records": {"FIX2": {"flags": ["template_leftover"]}},
        "flag_counts": {"template_leftover": 1},
    }
    out = admin_reports.college_check(write(tmp_path, report))
    assert out["data_provenance"] == "real"
    assert out["label"] == {"field": "placed", "positives": 1, "definition": "x"}
    assert "FIX1" not in json.dumps(out)
    assert "FIX2" not in json.dumps(out)
    assert out["data_gate"]["passed"] is False


# ----------------------------------------------------------------------------- dashboard panels

STUDY_FIXTURE = Path(__file__).parent / "fixtures" / "FIXTURE_study_results"


def test_study_gives_every_panel_its_stored_numbers() -> None:
    """tests/fixtures/FIXTURE_study_results (make_study_results_fixture.py): all 17 arms, the
    three academic scenarios with intervals, the reproducibility record and the ceiling."""
    out = admin_reports.study(str(STUDY_FIXTURE))
    assert out["data_provenance"] == "synthetic"
    assert out["banner"] == BANNER
    assert len(out["arms"]) == 17
    assert sum(a["kind"] == "cell" for a in out["arms"]) == 12
    assert set(out["scenarios"]) == {"a", "b", "c"}
    for arm in out["arms"]:
        scenarios = arm["test_scenarios"]
        assert "a" in scenarios
        if arm["kind"] != "control":
            assert set(scenarios) == {"a", "b", "c"}
        for s in scenarios.values():
            assert s["n_positives"] > 0
            for metric in ("pr_auc", "roc_auc", "f1", "brier", "mcc", "accuracy"):
                assert len(s["ci95"][metric]) == 2, (arm["arm"], metric)
            assert s["accuracy_all_not_placed"] is not None  # the baseline beside accuracy
    assert [w["arm"] for a in out["arms"] for w in a["grid_edge_warnings"]] == ["tfidf__svc"]
    assert out["ceiling"]["source"] == "FIXTURE ceiling source note"
    assert out["reproducibility"]["seed"] is not None
    assert out["serving_registered"]["threshold"] == 0.3


def test_study_detail_routes_read_the_fixture() -> None:
    d = str(STUDY_FIXTURE)
    cell = admin_reports.cell(d, "tfidf_bert__random_forest")
    assert len(cell["curves"]["threshold_sweep"]) == 101
    assert cell["curves"]["top_false_positive_ids"][0].startswith("FIXTURE-")
    assert admin_reports.compare_matrix(d)["pairs"]
    assert "tfidf__logreg" in admin_reports.learning_curves(d)["arms"]


def test_similarity_validation_is_not_run_until_its_report_exists(tmp_path: Path) -> None:
    assert admin_reports.similarity_validation(str(tmp_path))["status"] == "not_run"
    (tmp_path / "report.json").write_text(
        json.dumps(
            {
                "created_utc": "FIXTURE",
                "n_pairs_scored": 3,
                "weights_fit": {"performed": False, "out_of_fold": [{"FIXTURE": 1}]},
                "per_pair": [{"resume_id": "FIXTURE"}],
            }
        ),
        encoding="utf-8",
    )
    out = admin_reports.similarity_validation(str(tmp_path))
    assert out["status"] == "ready"
    assert out["weights_validated"] is False
    assert 'FIXTURE"}' not in json.dumps(out)  # no pair ids
