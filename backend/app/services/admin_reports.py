"""Admin dashboard reports read from files written offline (nothing is computed here).

study()          the 12-cell placement study (results/placement_study/summary.json, SIMULATION):
                 every arm's validation scores and test scores with 95% intervals, the
                 predict-everyone-not-placed baseline beside accuracy, and the serving cell's
                 statement. data_provenance "synthetic" and the banner on every response.
college_check()  the real college export's import quality report (make college-import):
                 counts, the label definition and its data gate. Record ids are left out.
                 data_provenance "real". Never combined with study() in one table.
"""

import json
from pathlib import Path
from typing import Any

from app.core.problems import ProblemError

VALIDATION_KEYS = (
    "n",
    "n_positives",
    "placed_rate",
    "pr_auc",
    "pr_auc_bootstrap_se",
    "roc_auc",
    "f1",
    "precision",
    "recall",
    "threshold",
    "accuracy",
    "accuracy_all_not_placed",
    "brier",
    "balanced_accuracy",
    "mcc",
    "tp",
    "fp",
    "fn",
    "tn",
)
TEST_KEYS = (*VALIDATION_KEYS[:4], *VALIDATION_KEYS[5:], "ci95")
# The three academic scenarios of docs/placement_study.md (b and c reuse the model of a).
SCENARIOS = {
    "a": "with academics (as stated on the résumé)",
    "b": "academics removed",
    "c": "30% of test résumés with academics blanked",
}


def _read(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise ProblemError(404, "report_not_found", f"No {what} found", f"expected {path.name}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _pick(d: dict[str, Any] | None, keys: tuple[str, ...]) -> dict[str, Any] | None:
    return {k: d.get(k) for k in keys} if d else None


def study(results_dir: str) -> dict[str, Any]:
    s = _read(Path(results_dir) / "summary.json", "placement study summary")
    if s.get("data_provenance") != "synthetic":
        raise ProblemError(409, "unexpected_provenance", "The study summary is not synthetic")
    chosen = s.get("chosen_model") or {}
    ranks = chosen.get("arms") or {}
    warnings: dict[str, list[dict[str, Any]]] = {}
    for w in s.get("grid_edge_warnings") or []:
        warnings.setdefault(str(w.get("arm")), []).append(w)
    arms = [
        {
            "arm": name,
            "kind": a.get("kind"),
            "representation": a.get("representation"),
            "classifier": a.get("classifier"),
            "is_serving_cell": name == chosen.get("serving_cell"),
            "params": a.get("params"),
            "threshold": a.get("threshold"),
            "validation": _pick(a.get("validation"), VALIDATION_KEYS),
            "test": _pick((a.get("test") or {}).get("a"), TEST_KEYS),
            "test_scenarios": {
                k: _pick(v, TEST_KEYS) for k, v in (a.get("test") or {}).items() if k in SCENARIOS
            },
            "validation_rank": (ranks.get(name) or {}).get("validation_rank"),
            "test_rank": (ranks.get(name) or {}).get("test_rank"),
            "feature_dimension": a.get("feature_dimension"),
            "model_size_bytes": a.get("model_size_bytes"),
            "timings": a.get("timings"),
            "diagnostics": a.get("diagnostics"),  # None: not recorded by the run that made it
            "grid_edge_warnings": warnings.get(name, []),
            "config_hash": a.get("config_hash"),
            "finished_at": a.get("finished_at"),
        }
        for name, a in (s.get("arms") or {}).items()
    ]
    registered = s.get("registered") or {}
    candidate = next(
        (
            c
            for c in registered.get("candidates") or []
            if c.get("arm") == chosen.get("serving_cell")
        ),
        None,
    )
    return {
        "data_provenance": "synthetic",
        "banner": s["banner"],
        "model_version": (s.get("registered") or {}).get("model_version")
        or (s.get("explanation") or {}).get("model_version"),
        "protocol": {
            "splits": "train / validation / test, fixed before any result was seen",
            "threshold": "chosen on validation (maximum F1); the test split is scored once",
            "intervals": "95% bootstrap over test rows, paired across arms",
            "tie_test": "paired bootstrap, Holm-adjusted p >= 0.05 means tied "
            "(docs/model_selection.md)",
        },
        "sample_sizes": {
            "rows": (s.get("data") or {}).get("split_counts"),
            "positives": (s.get("data") or {}).get("split_positives"),
        },
        "serving_rank": (chosen.get("arms") or {}).get(chosen.get("serving_cell") or "", {}),
        "selection_rule": s.get("selection"),
        "data": s.get("data"),
        "n_arms_done": s.get("n_arms_done"),
        "arms_missing": s.get("arms_missing"),
        "similarity_ablation": s.get("similarity_ablation"),
        "serving_cell": chosen.get("serving_cell"),
        "serving_statement": chosen.get("statement"),
        "serving_status": chosen.get("status"),
        "selection_role": (s.get("selection") or {}).get("role"),
        "latency_cpu": (s.get("latency") or {}).get("cpu"),
        "explanation_fidelity": (s.get("explanation") or {}).get("fidelity"),
        "serving_paired_difference": chosen.get("paired_test_difference"),
        "serving_best_by_test": chosen.get("best_by_test"),
        # The registered serving model: its calibrated threshold and validation precision and
        # recall (make placement-study-select). None until it has been registered.
        "serving_registered": {
            k: candidate.get(k)
            for k in (
                "threshold",
                "validation_precision",
                "validation_recall",
                "calibration",
                "data_gate_status",
                "artifact_sha256",
            )
        }
        if candidate
        else None,
        "scenarios": SCENARIOS,
        "grid_edge_warnings": s.get("grid_edge_warnings") or [],
        # From the study config (`ceiling`), never from the dataset's audit files.
        "ceiling": s.get("ceiling"),
        "reproducibility": s.get("reproducibility"),
        "finished_at": registered.get("finished_at"),
        "arms": arms,
    }


def college_check(report_dir: str) -> dict[str, Any]:
    r = _read(Path(report_dir) / "quality_report.json", "college import report")
    label = r.get("label") or {}
    return {
        "data_provenance": "real",
        "dataset": r.get("dataset"),
        "source_sha256": r.get("source_sha256"),
        "importer_version": r.get("importer_version"),
        "generated_at": r.get("generated_at"),
        "n_records": r.get("n_records"),
        "label": {
            "field": label.get("field"),
            "positives": label.get("positives"),
            "definition": label.get("definition"),
        },
        "data_gate": r.get("data_gate"),
        "branches": r.get("branches"),
        "end_years": r.get("end_years"),
        "cgpa_missing": r.get("cgpa_missing"),
        "flag_counts": r.get("flag_counts"),
        "use": (
            "Checked only: never combined with the simulated training data. With this few "
            "positives no real-world accuracy can be estimated."
        ),
    }


# ----------------------------------------------------------------------------- study detail


def _arms(results_dir: str) -> dict[str, Any]:
    return dict(
        _read(Path(results_dir) / "summary.json", "placement study summary").get("arms") or {}
    )


def _envelope(payload: dict[str, Any]) -> dict[str, Any]:
    return {"data_provenance": "synthetic", "banner": payload.get("banner") or BANNER, **payload}


BANNER = "SIMULATION: synthetic data, labels are simulated, not real placements"


def cell(results_dir: str, name: str) -> dict[str, Any]:
    if name not in _arms(results_dir):  # also keeps the path inside results_dir
        raise ProblemError(404, "cell_not_found", "No such cell or arm", name)
    folder = Path(results_dir) / name
    return _envelope(
        {
            "cell": _read(folder / "cell.json", f"{name} cell.json"),
            "curves": _read(folder / "curves.json", f"{name} curves.json"),
        }
    )


def compare_matrix(results_dir: str) -> dict[str, Any]:
    return _envelope(_read(Path(results_dir) / "comparison_matrix.json", "comparison matrix"))


def compare(results_dir: str, a: str, b: str) -> dict[str, Any]:
    matrix = compare_matrix(results_dir)
    for pair in matrix.get("pairs", []):
        if (pair["a"], pair["b"]) == (a, b):
            return _envelope({"a": a, "b": b, "scenario": matrix.get("scenario"), **pair})
        if (pair["a"], pair["b"]) == (b, a):  # the stored direction is b - a: flip it
            flipped = {
                k: {
                    **v,
                    "difference": -v["difference"],
                    "ci95": [-v["ci95"][1], -v["ci95"][0]],
                }
                for k, v in pair.items()
                if isinstance(v, dict) and "difference" in v
            }
            return _envelope({"a": a, "b": b, "scenario": matrix.get("scenario"), **flipped})
    raise ProblemError(404, "pair_not_found", "No comparison for this pair", f"{a} vs {b}")


def learning_curves(results_dir: str) -> dict[str, Any]:
    out = {}
    for name in _arms(results_dir):
        path = Path(results_dir) / name / "cell.json"
        if path.is_file():
            out[name] = json.loads(path.read_text(encoding="utf-8")).get("learning_curve")
    return _envelope({"metric": "validation PR-AUC by share of the training split", "arms": out})


def report(results_dir: str) -> dict[str, Any]:
    path = Path(results_dir) / "report.md"
    if not path.is_file():
        raise ProblemError(404, "report_not_found", "No study report found")
    return _envelope({"format": "markdown", "report": path.read_text(encoding="utf-8")})


# ----------------------------------------------------------------------------- similarity


def similarity_validation(validation_dir: str) -> dict[str, Any]:
    """The similarity validation (make similarity-validate): until it has run, thresholds and
    weights are "unvalidated". Pair ids are left out; only the summary is returned."""
    path = Path(validation_dir) / "report.json"
    if not path.is_file():
        return {
            "status": "not_run",
            "data_provenance": "real",
            "message": "thresholds and weights are unvalidated: the similarity validation has "
            "not been run (make similarity-validate)",
        }
    r = json.loads(path.read_text(encoding="utf-8"))
    fit = r.get("weights_fit") or {}
    return {
        "status": "ready",
        "data_provenance": "real",
        "created_utc": r.get("created_utc"),
        "ratings_dataset": r.get("ratings_dataset"),
        "n_ratings": r.get("n_ratings"),
        "n_pairs_scored": r.get("n_pairs_scored"),
        "n_pairs_with_min_raters": r.get("n_pairs_with_min_raters"),
        "krippendorff_alpha_ordinal": r.get("krippendorff_alpha_ordinal"),
        "agreement_sufficient": r.get("agreement_sufficient"),
        "metrics": r.get("metrics"),
        "weights_fit": {"performed": fit.get("performed"), "criteria": fit.get("criteria")},
        "weights_validated": bool(fit.get("performed")),
    }
