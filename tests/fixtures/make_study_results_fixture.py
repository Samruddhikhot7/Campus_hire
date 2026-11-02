"""Write the TINY FIXTURE placement-study results (tests and the admin dashboard's tests only).

    python tests/fixtures/make_study_results_fixture.py

Writes tests/fixtures/FIXTURE_study_results/ in the shape of results/placement_study/
(summary.json, comparison_matrix.json, report.md, <arm>/cell.json, <arm>/curves.json) for all
17 arms, and tests/fixtures/FIXTURE_study_api.json: what the admin routes under
/admin/placement-study return for it (app/services/admin_reports.py), read by the Vitest and
Playwright tests of the dashboard.

Every score is drawn from a seeded random generator and scored with the study's own metric
code (ml/placement_study/metrics.py, run._curves, report.comparison_matrix). They are FIXTURE
values: not results of any model on any data.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from app.services import admin_reports  # noqa: E402
from ml.placement_study import cells as cl  # noqa: E402
from ml.placement_study import metrics as pm  # noqa: E402
from ml.placement_study import report, run  # noqa: E402

OUT = Path(__file__).parent / "FIXTURE_study_results"
API_OUT = Path(__file__).parent / "FIXTURE_study_api.json"
BANNER = "SIMULATION: synthetic data, labels are simulated, not real placements"
SEED = 20261101
N = {"train": 600, "validation": 120, "test": 160}
RATE = 0.1
SAMPLES = 200
SERVING = "tfidf_bert__random_forest"
# How well each arm separates the classes (FIXTURE strength of the signal, not a result).
STRENGTH = {
    "tfidf": 1.0,
    "word2vec": 0.6,
    "tfidf_word2vec": 1.1,
    "tfidf_bert": 1.3,
    "structured": 1.2,
    "hybrid": 1.4,
    "none": 0.0,
}
CLASSIFIER_SHIFT = {"logreg": 0.1, "random_forest": 0.0, "svc": -0.1, "gradient_boosting": 0.15}


def labels(rng: np.random.Generator, n: int) -> np.ndarray:
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, max(2, round(RATE * n)), replace=False)] = 1
    return y


def scores(rng: np.random.Generator, y: np.ndarray, strength: float) -> np.ndarray:
    z = strength * y + rng.normal(0, 1, len(y)) - 2.0
    return 1 / (1 + np.exp(-z))


def diagnostics(rep: str, dim: int) -> dict[str, Any] | None:
    if rep in ("none", "structured"):
        return {
            "feature_dimension": dim,
            "tfidf_vocabulary": {},
            "svd_explained_variance": {},
            "pca_explained_variance": {},
            "embedding_coverage": {},
        }
    out: dict[str, Any] = {
        "feature_dimension": dim,
        "tfidf_vocabulary": {},
        "svd_explained_variance": {},
        "pca_explained_variance": {},
        "embedding_coverage": {},
    }
    if "tfidf" in rep:
        key = "features" if rep == "tfidf" else "features/tfidf_svd/tfidf"
        out["tfidf_vocabulary"][key] = 1200
    if rep in ("tfidf_word2vec", "tfidf_bert"):
        out["svd_explained_variance"]["features/tfidf_svd/svd"] = {
            "components": 32,
            "explained_variance": 0.41,
        }
    if rep == "tfidf_bert":
        out["pca_explained_variance"]["features/bert/pca"] = {
            "components": 16,
            "explained_variance": 0.63,
        }
        out["embedding_coverage"]["features/bert/bert"] = {
            "kind": "frozen BERT word pieces (chunked): no out-of-vocabulary tokens",
            "value": None,
        }
    if "word2vec" in rep:
        key = "features/w2v" if rep == "word2vec" else "features/w2v_idf/w2v"
        out["embedding_coverage"][key] = {
            "kind": "share of training tokens with a pretrained vector",
            "value": 0.87,
        }
    return out


def build(out_root: Path) -> None:
    rng = np.random.default_rng(SEED)
    y_val, y_test = labels(rng, N["validation"]), labels(rng, N["test"])
    ids = [f"FIXTURE-{i:04d}" for i in range(N["test"])]
    indices = pm.bootstrap_indices(N["test"], SAMPLES, SEED)
    environment = {
        "python": "FIXTURE",
        "platform": "FIXTURE",
        "libraries": {"scikit-learn": "FIXTURE", "numpy": "FIXTURE"},
    }
    results: dict[str, dict[str, Any]] = {}
    for name in cl.ALL_ARMS:
        a = cl.arm(name)
        rep = a.representation
        strength = STRENGTH["structured" if rep == "hybrid" else rep] if a.kind != "control" else 0
        strength = max(0.0, strength + CLASSIFIER_SHIFT.get(a.classifier, 0.0))
        p_val = scores(rng, y_val, strength)
        tests = {"a": scores(rng, y_test, strength)}
        if a.kind != "control":
            tests["b"] = scores(rng, y_test, max(0.0, strength - 0.3))
            tests["c"] = scores(rng, y_test, max(0.0, strength - 0.1))
        threshold = np.inf if a.classifier == "majority" else pm.best_f1_threshold(y_val, p_val)
        if a.classifier == "majority":
            p_val = np.zeros_like(p_val)
            tests = {k: np.zeros_like(v) for k, v in tests.items()}
        scenario = {}
        for key, p in tests.items():
            point = pm.compute(y_test, p, threshold)
            boot = pm.bootstrap(y_test, p, threshold, indices)
            point["ci95"] = {m: pm.interval(v) for m, v in boot.items()}
            scenario[key] = point
        validation = pm.compute(y_val, p_val, threshold)
        val_boot = np.array(
            [
                pm.average_precision(y_val[i], p_val[i]) or np.nan
                for i in pm.bootstrap_indices(N["validation"], SAMPLES, SEED + 1)
            ]
        )
        validation["pr_auc_bootstrap_se"] = float(np.nanstd(val_boot, ddof=1))
        curve = (
            []
            if a.kind == "control" or a.classifier == "majority"
            else [
                {
                    "fraction": f,
                    "n_train": round(f * N["train"]),
                    "n_train_positives": round(f * N["train"] * RATE),
                    "validation_pr_auc": pm.average_precision(
                        y_val, scores(np.random.default_rng(SEED + i), y_val, strength * f)
                    ),
                }
                for i, f in enumerate((0.1, 0.25, 0.5, 1.0))
            ]
        )
        dim = {
            "tfidf": 1200,
            "word2vec": 300,
            "tfidf_word2vec": 332,
            "tfidf_bert": 48,
            "structured": 40,
            "hybrid": 88,
            "none": 40,
        }[rep]
        warnings = (
            [
                {
                    "arm": name,
                    "param": "C",
                    "value": 0.001,
                    "edge": "low",
                    "action": "grid widened to 0.0001; re-run",
                    "round": 1,
                }
            ]
            if name == "tfidf__svc"
            else []
        )
        results[name] = {
            "data_provenance": "synthetic",
            "banner": BANNER,
            "arm": name,
            "kind": a.kind,
            "representation": rep if rep != "hybrid" else "hybrid(tfidf_bert)",
            "classifier": a.classifier,
            "params": {"FIXTURE": True},
            "search": [],
            "grid_edge_warnings": warnings,
            "threshold": None if np.isinf(threshold) else float(threshold),
            "threshold_rule": "maximises F1 on validation (scenario a)",
            "validation": validation,
            "test": scenario,
            "learning_curve": curve,
            "feature_dimension": dim,
            "diagnostics": diagnostics(rep, dim),
            "model_size_bytes": 1000 * (dim + 10),
            "timings": {
                "representation_fit_seconds": 0.01 * dim,
                "classifier_fit_seconds": 0.5 + CLASSIFIER_SHIFT.get(a.classifier, 0),
                "inference_seconds_per_1000": 0.002 * dim,
            },
            "seed": SEED,
            "environment": environment,
            "config_hash": "FIXTURE",
            "finished_at": "2026-11-01T00:00:00+00:00",
        }
        folder = out_root / name
        folder.mkdir(parents=True, exist_ok=True)
        curves = run._curves(y_test, tests["a"], threshold, ids, y_val, p_val)
        curves.update(
            {
                "data_provenance": "synthetic",
                "banner": BANNER,
                "arm": name,
                "learning_curve": curve,
                "academic_scenarios": scenario,
            }
        )
        (folder / "curves.json").write_text(json.dumps(curves, default=run._json) + "\n")
        (folder / "cell.json").write_text(json.dumps(results[name], indent=1, default=run._json))
        np.savez_compressed(folder / "scores.npz", test_a=tests["a"])

    pairs = report.comparison_matrix(out_root, results, y_test, SAMPLES, SEED)
    for name in cl.ALL_ARMS:
        (out_root / name / "scores.npz").unlink()  # binary scores stay out of the fixture
    (out_root / "comparison_matrix.json").write_text(
        json.dumps(
            {"data_provenance": "synthetic", "banner": BANNER, "scenario": "a", "pairs": pairs},
            indent=1,
        )
    )
    chosen = report.chosen_model(SERVING, results, pairs)
    assert chosen is not None, "every arm is in the fixture, so the serving cell is ranked"
    positives = {
        "train": round(RATE * N["train"]),
        "validation": int(y_val.sum()),
        "test": int(y_test.sum()),
    }
    summary = {
        "data_provenance": "synthetic",
        "banner": BANNER,
        "study": "FIXTURE_placement_study",
        "data": {
            "FIXTURE_train": {
                "sha256": "FIXTURE" + "0" * 57,
                "file": "FIXTURE_records.json",
                "synthetic": True,
            },
            "FIXTURE_test": {
                "sha256": "FIXTURE" + "1" * 57,
                "file": "FIXTURE_records.json",
                "synthetic": True,
            },
            "split_counts": N,
            "split_positives": positives,
        },
        "n_arms_done": len(results),
        "arms_missing": [],
        "similarity_ablation": "not evaluated on synthetic data (the dataset has no job posting)",
        "grid_edge_warnings": [w for r in results.values() for w in r["grid_edge_warnings"]],
        "arms": {
            n: {
                k: r[k]
                for k in (
                    "kind",
                    "representation",
                    "classifier",
                    "params",
                    "threshold",
                    "validation",
                    "test",
                    "feature_dimension",
                    "model_size_bytes",
                    "timings",
                    "diagnostics",
                    "config_hash",
                    "finished_at",
                    "environment",
                )
            }
            for n, r in results.items()
        },
        "ceiling": {"pr_auc": 0.9, "roc_auc": 0.95, "source": "FIXTURE ceiling source note"},
        "reproducibility": {
            "seed": SEED,
            "config_hash": "FIXTURE",
            "config": {"study": "FIXTURE", "seed": SEED},
            "first_arm_finished_at": "2026-11-01T00:00:00+00:00",
            "last_arm_finished_at": "2026-11-01T00:00:00+00:00",
            "fit_seconds_total": 12.5,
            "fit_seconds_by_arm": {},
            "arm_environments": [environment],
            "arms_without_environment": [],
            "aggregated_with": environment,
            "aggregated_at": "2026-11-01T00:00:00+00:00",
        },
        "selection": {
            "rule": "docs/model_selection.md",
            "role": "information only: the serving cell is fixed by project decision",
        },
        "chosen_model": chosen,
        "latency": {},
        "explanation": {
            "fidelity": {
                "kind": "companion",
                "n": N["validation"],
                "spearman": 0.5,
                "label_agreement": 0.9,
            }
        },
        "registered": {
            "candidates": [
                {
                    "name": "serving_choice",
                    "arm": SERVING,
                    "threshold": 0.3,
                    "validation_precision": 0.4,
                    "validation_recall": 0.5,
                    "calibration": {"method": "FIXTURE sigmoid"},
                    "data_gate_status": "passed (synthetic: not evidence for real students)",
                    "artifact_sha256": "FIXTURE",
                }
            ],
            "model_version": "FIXTURE-placement-study:serving_choice:" + SERVING,
            "finished_at": "2026-11-01T00:00:00+00:00",
        },
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out_root / "report.md").write_text(
        f"# FIXTURE placement study report\n\n{BANNER}\n\n{chosen['statement']}\n"
    )


def finite(x: Any) -> Any:
    """As the API serialises them: an infinite or missing float becomes null."""
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build(OUT)
    d = str(OUT)
    api = {
        "FIXTURE": "responses of /admin/placement-study* for tests/fixtures/FIXTURE_study_results",
        "study": admin_reports.study(d),
        "cells": {n: admin_reports.cell(d, n) for n in cl.ALL_ARMS},
        "compare_matrix": admin_reports.compare_matrix(d),
        "learning_curves": admin_reports.learning_curves(d),
        "report": admin_reports.report(d),
    }
    API_OUT.write_text(json.dumps(finite(api), default=str, allow_nan=False) + "\n")
    print(f"wrote {OUT} and {API_OUT}")


if __name__ == "__main__":
    main()
