"""Train and evaluate the placement model on the SIMULATED UBS datasets (`make placement-sim`).

    python -m ml.placement.train_simulated [--train DIR] [--test DIR] [--out DIR] [--seed N]

CLAUDE.md rule 1 exception: the only real placement data has 3 positives, so the project team
decided to develop the model on a simulation. The datasets stay tagged synthetic and are opened
with `allow_simulated=True`; every output carries `"SIMULATED": true` and data_gate_status
"simulated"; nothing here registers a model for serving. The metrics measure how well the
model recovers the simulator's labelling rule, not real placement accuracy.

Protocol
  * Inputs: the generator's raw fields (`X.numeric_raw`, `X.categorical`, `X.skills`). Its
    precomputed `model_vector` is ignored, so every fitted step lives in our sklearn Pipeline
    (rule 3): scaler, one-hot encoder, skill vectoriser and calibrator, fitted on split
    "train" only.
  * Feature sets: "structured" (counts, marks, branch, year; within 10 positives per
    predictor) and "structured+skills" (adds skill flags; exceeds that limit, comparison only).
  * Models: always-negative and CGPA-only baselines, logistic regression, XGBoost; each
    calibrated with CalibratedClassifierCV (stratified folds on the train split, fixed seed).
  * Selection on split "validation" by PR-AUC; the decision threshold maximises F1 there.
  * The independent test file is scored once, at the end, for every candidate.
  * Metrics: PR-AUC, ROC-AUC, F1, precision, recall, Brier, each with a 95% percentile bootstrap
    interval over test records (B = BOOTSTRAP_SAMPLES, fixed seed), plus positive counts.
  * No time hold-out by batch: almost every simulated record graduates in 2026 (stated in the
    report). Groups are single records: the simulation has no duplicates or team projects.
Outputs: <out>/<timestamp>/{metrics.json, report.md, model.joblib, test_predictions.csv}.
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.datasets import RegisteredDataset, load_json, open_dataset

MODEL_TASK = "placement_ubs"
TRAINER_VERSION = "placement-sim-0.1.0"
DEFAULT_SEED = 20261031
BOOTSTRAP_SAMPLES = 2000
CALIBRATION_FOLDS = 5
DATA_GATE_STATUS = "simulated"

# CLAUDE.md rule 6, checked and reported even though a simulated model is never served.
GATE_MIN_POSITIVES = 150
GATE_MIN_HOLDOUT_POSITIVES = 30
GATE_MIN_POSITIVES_PER_PREDICTOR = 10

CATEGORICAL = ("branch", "graduation_year")
SKILL_MIN_DF = 20
SKILL_SEPARATOR = "|"


# ------------------------------------------------------------------ data


@dataclass(frozen=True)
class Split:
    ids: list[str]
    X: np.ndarray  # object array: numeric columns, categorical columns, joined skills
    y: np.ndarray


@dataclass(frozen=True)
class Data:
    train: Split
    validation: Split
    test: Split
    numeric: list[str]
    fingerprints: dict[str, str]


def _rows(records: list[dict[str, Any]], numeric: list[str]) -> np.ndarray:
    rows = []
    for record in records:
        x = record["X"]
        nums = [float(x["numeric_raw"].get(k) or 0.0) for k in numeric]
        cats = [str(x["categorical"].get(k, "")) for k in CATEGORICAL]
        skills = SKILL_SEPARATOR.join(s.strip().lower() for s in x.get("skills") or [])
        rows.append([*nums, *cats, skills])
    return np.array(rows, dtype=object)


def _split(records: list[dict[str, Any]], numeric: list[str]) -> Split:
    return Split(
        ids=[r["resume_id"] for r in records],
        X=_rows(records, numeric),
        y=np.array([int(r["y"]) for r in records]),
    )


def _payload(dataset: RegisteredDataset) -> dict[str, Any]:
    payload = load_json(dataset)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"{dataset.manifest.name}: expected {{'records': [...]}}")
    return payload


def load_data(train_dir: Path, test_dir: Path) -> Data:
    train_ds = open_dataset(train_dir, allow_simulated=True)
    test_ds = open_dataset(test_dir, allow_simulated=True)
    train_records = _payload(train_ds)["records"]
    test_records = _payload(test_ds)["records"]
    numeric = sorted(train_records[0]["X"]["numeric_raw"])
    overlap = {r["resume_id"] for r in train_records} & {r["resume_id"] for r in test_records}
    if overlap:
        raise ValueError(f"{len(overlap)} resume ids appear in both train and test")
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for record in train_records:
        by_split[record["split"]].append(record)
    return Data(
        train=_split(by_split["train"], numeric),
        validation=_split(by_split["validation"], numeric),
        test=_split(test_records, numeric),
        numeric=numeric,
        fingerprints={
            train_ds.manifest.name: train_ds.manifest.sha256,
            test_ds.manifest.name: test_ds.manifest.sha256,
        },
    )


# ------------------------------------------------------------------ models


class AlwaysNegative(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Predicts the training prevalence for everyone: the floor every model must beat."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "AlwaysNegative":
        self.classes_ = np.array([0, 1])
        self.prevalence_ = float(np.mean(y))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = np.full(len(x), self.prevalence_)
        return np.column_stack([1 - p, p])


def split_skills(text: str) -> list[str]:
    return [t for t in text.split(SKILL_SEPARATOR) if t]


def _columns(numeric: list[str], *, skills: bool, only: list[str] | None = None) -> list[Any]:
    n = len(numeric)
    num_idx = [numeric.index(c) for c in only] if only else list(range(n))
    steps: list[Any] = [("num", StandardScaler(), num_idx)]
    if not only:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore"), [n, n + 1]))
    if skills:
        vectoriser = CountVectorizer(
            tokenizer=split_skills,
            token_pattern=None,
            lowercase=False,
            binary=True,
            min_df=SKILL_MIN_DF,
        )
        steps.append(("skills", vectoriser, n + len(CATEGORICAL)))
    return steps


def _calibrated(features: ColumnTransformer, estimator: Any, seed: int) -> CalibratedClassifierCV:
    folds = StratifiedKFold(n_splits=CALIBRATION_FOLDS, shuffle=True, random_state=seed)
    pipeline = Pipeline([("features", features), ("model", estimator)])
    return CalibratedClassifierCV(pipeline, method="sigmoid", cv=folds)


def candidates(numeric: list[str], seed: int, positives: int) -> dict[str, dict[str, Any]]:
    def lr() -> LogisticRegression:
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)

    def xgb() -> XGBClassifier:
        return XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=1.0,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=4,
        )

    def ct(**kw: Any) -> ColumnTransformer:
        return ColumnTransformer(_columns(numeric, **kw), sparse_threshold=0.0)

    return {
        "baseline_prevalence": {"estimator": AlwaysNegative(), "feature_set": "none"},
        "baseline_cgpa_logistic": {
            "estimator": _calibrated(ct(skills=False, only=["cgpa"]), lr(), seed),
            "feature_set": "cgpa",
        },
        "logistic_structured": {
            "estimator": _calibrated(ct(skills=False), lr(), seed),
            "feature_set": "structured",
        },
        "xgboost_structured": {
            "estimator": _calibrated(ct(skills=False), xgb(), seed),
            "feature_set": "structured",
        },
        "logistic_structured_skills": {
            "estimator": _calibrated(ct(skills=True), lr(), seed),
            "feature_set": "structured+skills",
        },
        "xgboost_structured_skills": {
            "estimator": _calibrated(ct(skills=True), xgb(), seed),
            "feature_set": "structured+skills",
        },
    }


def n_predictors(estimator: Any) -> int:
    """Number of model inputs after the fitted feature step (first calibration fold)."""
    if isinstance(estimator, AlwaysNegative):
        return 0
    fitted = estimator.calibrated_classifiers_[0].estimator
    return len(fitted.named_steps["features"].get_feature_names_out())


# ------------------------------------------------------------------ metrics


def threshold_max_f1(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
    }


def bootstrap(
    y: np.ndarray, p: np.ndarray, threshold: float, seed: int, samples: int
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    n = len(y)
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for key, value in point_metrics(y[idx], p[idx], threshold).items():
            draws.setdefault(key, []).append(value)
    point = point_metrics(y, p, threshold)
    return {
        key: {
            "value": round(point[key], 4),
            "ci_low": round(float(np.percentile(vals, 2.5)), 4),
            "ci_high": round(float(np.percentile(vals, 97.5)), 4),
        }
        for key, vals in draws.items()
    }


def gate(data: Data, predictors: int) -> dict[str, Any]:
    positives = int(data.train.y.sum() + data.validation.y.sum() + data.test.y.sum())
    holdout = int(data.test.y.sum())
    train_pos = int(data.train.y.sum())
    checks: dict[str, tuple[float, int]] = {
        "positives_overall": (positives, GATE_MIN_POSITIVES),
        "positives_holdout": (holdout, GATE_MIN_HOLDOUT_POSITIVES),
        "train_positives_per_predictor": (
            round(train_pos / max(predictors, 1), 2),
            GATE_MIN_POSITIVES_PER_PREDICTOR,
        ),
    }
    passed = bool(all(value >= minimum for value, minimum in checks.values()))
    return {"checks": checks, "criteria_met": passed, "status": DATA_GATE_STATUS}


# ------------------------------------------------------------------ run


def run(
    train_dir: Path,
    test_dir: Path,
    out_root: Path,
    seed: int,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    data = load_data(train_dir, test_dir)
    models = candidates(data.numeric, seed, int(data.train.y.sum()))
    results: dict[str, Any] = {}
    fitted: dict[str, Any] = {}
    for name, spec in models.items():
        estimator = spec["estimator"].fit(data.train.X, data.train.y)
        fitted[name] = estimator
        p_val = estimator.predict_proba(data.validation.X)[:, 1]
        threshold = threshold_max_f1(data.validation.y, p_val)
        predictors = n_predictors(estimator)
        results[name] = {
            "feature_set": spec["feature_set"],
            "n_predictors": predictors,
            "within_10_positives_per_predictor": bool(
                predictors == 0
                or data.train.y.sum() / predictors >= GATE_MIN_POSITIVES_PER_PREDICTOR
            ),
            "threshold_from_validation": round(threshold, 4),
            "validation": {
                k: round(v, 4)
                for k, v in point_metrics(data.validation.y, p_val, threshold).items()
            },
        }

    models_only = [n for n in results if not n.startswith("baseline")]
    eligible = [n for n in models_only if results[n]["within_10_positives_per_predictor"]]
    # With too few positives for every feature set, the best model is still reported, but
    # the gate below records that the per-predictor criterion is not met.
    pool = eligible or models_only
    selected = max(pool, key=lambda n: results[n]["validation"]["pr_auc"])

    # The test file is scored once, here, for every candidate.
    test_scores: dict[str, np.ndarray] = {}
    for name, estimator in fitted.items():
        p_test = estimator.predict_proba(data.test.X)[:, 1]
        test_scores[name] = p_test
        results[name]["test"] = bootstrap(
            data.test.y,
            p_test,
            results[name]["threshold_from_validation"],
            seed,
            bootstrap_samples,
        )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = out_root / stamp
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "SIMULATED": True,
        "warning": (
            "Trained and evaluated on simulated placements. These numbers describe how well "
            "the model recovers the simulator's labelling rule, not real placement accuracy."
        ),
        "task": MODEL_TASK,
        "trainer_version": TRAINER_VERSION,
        "created_utc": stamp,
        "seed": seed,
        "dataset_fingerprints": data.fingerprints,
        "counts": {
            s: {"n": len(getattr(data, s).y), "positives": int(getattr(data, s).y.sum())}
            for s in ("train", "validation", "test")
        },
        "fold_scheme": (
            f"fit on split=train; calibration StratifiedKFold({CALIBRATION_FOLDS}, shuffle, "
            f"seed={seed}) inside train; selection and threshold on split=validation; "
            "independent test file scored once"
        ),
        "time_holdout": "not possible: simulated graduation years are almost all 2026",
        "bootstrap": {"samples": bootstrap_samples, "seed": seed, "interval": "95% percentile"},
        "selected_model": selected,
        "data_gate": gate(data, results[selected]["n_predictors"]),
        "models": results,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report_markdown(metrics), encoding="utf-8")
    joblib.dump(
        {
            "SIMULATED": True,
            "model": fitted[selected],
            "metrics_file": "metrics.json",
            "data_gate_status": DATA_GATE_STATUS,
            "numeric_columns": data.numeric,
        },
        out / "model.joblib",
    )
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["resume_id", "y_simulated", "p_selected_model"])
        for rid, y, p in zip(data.test.ids, data.test.y, test_scores[selected], strict=True):
            writer.writerow([rid, int(y), round(float(p), 6)])
    metrics["output_dir"] = str(out)
    return metrics


def _fmt(m: dict[str, float]) -> str:
    return f"{m['value']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"


def report_markdown(metrics: dict[str, Any]) -> str:
    c = metrics["counts"]
    g = metrics["data_gate"]
    lines = [
        "# Placement model (UBS): SIMULATED data",
        "",
        f"> **{metrics['warning']}**",
        "",
        f"Trainer {metrics['trainer_version']}, seed {metrics['seed']}, {metrics['created_utc']}.",
        "Datasets: "
        + ", ".join(f"{k} `{v[:16]}…`" for k, v in metrics["dataset_fingerprints"].items())
        + ".",
        f"Train {c['train']['n']} ({c['train']['positives']} positive), validation "
        f"{c['validation']['n']} ({c['validation']['positives']}), test {c['test']['n']} "
        f"({c['test']['positives']}).",
        f"Fold scheme: {metrics['fold_scheme']}. Time hold-out: {metrics['time_holdout']}.",
        "",
        f"Selected on validation PR-AUC: **{metrics['selected_model']}**. Data gate criteria "
        f"{'met' if g['criteria_met'] else 'not met'} ({g['checks']}); status `{g['status']}`, "
        "so the model is not served.",
        "",
        "Test file, 95% bootstrap intervals; threshold chosen on validation:",
        "",
        "| Model | Features | Predictors | ≥10 pos/predictor | PR-AUC | ROC-AUC | F1 | Brier |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in metrics["models"].items():
        t = r["test"]
        lines.append(
            f"| {name} | {r['feature_set']} | {r['n_predictors']} | "
            f"{'yes' if r['within_10_positives_per_predictor'] else 'no'} | {_fmt(t['pr_auc'])} | "
            f"{_fmt(t['roc_auc'])} | {_fmt(t['f1'])} | {_fmt(t['brier'])} |"
        )
    lines += [
        "",
        f"Test prevalence {c['test']['positives'] / c['test']['n']:.3f} is the PR-AUC of a "
        "random ranking.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, default=Path("data/datasets/ubs_simulation_train"))
    parser.add_argument("--test", type=Path, default=Path("data/datasets/ubs_simulation_test"))
    parser.add_argument("--out", type=Path, default=Path("data/results/placement_sim"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    metrics = run(args.train, args.test, args.out, args.seed)
    print(report_markdown(metrics))
    print(f"outputs: {metrics['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
