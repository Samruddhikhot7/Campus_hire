"""Placement training: python -m ml.placement.train --config configs/placement.yaml

1. Open the registered applications dataset (refuses synthetic data; CLAUDE.md rule 1).
2. Leakage audit (ml/placement/leakage.py). Any problem: exit 1, nothing trained.
3. Data gate (ml/placement/gate.py) on the latest batch as the time hold-out. Not passed:
   write gate.json, report.md and a registry record with status gate_failed, print exactly
   how many more positives are needed, exit 3. Nothing is trained for serving.
4. Gate passed: on the development batches, outer StratifiedGroupKFold (groups = students and
   near-duplicate résumé clusters) with GridSearchCV nested inside on each training part,
   Platt/isotonic calibration fitted inside the folds, out-of-fold predictions for every
   model. The model with the best out-of-fold PR-AUC among LR, RF and XGBoost is chosen; the
   F1-optimal threshold is chosen on the same out-of-fold predictions. Baselines (prevalence,
   CGPA only) and the experimental SMOTE-NC arm are evaluated alongside, never chosen.
5. Refit on all development data; score the hold-out batch once. Ablation: the chosen model
   without the similarity features, on identical folds and the same hold-out; paired
   bootstrap of the difference. Bootstrap replicates of the chosen model give a 95% interval
   per prediction.
6. Write model.joblib, metrics.json, model_card.md and registry.json (status candidate; an
   admin promotes it). Accuracy is never computed.

Exit codes: 0 candidate written, 1 leakage audit failed, 2 dataset missing or refused,
3 data gate not passed.
"""

import argparse
import hashlib
import json
import sys
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from ml.datasets import DatasetRefusedError, load_jsonl, manifest_extras, open_dataset
from ml.placement import config as placement_config
from ml.placement import estimators, gate, leakage, model_card
from ml.placement import metrics as pm
from ml.placement.features import columns, n_predictors
from ml.placement.matrix import to_matrix
from ml.role_study.groups import GroupConfig, split_groups
from ml.role_study.protocol import quiet

TRAINER_VERSION = "placement-train-0.1.0"
NAMESPACE = uuid.UUID("7b0f4d2c-1e6a-4c3b-9a8d-5f2e1c0b2026")
EXIT_LEAKAGE, EXIT_DATA, EXIT_GATE = 1, 2, 3


class TrainingRefusedError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _groups(rows: Sequence[dict[str, Any]], seed: int) -> np.ndarray:
    """Students stay together; so do near-duplicate and shared-project résumés."""
    students = {s: i for i, s in enumerate(sorted({str(r["student_ref"]) for r in rows}))}
    texts = [str(r.get("text_masked") or "") for r in rows]
    projects = [list(r.get("project_names") or []) for r in rows]
    text_groups, _ = split_groups(texts, projects, GroupConfig(), seed)
    parent = list(range(len(students)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_by_text_group: dict[int, int] = {}
    for r, tg in zip(rows, text_groups, strict=True):
        s = students[str(r["student_ref"])]
        if tg in first_by_text_group:
            parent[find(s)] = find(first_by_text_group[tg])
        else:
            first_by_text_group[tg] = s
    return np.array([find(students[str(r["student_ref"])]) for r in rows])


def _splits(
    y: np.ndarray, groups: np.ndarray, k: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    k = max(2, min(k, len(np.unique(groups)), int(y.sum()), int((1 - y).sum())))
    with quiet():
        return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups))


def fit_calibrated(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    numeric: list[str],
    categorical: list[str],
    cfg: dict[str, Any],
    seed: int,
    params: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Grid search (unless params are given) and calibration, on this training data only."""
    model, grid = estimators.build(name, numeric, categorical, cfg, seed)
    inner = _splits(y, groups, cfg["cv"]["inner_folds"], seed)
    with quiet():
        if params is None and grid:
            search = GridSearchCV(
                model,
                grid,
                cv=inner,
                scoring="average_precision",
                refit=False,
                error_score="raise",
                n_jobs=cfg["cv"].get("n_jobs", 1),
            )
            search.fit(X, y)
            params = dict(search.best_params_)
        params = params or {}
        chosen = clone(model).set_params(**params)
        if name == "baseline_prevalence":
            return chosen.fit(X, y), params
        calibrated = CalibratedClassifierCV(
            chosen, method=cfg.get("calibration", {}).get("method", "sigmoid"), cv=inner
        )
        return calibrated.fit(X, y), params


def _proba(model: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(X))[:, 1]


def _oof(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    outer: list,
    numeric: list[str],
    categorical: list[str],
    cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    oof = np.zeros(len(y))
    chosen = []
    for f, (train, test) in enumerate(outer):
        model, params = fit_calibrated(
            name, X[train], y[train], groups[train], numeric, categorical, cfg, seed + f
        )
        oof[test] = _proba(model, X[test])
        chosen.append(params)
    return oof, chosen


def _with_ci(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    point = pm.compute(y, p, threshold)
    point["ci95"] = pm.bootstrap(y, p, groups, threshold, cfg["bootstrap"]["samples"], seed)
    return point


def _record(
    run_id: uuid.UUID,
    cfg: dict[str, Any],
    dataset: Any,
    status: str,
    gate_result: gate.GateResult,
    metrics: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": str(run_id),
        "name": f"{cfg['task']}",
        "task": cfg["task"],
        "version": f"{TRAINER_VERSION}:{str(run_id)[:8]}",
        "dataset_name": dataset.manifest.name,
        "data_fingerprint": dataset.manifest.sha256,
        "synthetic": dataset.manifest.synthetic,
        "data_gate_status": gate_result.status,
        "status": status,
        "metrics": {"gate": gate_result.to_dict(), **metrics},
        **extra,
    }


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    started = datetime.now(UTC)
    seed = int(cfg["seed"])
    try:
        dataset = open_dataset(Path(cfg["dataset"]))
    except FileNotFoundError:
        raise TrainingRefusedError(
            EXIT_DATA,
            f"no registered placement dataset at {cfg['dataset']} (make placement-dataset)",
        ) from None
    except DatasetRefusedError as exc:
        raise TrainingRefusedError(EXIT_DATA, f"dataset refused: {exc}") from None
    extras = manifest_extras(dataset)
    rows = [r for r in load_jsonl(dataset) if r.get("label") in (0, 1)]
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    run_id = uuid.uuid5(NAMESPACE, f"{dataset.manifest.sha256}|{stamp}")
    out = Path(cfg["output_dir"]) / stamp
    out.mkdir(parents=True, exist_ok=True)

    audit = leakage.audit(rows, cfg, extras.get("companies", []))
    (out / "leakage_audit.json").write_text(json.dumps(audit.summary(), indent=1, default=str))
    if not audit.passed:
        raise TrainingRefusedError(
            EXIT_LEAKAGE,
            f"leakage audit failed with {len(audit.problems)} problems; "
            f"see {out}/leakage_audit.json",
        )

    numeric, categorical = columns(cfg)
    batches = sorted({int(r["batch"]) for r in rows if r.get("batch") is not None})
    holdout_batch = batches[-1] if batches else None
    hold_idx = [
        i
        for i, r in enumerate(rows)
        if holdout_batch is not None and r.get("batch") == holdout_batch
    ]
    dev_idx = [i for i in range(len(rows)) if i not in set(hold_idx)]
    hold = [rows[i] for i in hold_idx]
    dev = [rows[i] for i in dev_idx]
    gate_result = gate.evaluate(
        positives_holdout=sum(r["label"] for r in hold),
        positives_training=sum(r["label"] for r in dev),
        n_predictors=n_predictors(dev, numeric, categorical),
        thresholds=cfg["gate"],
    )
    (out / "gate.json").write_text(json.dumps(gate_result.to_dict(), indent=1))
    base_metrics = {
        "n_rows": len(rows),
        "holdout_batch": holdout_batch,
        "batches": batches,
        "leakage_audit": {"passed": True, "n_warnings": len(audit.warnings)},
    }
    if not gate_result.passed:
        record = _record(
            run_id,
            cfg,
            dataset,
            "gate_failed",
            gate_result,
            base_metrics,
            artifact_uri=None,
            hyperparams={},
            algorithm=None,
        )
        record["model_card"] = model_card.gate_failed(record, cfg)
        (out / "registry.json").write_text(json.dumps(record, indent=1, default=str))
        (out / "report.md").write_text(record["model_card"])
        raise TrainingRefusedError(EXIT_GATE, gate_result.message() + f" Details: {out}/gate.json")

    X_dev = to_matrix([r["features"] for r in dev], numeric, categorical)
    y_dev = np.array([r["label"] for r in dev])
    X_hold = to_matrix([r["features"] for r in hold], numeric, categorical)
    y_hold = np.array([r["label"] for r in hold])
    g_all = _groups(rows, seed)
    g_dev, g_hold = g_all[dev_idx], g_all[hold_idx]
    outer = _splits(y_dev, g_dev, cfg["cv"]["outer_folds"], seed)
    names = list(estimators.BASELINES + estimators.MAIN)
    if cfg["models"].get("smote_nc_logreg", {}).get("enabled"):
        names += list(estimators.EXPERIMENTAL)

    oof: dict[str, np.ndarray] = {}
    fold_params: dict[str, list[dict[str, Any]]] = {}
    for name in names:
        oof[name], fold_params[name] = _oof(
            name, X_dev, y_dev, g_dev, outer, numeric, categorical, cfg, seed
        )
    dev_pr_auc = {n: pm.compute(y_dev, oof[n], 0.5)["pr_auc"] for n in names}
    chosen = max(estimators.MAIN, key=lambda n: dev_pr_auc[n] or -1.0)
    threshold = pm.best_f1_threshold(y_dev, oof[chosen])

    results: dict[str, Any] = {}
    final_models: dict[str, Any] = {}
    final_params: dict[str, dict[str, Any]] = {}
    for name in names:
        model, params = fit_calibrated(name, X_dev, y_dev, g_dev, numeric, categorical, cfg, seed)
        final_models[name], final_params[name] = model, params
        thr = threshold if name == chosen else pm.best_f1_threshold(y_dev, oof[name])
        p_hold = _proba(model, X_hold)
        results[name] = {
            "kind": "baseline"
            if name in estimators.BASELINES
            else "experimental"
            if name in estimators.EXPERIMENTAL
            else "model",
            "validation_oof": pm.compute(y_dev, oof[name], thr),
            "holdout": _with_ci(y_hold, p_hold, g_hold, thr, cfg, seed),
            "params": params,
            "fold_params": fold_params[name],
        }

    # Ablation: the chosen model without the similarity features, identical folds and hold-out.
    drop = cfg.get("ablation", {}).get("drop_group", "similarity")
    num_ab, cat_ab = columns(cfg, drop_group=drop)
    X_dev_ab = to_matrix([r["features"] for r in dev], num_ab, cat_ab)
    X_hold_ab = to_matrix([r["features"] for r in hold], num_ab, cat_ab)
    oof_ab, _ = _oof(chosen, X_dev_ab, y_dev, g_dev, outer, num_ab, cat_ab, cfg, seed)
    model_ab, _ = fit_calibrated(chosen, X_dev_ab, y_dev, g_dev, num_ab, cat_ab, cfg, seed)
    p_hold = _proba(final_models[chosen], X_hold)
    p_hold_ab = _proba(model_ab, X_hold_ab)
    samples = cfg["bootstrap"]["samples"]
    ablation = {
        "dropped_group": drop,
        "dropped_features": sorted(set(numeric + categorical) - set(num_ab + cat_ab)),
        "holdout": {
            m: pm.paired_difference(y_hold, p_hold, p_hold_ab, g_hold, samples, seed, m)
            for m in ("pr_auc", "roc_auc")
        },
        "validation_oof": {
            m: pm.paired_difference(y_dev, oof[chosen], oof_ab, g_dev, samples, seed, m)
            for m in ("pr_auc", "roc_auc")
        },
    }

    # Bootstrap replicates of the chosen model (fixed hyper-parameters): per-prediction intervals.
    rng = np.random.default_rng(seed)
    unique = np.unique(g_dev)
    replicates = []
    for b in range(cfg["bootstrap"]["prediction_models"]):
        idx = np.concatenate([np.flatnonzero(g_dev == g) for g in rng.choice(unique, len(unique))])
        if len(np.unique(y_dev[idx])) < 2:
            continue
        rep, _ = fit_calibrated(
            chosen,
            X_dev[idx],
            y_dev[idx],
            g_dev[idx],
            numeric,
            categorical,
            cfg,
            seed + 1 + b,
            params=final_params[chosen],
        )
        replicates.append(rep)

    artifact = {
        "trainer": TRAINER_VERSION,
        "run_id": str(run_id),
        "algorithm": chosen,
        "model": final_models[chosen],
        "replicates": replicates,
        "numeric": numeric,
        "categorical": categorical,
        "threshold": threshold,
        "bands": cfg["bands"],
        "data_fingerprint": dataset.manifest.sha256,
    }
    joblib.dump(artifact, out / "model.joblib")
    artifact_sha = hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest()
    metrics = {
        **base_metrics,
        "chosen": chosen,
        "selection": "highest out-of-fold PR-AUC on the development batches (LR, RF, XGBoost)",
        "validation_pr_auc": dev_pr_auc,
        "threshold": threshold,
        "n_dev": len(dev),
        "n_holdout": len(hold),
        "models": results,
        "ablation": ablation,
        "n_prediction_replicates": len(replicates),
        "calibration": cfg.get("calibration", {}).get("method", "sigmoid"),
        "features": {"numeric": numeric, "categorical": categorical},
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
    }
    record = _record(
        run_id,
        cfg,
        dataset,
        "candidate",
        gate_result,
        metrics,
        artifact_uri=f"{stamp}/model.joblib",
        artifact_sha256=artifact_sha,
        algorithm=chosen,
        hyperparams=final_params[chosen],
    )
    record["model_card"] = model_card.render(record, cfg)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    (out / "model_card.md").write_text(record["model_card"])
    (out / "registry.json").write_text(json.dumps(record, indent=1, default=str))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the placement model (gated)")
    parser.add_argument("--config", type=Path, default=Path("configs/placement.yaml"))
    args = parser.parse_args(argv)
    cfg = placement_config.load(args.config)
    try:
        record = train(cfg)
    except TrainingRefusedError as exc:
        print(str(exc), file=sys.stderr)
        if exc.code == EXIT_GATE:
            print(
                "Nothing was trained for serving; students get the readiness score.",
                file=sys.stderr,
            )
        return exc.code
    m = record["metrics"]
    hold = m["models"][m["chosen"]]["holdout"]
    print(
        f"candidate {record['version']}: {m['chosen']}, hold-out PR-AUC {hold['pr_auc']:.3f} "
        f"(prevalence {hold['prevalence']:.3f}, {hold['n_positives']} positives)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
