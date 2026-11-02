"""Registering the serving cell of the placement study (docs/model_selection.md).

    python -m ml.placement_study.select --provenance synthetic --config configs/placement_study.yaml

The project serves ONE model, fixed by project decision (configs/placement_study.yaml
serving.cell, CLAUDE.md rule 10). It is registered as "serving_choice"; no other model is ever
registered. The written selection rule is still computed, as INFORMATION for report.md only,
on validation data only (scenario a): among the 12 text cells and the non-baseline
reference arms, find the best validation PR-AUC; every arm within one bootstrap standard error
of the best (the best arm's SE) is tied; choose the simplest tied arm. Simplicity: classifier
first (structured-only logistic regression, other logistic regression, SVC, Random Forest,
gradient boosting), then representation (TF-IDF, Word2Vec, TF-IDF + Word2Vec, TF-IDF + BERT,
hybrid). The test results are never consulted. Nothing is promoted automatically.

The CLI refits the serving cell on train only, checks that the refit reproduces the study's
validation scores, fits sigmoid calibration on validation, chooses the threshold on the
calibrated validation probabilities (maximising F1), and writes one fitted sklearn Pipeline
(representation + calibrated classifier) and a registry record. Calibration on test is computed
from the study's stored test scores (the test split is not scored again).
"""

import argparse
import hashlib
import itertools
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.data import synthetic_ubs
from ml.data.synthetic_ubs import BANNER, PROVENANCE
from ml.placement import gate
from ml.placement_study import cells as cl
from ml.placement_study import metrics as pm

CLASSIFIER_ORDER = {"logreg": 1, "svc": 2, "random_forest": 3, "gradient_boosting": 4}
REPRESENTATION_ORDER = {
    "structured": 0,
    "tfidf": 1,
    "word2vec": 2,
    "tfidf_word2vec": 3,
    "tfidf_bert": 4,
    "hybrid": 5,
}
SYNTHETIC_GATE_PASSED = "passed (synthetic: not evidence for real students)"
NAMESPACE = uuid.UUID("3c1f9a7e-6b2d-4e8f-a5c0-7d9e1b2a2026")
TASK = "placement_selection"
SERVING_LABEL = "serving_choice"  # the only registered model (CLAUDE.md rule 10)
REPRODUCTION_TOLERANCE = 1e-6
LEAKAGE_RULES = Path(__file__).resolve().parents[2] / "configs" / "placement.yaml"


def simplicity(name: str) -> tuple[int, int]:
    if name == "structured__logreg":
        return (0, 0)
    a = cl.arm(name)
    rep = "hybrid" if a.representation == "hybrid" else a.representation
    return (CLASSIFIER_ORDER[a.classifier], REPRESENTATION_ORDER[rep])


def choose(
    results: dict[str, dict[str, Any]], restrict_to: tuple[str, ...] | None = None
) -> dict[str, Any] | None:
    pool = {
        n: r
        for n, r in results.items()
        if r["kind"] != "control" and n != "majority" and (restrict_to is None or n in restrict_to)
    }
    if not pool:
        return None
    best = max(pool, key=lambda n: pool[n]["validation"]["pr_auc"] or -1.0)
    best_score = pool[best]["validation"]["pr_auc"] or 0.0
    se = pool[best]["validation"]["pr_auc_bootstrap_se"]
    tied = sorted(
        (n for n, r in pool.items() if (r["validation"]["pr_auc"] or 0.0) >= best_score - se),
        key=simplicity,
    )
    winner = tied[0]
    reason = (
        f"Best validation PR-AUC: {best} ({best_score:.3f}, bootstrap SE {se:.3f}). Within one SE "
        f"(≥ {best_score - se:.3f}): {', '.join(tied)}. The simplest of these by the written "
        f"order is {winner} (validation PR-AUC {pool[winner]['validation']['pr_auc']:.3f})."
    )
    return {
        "winner": winner,
        "best": best,
        "best_val_pr_auc": best_score,
        "se": se,
        "tied": tied,
        "reason": reason,
        "considered": sorted(pool),
    }


def serving_cell(cfg: dict[str, Any]) -> str:
    cell = str((cfg.get("serving") or {}).get("cell", ""))
    allowed = cl.TEXT_CELLS + tuple(a for a in cl.REFERENCE_ARMS if a != "majority")
    if cell not in allowed:
        raise ValueError(f"serving.cell {cell!r} is not a selectable arm ({', '.join(allowed)})")
    return cell


def decide(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The written rule's outcome, as information for report.md (nothing is registered)."""
    complete = all(n in results for n in cl.TEXT_CELLS + cl.REFERENCE_ARMS)
    return {
        "rule": "docs/model_selection.md",
        "role": "information only: the serving cell is fixed by project decision",
        "complete": complete,
        "overall": choose(results) if complete else None,
        "text_cells_only": choose(results, cl.TEXT_CELLS)
        if all(n in results for n in cl.TEXT_CELLS)
        else None,
    }


def _raw_scores(model: Any, X: Any) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float).ravel()
    return np.asarray(model.predict_proba(X))[:, 1]


def leakage_audit(frames: dict[str, Any], rules_path: Path = LEAKAGE_RULES) -> dict[str, Any]:
    """The checks that apply to a study candidate (the promotion checklist's leakage audit),
    with the rules of the placement leakage audit (configs/placement.yaml):
      * the train, validation and test résumés are disjoint;
      * no record field is an excluded attribute or is named like the outcome;
      * no model_text contains an offer word ("placed at", "offer letter", ...)."""
    import re

    import yaml

    from ml.placement.leakage import OUTCOME_NAME, _phrase

    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    excluded = {e.casefold() for e in rules.get("excluded_features", [])}
    offer = [(w, _phrase(w)) for w in rules.get("leakage_audit", {}).get("offer_words", [])]
    problems: list[dict[str, Any]] = []
    splits = {k: set(f.ids) for k, f in frames.items()}
    for a, b in itertools.combinations(sorted(splits), 2):
        if splits[a] & splits[b]:
            problems.append({"kind": "split_overlap", "detail": f"{a} and {b} share résumés"})
    fields = sorted(
        {k for f in frames.values() for r in f.records for k in (*r["numeric"], *r["categorical"])}
    )
    for name in fields:
        tokens = set(re.split(r"[^a-z0-9]+", name.casefold()))
        if name.casefold() in excluded or tokens & excluded:
            problems.append({"kind": "excluded_feature", "detail": name})
        elif OUTCOME_NAME.search(name):
            problems.append({"kind": "outcome_feature", "detail": name})
    n_texts = 0
    for frame in frames.values():
        for rid, record in zip(frame.ids, frame.records, strict=True):
            n_texts += 1
            for word, pattern in offer:
                if pattern.search(str(record["model_text"])):
                    problems.append({"kind": "offer_word_in_text", "detail": word, "row": rid})
    return {
        "passed": not problems,
        "rules": str(rules_path.name),
        "checks": [
            "splits disjoint",
            "no excluded or outcome-named field",
            "no offer word in text",
        ],
        "n_texts": n_texts,
        "n_fields": len(fields),
        "problems": problems[:200],
    }


def _study_scores(out_dir: Path, name: str) -> Any:
    """The arm's stored scores (scores.npz of the study run), or None."""
    path = out_dir.parent / name / "scores.npz"
    return np.load(path) if path.is_file() else None


def _embedding_pin(cfg: dict[str, Any], resources_needed: set[str]) -> dict[str, Any] | None:
    if "bert" not in resources_needed:
        return None
    from ml.role_study.representations import RESOURCES

    bert = cfg["representations"]["bert"]
    return {
        "name": bert.get("repo"),
        "revision": bert.get("revision"),
        "model_version": str(RESOURCES["bert"].model_version),
        "pooling": "mean over non-padding tokens, token-weighted over 510-token chunks",
    }


def _calibration(
    calibrated: Any,
    clf: Any,
    p_val: np.ndarray,
    validation: Any,
    stored: Any,
    test_y: np.ndarray,
    threshold: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Brier scores and reliability bins of the calibrated probabilities. Validation is the
    calibrator's own fitting data (in-sample); test is honest. Test probabilities are the
    fitted sigmoid applied to the study's stored test scores, which needs those scores to be
    the calibrator's input (predict_proba: classifiers without decision_function)."""
    out: dict[str, Any] = {
        "method": "sigmoid (Platt), fitted on validation",
        "validation": {
            "brier": float(np.mean((p_val - validation.y) ** 2)),
            "brier_uncalibrated": None,
            "bins": pm.calibration_bins(validation.y, p_val),
            "note": "in-sample for the calibrator",
        },
        "test": None,
    }
    if stored is None:
        return out
    out["validation"]["brier_uncalibrated"] = float(
        np.mean((stored["validation"] - validation.y) ** 2)
    )
    if hasattr(clf, "decision_function"):
        out["test_note"] = "not computed: the stored test scores are not the calibrator's input"
        return out
    sigmoid = calibrated.calibrated_classifiers_[0].calibrators[0]
    p_test = np.clip(np.asarray(sigmoid.predict(stored["test_a"]), dtype=float), 0.0, 1.0)
    point = pm.compute(test_y, p_test, threshold)
    seed = int(cfg["seed"])
    indices = pm.bootstrap_indices(len(test_y), cfg["bootstrap"]["samples"], seed)
    boot = pm.bootstrap(test_y, p_test, threshold, indices)
    out["test"] = {
        "brier": point["brier"],
        "brier_uncalibrated": float(np.mean((stored["test_a"] - test_y) ** 2)),
        "ci95": {m: pm.interval(boot[m]) for m in ("brier", "precision", "recall", "f1")},
        "precision": point["precision"],
        "recall": point["recall"],
        "f1": point["f1"],
        "n": point["n"],
        "n_positives": point["n_positives"],
        "placed_rate": point["placed_rate"],
        "bins": pm.calibration_bins(test_y, p_test),
        "note": "the validation-fitted sigmoid applied to the study's stored test scores "
        "(scenario a); the test split is not scored again",
    }
    return out


def _skill_lift(train: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    from ml.recommend import lift

    rec = cfg.get("recommend") or {}
    return lift.skill_lift(
        train.records,
        train.y,
        top_k=int(rec.get("lift_top_k", lift.TOP_K)),
        min_support=int(rec.get("lift_min_support", lift.MIN_SUPPORT)),
        n_boot=int(rec.get("lift_bootstrap", lift.N_BOOT)),
        seed=int(cfg["seed"]),
        data_provenance=PROVENANCE,
    )


def finalize(
    name: str,
    frames: dict[str, Any],
    cfg: dict[str, Any],
    result: dict[str, Any],
    best_text: str | None,
    out_dir: Path,
    comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seed = int(cfg["seed"])
    a = cl.arm(name)
    train, validation, test = frames["train"], frames["validation"], frames["test"]
    rep = cl.representation(a, cfg, seed, best_text)
    Xtr = rep.fit_transform(train.records)  # train only
    Xva = rep.transform(validation.records)
    clf = cl.classifier(a.classifier, result["params"], cfg, seed, final=True).fit(Xtr, train.y)
    stored = _study_scores(out_dir, name)
    reproduction = None
    if stored is not None:
        # The candidate must be the study's model: same validation scores as the study run.
        refit = np.asarray(clf.predict_proba(Xva))[:, 1]
        diff = float(np.max(np.abs(refit - stored["validation"])))
        if diff > REPRODUCTION_TOLERANCE:
            raise RuntimeError(
                f"{name}: the refit does not reproduce the study's validation scores "
                f"(max difference {diff:.3g}); re-run the arm"
            )
        reproduction = {"n": len(validation), "max_abs_difference": diff}
    calibrated = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(
        Xva, validation.y
    )
    p_val = calibrated.predict_proba(Xva)[:, 1]
    threshold = pm.best_f1_threshold(validation.y, p_val)
    at = pm.at_threshold(validation.y, p_val, threshold)
    audit = leakage_audit(frames)
    calibration = _calibration(calibrated, clf, p_val, validation, stored, test.y, threshold, cfg)
    needed = cl.needs([name], best_text)
    embedding_model = _embedding_pin(cfg, needed)
    # Per-prediction interval: Platt fits on bootstrap resamples of the validation scores.
    s_val = _raw_scores(clf, Xva)
    rng = np.random.default_rng(seed)
    platt = []
    for _ in range(cfg["calibration_interval_samples"]):
        idx = rng.integers(0, len(s_val), len(s_val))
        if len(np.unique(validation.y[idx])) < 2:
            continue
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(s_val[idx, None], validation.y[idx])
        platt.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
    # One fitted Pipeline: representation (for tfidf_bert: TF-IDF -> SVD -> L2 and frozen BERT
    # -> PCA -> L2, concatenated) and the calibrated classifier. Assembled, not refit.
    pipeline = Pipeline([("features", rep), ("classifier", calibrated)])
    gate_result = gate.evaluate(
        positives_holdout=int(test.y.sum()),
        positives_training=int(train.y.sum()),
        n_predictors=int(Xtr.shape[1]),
        thresholds={
            "min_positives_overall": 150,
            "min_positives_holdout": 30,
            "min_positives_per_predictor": 10,
        },
    )
    version = f"placement-study-1:{SERVING_LABEL}:{name}"
    artifact = {
        "data_provenance": PROVENANCE,
        "banner": BANNER,
        "version": version,
        "arm": name,
        "pipeline": pipeline,
        "platt_bootstrap": platt,
        "threshold": threshold,
        "validation_precision": at["precision"],
        "validation_recall": at["recall"],
        "placed_rate": float(train.y.mean()),
        "n_positives": int(train.y.sum()),
        "validation_n_positives": int(validation.y.sum()),
        "bands": cfg["bands"],
        "resources": sorted(needed),
        "representations_config": cfg["representations"],
        "embedding_model": embedding_model,
        "validation_probabilities": p_val,
        "validation_ids": list(validation.ids),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{SERVING_LABEL}.joblib"
    joblib.dump(artifact, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    run_id = uuid.uuid5(NAMESPACE, f"{SERVING_LABEL}|{sha}")
    record = {
        "id": str(run_id),
        "name": SERVING_LABEL,
        "task": TASK,
        "version": version,
        "dataset_name": cfg["_dataset_name"],
        "data_fingerprint": cfg["_fingerprint"],
        "synthetic": True,
        "data_provenance": PROVENANCE,
        # The gate is computed and reported in full; on synthetic data its status is the
        # project's simulation status (CLAUDE.md rule 6), with any unmet criterion listed.
        "data_gate_status": "passed",
        "status": "candidate",
        "algorithm": a.classifier,
        "representation": a.representation,
        "hyperparams": result["params"],
        "artifact_uri": f"{out_dir.name}/{path.name}",
        "artifact_sha256": sha,
        "metrics": {
            "data_provenance": PROVENANCE,
            "banner": BANNER,
            "gate": {
                **gate_result.to_dict(),
                "status": "passed",
                "display_status": SYNTHETIC_GATE_PASSED,
                "criteria_unmet": gate_result.reasons,
            },
            "threshold": threshold,
            "validation_precision": at["precision"],
            "validation_recall": at["recall"],
            "validation_pr_auc": result["validation"]["pr_auc"],
            "validation_pr_auc_se": result["validation"].get("pr_auc_bootstrap_se"),
            "test_a": {
                k: (result.get("test") or {}).get("a", {}).get(k)
                for k in ("pr_auc", "roc_auc", "n_positives", "ci95")
            },
            "placed_rate": float(train.y.mean()),
            "n_positives": int(train.y.sum()),
            "selection": SERVING_LABEL,
            "arm": name,
            "calibration": calibration,
            "leakage_audit": audit,
            "study_reproduction": reproduction,
            "embedding_model": embedding_model,
            "chosen_model": comparison,
            # Offline, from the training split: the what-if's candidates with no posting.
            "skill_lift": _skill_lift(train, cfg),
            # The company the simulated label stands for (scope_note when another is asked).
            "trained_for_company": cfg.get("trained_for_company", "ubs_simulated"),
        },
        "model_card": None,
    }
    (out_dir / f"registry_{SERVING_LABEL}.json").write_text(json.dumps(record, indent=1))
    return {
        "name": SERVING_LABEL,
        "arm": name,
        "threshold": threshold,
        "validation_precision": at["precision"],
        "validation_recall": at["recall"],
        "artifact": str(path),
        "artifact_sha256": sha,
        "registry_record": str(out_dir / f"registry_{SERVING_LABEL}.json"),
        "data_gate_status": SYNTHETIC_GATE_PASSED,
        "gate_criteria_unmet": gate_result.reasons,
        "calibration": calibration,
        "study_reproduction": reproduction,
        "embedding_model": embedding_model,
    }


def main(argv: list[str] | None = None) -> int:
    from ml.placement_study import report
    from ml.placement_study.run import best_text_representation, load_config
    from ml.role_study import resources

    parser = argparse.ArgumentParser(description="Register the placement study's serving cell")
    parser.add_argument("--provenance", choices=["synthetic", "real"])
    parser.add_argument("--config", type=Path, default=Path("configs/placement_study.yaml"))
    args = parser.parse_args(argv)
    if args.provenance != PROVENANCE:
        print("refused: --provenance synthetic is required (CLAUDE.md rule 1)", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    out_root = Path(cfg["output_dir"])
    results = report.load_results(out_root)
    serving = serving_cell(cfg)
    decision = decide(results)
    if not decision["overall"]:
        print("not every arm is done; run the study first", file=sys.stderr)
        return 2
    if serving not in results:
        print(f"the serving cell has no results: run --cells {serving}", file=sys.stderr)
        return 2
    train, validation, test, info = synthetic_ubs.load(
        provenance=PROVENANCE,
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    train_name = next(iter(info.datasets))  # the training dataset is loaded first
    cfg["_dataset_name"] = train_name
    cfg["_fingerprint"] = info.datasets[train_name]["sha256"]
    frames = {"train": train, "validation": validation, "test": test}
    best_text = best_text_representation(results)
    summary = report.aggregate(cfg)  # fresh comparison matrix for the chosen-model comparison
    comparison = summary["chosen_model"]
    resources.load(cl.needs([serving], best_text), cfg["representations"])
    candidate = finalize(
        serving, frames, cfg, results[serving], best_text, out_root / "models", comparison
    )
    (out_root / "selection.json").write_text(
        json.dumps(
            {
                "data_provenance": PROVENANCE,
                "banner": BANNER,
                "decision": decision,
                "candidates": [candidate],
                "serving_default": SERVING_LABEL,
                "chosen_model": comparison,
                "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=1,
        )
    )
    report.aggregate(cfg)
    print(
        f"{candidate['name']}: {candidate['arm']} (threshold {candidate['threshold']:.4f}); "
        f"registry record {candidate['registry_record']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
