"""Build the explainer bundle of the serving cell, the only registered model (offline;
SIMULATION). Explanations exist only for it (CLAUDE.md rule 10).

    python -m ml.explain.build --provenance synthetic --config configs/placement_study.yaml \
        [--global-n 100]

  * method by model type (ml/explain/methods.py); for the tfidf_bert serving cell: SHAP over
    résumé sections through the full serving pipeline;
  * for a text model, a COMPANION: logistic regression on the structured features, fitted on
    the same train split and labels with the study's structured__logreg hyper-parameters, its
    threshold maximising F1 on validation. Its fidelity to the serving model on validation:
    Spearman correlation of the scores and label agreement at the two thresholds (with Cohen's
    kappa and the agreement a companion flagging nobody would reach);
  * a background of training rows for shap.LinearExplainer;
  * global: mean absolute section contribution over a seeded sample of `global_n` validation
    résumés (each needs up to max_evals BERT encodings of sub-résumés, so the whole split is
    costly; --global-n 0 means all of it), the stability of the section ranking across
    PermutationExplainer seeds (Spearman), and the companion's mean |SHAP| over validation.
Writes models/explain_serving_choice.joblib and .json, and adds metrics.explanation to
models/registry_serving_choice.json (import it again with make placement-study-register).
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.data import synthetic_ubs
from ml.data.synthetic_ubs import BANNER, PROVENANCE
from ml.explain import methods
from ml.explain import sections as sec
from ml.explain import structured as st
from ml.explain.section_shap import explain_sections
from ml.placement_study import metrics as pm
from ml.placement_study import serve as study_serve
from ml.placement_study.features import StructuredFeatures
from ml.placement_study.select import SERVING_LABEL

VERSION = "explain-1"


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def _kappa(a: np.ndarray, b: np.ndarray) -> float | None:
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)))
    return None if pe == 1 else (po - pe) / (1 - pe)


def fidelity(
    serving: np.ndarray, serving_threshold: float, companion: np.ndarray, companion_threshold: float
) -> dict[str, Any]:
    s_label, c_label = serving >= serving_threshold, companion >= companion_threshold
    return {
        "split": "validation",
        "n": len(serving),
        "spearman": _spearman(serving, companion),
        "label_agreement": float(np.mean(s_label == c_label)),
        "label_agreement_if_companion_flagged_nobody": float(np.mean(~s_label)),
        "cohen_kappa": _kappa(s_label, c_label),
        "serving_flagged": int(s_label.sum()),
        "companion_flagged": int(c_label.sum()),
        "serving_threshold": serving_threshold,
        "companion_threshold": companion_threshold,
    }


def _companion_params(out_root: Path) -> dict[str, Any]:
    path = out_root / "structured__logreg" / "cell.json"
    return dict(json.loads(path.read_text())["params"]) if path.is_file() else {"C": 1.0}


def fit_companion(
    frames: dict[str, Any], artifact: dict[str, Any], cfg: dict[str, Any], params: dict[str, Any]
) -> dict[str, Any]:
    seed = int(cfg["seed"])
    train, validation = frames["train"], frames["validation"]
    pipeline = Pipeline(
        [
            ("features", StructuredFeatures(cfg["skills_min_df"])),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=5000, random_state=seed, **params
                ),
            ),
        ]
    ).fit(train.records, train.y)  # train split only
    p_val = np.asarray(pipeline.predict_proba(validation.records))[:, 1]
    threshold = pm.best_f1_threshold(validation.y, p_val)
    serving = np.asarray(artifact["validation_probabilities"], dtype=float)
    rng = np.random.default_rng(seed)
    n_bg = min(int(cfg["explain"]["background_n"]), len(train))
    background = np.asarray(
        pipeline[:-1].transform(
            [train.records[i] for i in rng.choice(len(train), n_bg, replace=False)]
        )
    )
    # Global: mean |SHAP| of the companion over validation, grouped into named items.
    _, values = st.linear_shap(
        pipeline[-1], np.asarray(pipeline[:-1].transform(validation.records)), background
    )
    names = pipeline.named_steps["features"].feature_names()
    sums: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        sums.setdefault(st.group_of(name), []).append(j)
    global_items = sorted(
        (
            {
                "feature": g,
                "label": st.label_of(g),
                "mean_abs_contribution": float(np.mean(np.abs(values[:, idx].sum(axis=1)))),
            }
            for g, idx in sums.items()
        ),
        key=lambda i: -float(i["mean_abs_contribution"]),  # type: ignore[arg-type]
    )
    return {
        "pipeline": pipeline,
        "description": "logistic regression on the structured features (academics as stated on "
        "the résumé, counts, branch, graduation year, skill flags), same train split and labels",
        "params": params,
        "threshold": threshold,
        "validation_pr_auc": pm.average_precision(validation.y, p_val),
        "background": background,
        "fidelity": fidelity(serving, float(artifact["threshold"]), p_val, threshold),
        "global": {"split": "validation", "n": len(validation), "top": global_items[:15]},
    }


def global_sections(
    artifact: dict[str, Any],
    records: list[dict[str, Any]],
    scfg: dict[str, Any],
    ecfg: dict[str, Any],
) -> dict[str, Any]:
    pipeline = artifact["pipeline"]

    def predict(rows: Any) -> np.ndarray:
        return np.asarray(pipeline.predict_proba(list(rows)))[:, 1]

    sums = dict.fromkeys(sec.PLAYERS, 0.0)
    present = dict.fromkeys(sec.PLAYERS, 0)
    stability: list[float] = []
    start = time.perf_counter()
    for i, record in enumerate(records):
        result = explain_sections(predict, record, **scfg)
        for p, v in result["contributions"].items():
            sums[p] += abs(v)
            present[p] += 1
        n = len(result["players"])
        if n > scfg["exact_max_sections"] and len(stability) < ecfg["stability_n"]:
            ranks = [np.array([result["contributions"][p] for p in result["players"]])]
            for s in ecfg["stability_seeds"]:
                other = explain_sections(predict, record, **{**scfg, "seed": int(s)})
                ranks.append(np.array([other["contributions"][p] for p in result["players"]]))
            rhos = [_spearman(ranks[0], r) for r in ranks[1:]]
            stability.extend(r for r in rhos if r is not None)
        if (i + 1) % 10 == 0:
            rate = (time.perf_counter() - start) / (i + 1)
            print(f"  global: {i + 1}/{len(records)} ({rate:.1f} s per résumé)", flush=True)
    n = len(records)
    return {
        "split": "validation",
        "n": n,
        "mean_abs_contribution": {p: sums[p] / n for p in sec.PLAYERS if present[p]},
        "mean_abs_contribution_when_present": {
            p: sums[p] / present[p] for p in sec.PLAYERS if present[p]
        },
        "share_present": {p: present[p] / n for p in sec.PLAYERS},
        "stability": {
            "measure": "Spearman correlation of the section contributions between "
            "PermutationExplainer seeds (résumés with more sections than the exact limit)",
            "n_comparisons": len(stability),
            "mean": float(np.mean(stability)) if stability else None,
            "min": float(np.min(stability)) if stability else None,
        },
        "seconds_per_resume": (time.perf_counter() - start) / max(n, 1),
    }


def build(
    cfg: dict[str, Any], frames: dict[str, Any], global_n: int | None = None
) -> dict[str, Any]:
    out_root = Path(cfg["output_dir"])
    models = out_root / "models"
    label = SERVING_LABEL
    registry_path = models / f"registry_{label}.json"
    record = json.loads(registry_path.read_text())
    artifact = study_serve.load(out_root, record["artifact_uri"], record["artifact_sha256"])
    arm = record["metrics"]["arm"]
    method = methods.choose_method(arm, record.get("hyperparams"))
    ecfg = cfg["explain"]
    scfg = {
        "max_evals": int(ecfg["max_evals"]),
        "exact_max_sections": int(ecfg["exact_max_sections"]),
        "seed": int(ecfg["seed"]),
    }
    seed = int(cfg["seed"])
    train, validation = frames["train"], frames["validation"]
    bundle: dict[str, Any] = {
        "data_provenance": PROVENANCE,
        "banner": BANNER,
        "version": f"{VERSION}:{label}:{arm}",
        "model_version": artifact["version"],
        "arm": arm,
        "method": method,
        "section_config": scfg,
        "companion": None,
        "background": None,
        "global": {},
    }
    if method == "structured_shap":
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train), min(int(ecfg["background_n"]), len(train)), replace=False)
        bundle["background"] = np.asarray(
            artifact["pipeline"][:-1].transform([train.records[i] for i in idx])
        )
        fid: dict[str, Any] = {"kind": "exact", "note": "SHAP of the served model itself"}
    else:
        bundle["companion"] = fit_companion(frames, artifact, cfg, _companion_params(out_root))
        fid = {"kind": "companion", **bundle["companion"]["fidelity"]}
    if method == "section_shap":
        n = int(ecfg["global_n"] if global_n is None else global_n)
        rng = np.random.default_rng(seed)
        idx = (
            np.arange(len(validation))
            if n <= 0 or n >= len(validation)
            else np.sort(rng.choice(len(validation), n, replace=False))
        )
        bundle["global"]["sections"] = global_sections(
            artifact, [validation.records[i] for i in idx], scfg, ecfg
        )
    path = models / f"explain_{label}.joblib"
    joblib.dump(bundle, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {
        "data_provenance": PROVENANCE,
        "banner": BANNER,
        "version": bundle["version"],
        "model_version": bundle["model_version"],
        "method": method,
        "artifact_uri": f"{models.name}/{path.name}",
        "artifact_sha256": sha,
        "fidelity": fid,
        "companion": None
        if bundle["companion"] is None
        else {
            k: bundle["companion"][k]
            for k in ("description", "params", "threshold", "validation_pr_auc", "global")
        },
        "global_sections": bundle["global"].get("sections"),
        "section_config": scfg,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (models / f"explain_{label}.json").write_text(json.dumps(summary, indent=1))
    record["metrics"]["explanation"] = summary
    registry_path.write_text(json.dumps(record, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    from ml.placement_study.run import load_config

    parser = argparse.ArgumentParser(description="Build the serving cell's explainer (SIMULATION)")
    parser.add_argument("--provenance", choices=["synthetic", "real"])
    parser.add_argument("--config", type=Path, default=Path("configs/placement_study.yaml"))
    parser.add_argument("--global-n", type=int, default=None)
    args = parser.parse_args(argv)
    if args.provenance != PROVENANCE:
        print("refused: --provenance synthetic is required (CLAUDE.md rule 1)", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    train, validation, _, _ = synthetic_ubs.load(
        provenance=PROVENANCE,
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    summary = build(cfg, {"train": train, "validation": validation}, args.global_n)
    print(json.dumps({k: summary[k] for k in ("method", "fidelity", "artifact_uri")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
