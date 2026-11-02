"""The placement study: python -m ml.placement_study.run --provenance synthetic \
        --config configs/placement_study.yaml [--cells a,b] [--force] [--aggregate-only]

SIMULATION: synthetic data, labels are simulated, not real placements (CLAUDE.md rule 1).

Protocol (fixed split from the manifest; docs/placement_study.md):
  * each representation is fitted once on the training rows;
  * hyper-parameters are chosen on validation PR-AUC only; a choice on a grid edge is logged,
    the grid widened one step past it and the search re-run, up to max_widenings times;
  * each arm's decision threshold maximises F1 on validation;
  * the test split is scored once per arm and academic scenario: (a) as given, (b) every
    academic field removed from the features and the education lines of model_text,
    (c) 30% of résumés with their academics blanked (seeded). The threshold is always (a)'s.
Each arm writes results/placement_study/<arm>/{cell.json, curves.json, scores.npz}; arms
already done (same config) are skipped unless --force. After the arms, summary.json,
per_cell_validation.csv, the paired comparison matrix, report.md and the model selection
(ml/placement_study/select.py) are written from the arm files. Every file carries
data_provenance = "synthetic".
"""

import argparse
import hashlib
import itertools
import json
import math
import pickle
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve

from ml.data import synthetic_ubs
from ml.data.synthetic_ubs import BANNER, PROVENANCE, Frame
from ml.placement_study import cells as cl
from ml.placement_study import diagnostics
from ml.placement_study import metrics as pm
from ml.role_study import resources

EXIT_REFUSED = 2


class TestSplitGuard:
    """The test split is scored once per arm and scenario; a second attempt is an error."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def score(self, arm: str, scenario: str, fn: Any, frame: Frame) -> np.ndarray:
        key = (arm, scenario)
        if key in self.calls:
            raise RuntimeError(f"the test split was already scored for {arm} / {scenario}")
        self.calls.append(key)
        return np.asarray(fn(frame.records))


GUARD = TestSplitGuard()


# ----------------------------------------------------------------------------- config


def load_config(path: Path | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    from ml.role_study.config import _merge

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    cfg = _merge(raw or {}, overrides or {})
    bert_dir = str(cfg["representations"].get("bert", {}).get("model_dir", ""))
    if "minilm" in bert_dir.casefold():
        raise ValueError("MiniLM is not allowed; use bert-base-uncased")
    return cfg


def config_hash(cfg: dict[str, Any], arm: str | None = None) -> str:
    """What an arm's results depend on: not the output folder, the serving choice, the
    explanation or recommendation settings, the forest plot's ceiling, and the random_forest
    section only for Random Forest arms."""
    identity = {
        k: v
        for k, v in cfg.items()
        if k
        not in ("output_dir", "serving", "explain", "recommend", "trained_for_company", "ceiling")
    }
    if arm is not None and cl.arm(arm).classifier != "random_forest":
        identity.pop("random_forest", None)
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


# ----------------------------------------------------------------------------- search


def _scores(model: Any, X: Any) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float).ravel()
    proba = np.asarray(model.predict_proba(X))
    return proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(proba))


def _expand(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = sorted(grid)
    return [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*(grid[k] for k in keys))
    ]


def _widen(
    value: Any, values: list[Any], param: str, wcfg: dict[str, Any]
) -> tuple[str, Any] | None:
    """('low'|'high', new value) if `value` sits on a numeric edge that can be widened."""
    numeric = sorted(v for v in values if isinstance(v, int | float) and not isinstance(v, bool))
    if len(numeric) < 2 or value not in numeric:
        return None
    hard_min = wcfg.get("hard_min", {}).get(param)
    if value == numeric[0]:
        if param in wcfg["log_params"]:
            return "low", value / 10
        if param in wcfg["int_params"]:
            new = max(round(value / 3), int(hard_min or 1))
            return ("low", new) if new < value else ("low_hard_bound", value)
    if value == numeric[-1]:
        if param in wcfg["log_params"]:
            return "high", value * 10
        if param in wcfg["int_params"]:
            return "high", int(value * 3)
    return None


def search(
    arm: cl.Arm,
    Xtr: Any,
    ytr: np.ndarray,
    Xva: Any,
    yva: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Best params on validation PR-AUC, the table of every point tried, and edge warnings."""
    grids = cl.grid(arm.classifier, cfg)
    wcfg = cfg["widening"]
    tried: dict[str, dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []
    for round_ in range(wcfg["max_widenings"] + 1):
        for g_index, g in enumerate(grids):
            for params in _expand(g):
                key = json.dumps(params, sort_keys=True, default=str)
                if key in tried:
                    continue
                model = cl.classifier(arm.classifier, params, cfg, seed, final=False)
                start = time.perf_counter()
                model.fit(Xtr, ytr)
                score = pm.average_precision(yva, _scores(model, Xva))
                tried[key] = {
                    "params": params,
                    "grid": g_index,
                    "val_pr_auc": score,
                    "fit_seconds": time.perf_counter() - start,
                }
        best = max(tried.values(), key=lambda t: t["val_pr_auc"] or -1.0)
        g = grids[best["grid"]]
        widened = False
        for param, value in best["params"].items():
            edge = _widen(value, g[param], param, wcfg)
            if edge is None:
                continue
            side, new = edge
            if side == "low_hard_bound":
                warnings.append(
                    {
                        "arm": arm.name,
                        "param": param,
                        "value": value,
                        "edge": "low",
                        "action": "at its hard bound; not widened",
                    }
                )
                continue
            if round_ == wcfg["max_widenings"]:
                warnings.append(
                    {
                        "arm": arm.name,
                        "param": param,
                        "value": value,
                        "edge": side,
                        "action": f"still on the edge after {round_} widenings",
                    }
                )
                continue
            g[param] = sorted(set(g[param]) | {new}, key=lambda v: (str(type(v)), v))
            warnings.append(
                {
                    "arm": arm.name,
                    "param": param,
                    "value": value,
                    "edge": side,
                    "action": f"grid widened to {new}; re-run",
                    "round": round_ + 1,
                }
            )
            widened = True
        if not widened:
            break
    return (
        best["params"],
        sorted(tried.values(), key=lambda t: json.dumps(t["params"], default=str)),
        warnings,
    )


# ----------------------------------------------------------------------------- one arm


def _proba(model: Any, X: Any) -> np.ndarray:
    proba = np.asarray(model.predict_proba(X))
    return proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(proba))


def _subsample(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Stratified share of the training rows (seeded)."""
    if fraction >= 1:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    parts = [
        rng.choice(np.flatnonzero(y == c), max(1, round(fraction * np.sum(y == c))), replace=False)
        for c in (0, 1)
    ]
    return np.sort(np.concatenate(parts))


def _curves(
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    ids: list[str],
    val_y: np.ndarray,
    val_p: np.ndarray,
) -> dict[str, Any]:
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    keep = lambda n: np.unique(np.linspace(0, n - 1, min(n, 300)).astype(int))  # noqa: E731
    k_roc, k_pr = keep(len(fpr)), keep(len(precision))
    bins = pm.calibration_bins(y, p)
    sweep = []
    for t in np.linspace(0, 1, 101):
        m = pm.at_threshold(y, p, float(t))
        sweep.append(
            {
                "threshold": round(float(t), 2),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "n_flagged": int(np.sum(p >= t)),
            }
        )
    chosen = pm.at_threshold(y, p, threshold)
    pred = p >= threshold
    fp = [i for i in np.argsort(-p) if pred[i] and y[i] == 0][:20]
    fn = [i for i in np.argsort(p) if not pred[i] and y[i] == 1][:20]
    hist_edges = np.linspace(float(min(val_p.min(), 0)), float(max(val_p.max(), 1)), 21)
    return {
        "roc": {"fpr": fpr[k_roc].tolist(), "tpr": tpr[k_roc].tolist()},
        "pr": {"precision": precision[k_pr].tolist(), "recall": recall[k_pr].tolist()},
        "calibration_bins": bins,
        "threshold_sweep": sweep,
        "confusion_matrix": {k: int(chosen[k]) for k in ("tp", "fp", "fn", "tn")},
        "validation_score_distribution": {
            "bin_edges": hist_edges.tolist(),
            "placed": np.histogram(val_p[val_y == 1], hist_edges)[0].tolist(),
            "not_placed": np.histogram(val_p[val_y == 0], hist_edges)[0].tolist(),
        },
        "top_false_positive_ids": [ids[i] for i in fp],
        "lowest_false_negative_ids": [ids[i] for i in fn],
    }


def run_arm(
    name: str,
    frames: dict[str, Frame],
    cfg: dict[str, Any],
    out_root: Path,
    best_text: str | None = None,
    guard: TestSplitGuard = GUARD,
) -> dict[str, Any]:
    a = cl.arm(name)
    seed = int(cfg["seed"])
    train, validation, test = frames["train"], frames["validation"], frames["test"]
    ytr = train.y.copy()
    if a.extra.get("shuffled"):
        ytr = np.random.default_rng(seed).permutation(ytr)
    timings: dict[str, float] = {}

    start = time.perf_counter()
    rep = cl.representation(a, cfg, seed, best_text)
    Xtr = rep.fit_transform(train.records)  # fitted once, on the training rows only
    timings["representation_fit_seconds"] = time.perf_counter() - start
    Xva = rep.transform(validation.records)

    params: dict[str, Any] = {}
    table: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if a.classifier == "majority":
        pass
    else:
        params, table, warnings = search(a, Xtr, ytr, Xva, validation.y, cfg, seed)
    start = time.perf_counter()
    model = cl.classifier(a.classifier, params, cfg, seed, final=True).fit(Xtr, ytr)
    timings["classifier_fit_seconds"] = time.perf_counter() - start
    p_val = _proba(model, Xva)
    threshold = (
        math.inf if a.classifier == "majority" else pm.best_f1_threshold(validation.y, p_val)
    )
    serving_threshold = threshold  # always scenario (a), validation

    def score(records: Sequence[dict[str, Any]]) -> np.ndarray:
        return _proba(model, rep.transform(records))

    scenario_frames = {
        "a": test,
        "b": synthetic_ubs.without_academics(test),
        "c": synthetic_ubs.stress(test, cfg["scenarios"]["stress_rate"], seed)[0],
    }
    if a.kind == "control":
        scenario_frames = {"a": test}
    test_scores: dict[str, np.ndarray] = {}
    for scenario, frame in scenario_frames.items():
        start = time.perf_counter()
        test_scores[scenario] = guard.score(name, scenario, score, frame)
        if scenario == "a":
            timings["inference_seconds_per_1000"] = (time.perf_counter() - start) / len(test) * 1000

    indices = pm.bootstrap_indices(len(test), cfg["bootstrap"]["samples"], seed)
    scenarios = {}
    for scenario, p in test_scores.items():
        point = pm.compute(test.y, p, serving_threshold)
        boot = pm.bootstrap(test.y, p, serving_threshold, indices)
        point["ci95"] = {m: pm.interval(v) for m, v in boot.items()}
        scenarios[scenario] = point
    val_indices = pm.bootstrap_indices(
        len(validation), cfg["bootstrap"]["validation_samples"], seed + 1
    )
    val_boot = np.array(
        [pm.average_precision(validation.y[i], p_val[i]) or np.nan for i in val_indices]
    )
    validation_metrics = pm.compute(validation.y, p_val, serving_threshold)
    validation_metrics["pr_auc_bootstrap_se"] = float(np.nanstd(val_boot, ddof=1))

    curve = []
    if a.kind != "control" and a.classifier != "majority":
        for fraction in cfg["learning_curve"]:
            idx = _subsample(ytr, fraction, seed)
            if fraction >= 1:
                p_lc = p_val
            else:
                rep_lc = clone(rep)
                X_lc = rep_lc.fit_transform([train.records[i] for i in idx])
                m_lc = cl.classifier(a.classifier, params, cfg, seed, final=True).fit(
                    X_lc, ytr[idx]
                )
                p_lc = _proba(m_lc, rep_lc.transform(validation.records))
            curve.append(
                {
                    "fraction": fraction,
                    "n_train": len(idx),
                    "n_train_positives": int(ytr[idx].sum()),
                    "validation_pr_auc": pm.average_precision(validation.y, p_lc),
                }
            )

    try:
        model_bytes = len(pickle.dumps((rep, model)))
    except Exception:
        model_bytes = None
    result = {
        "data_provenance": PROVENANCE,
        "banner": BANNER,
        "arm": name,
        "kind": a.kind,
        "representation": a.representation
        if a.representation != "hybrid"
        else f"hybrid({best_text})",
        "classifier": a.classifier,
        "best_text_representation": best_text if a.representation == "hybrid" else None,
        "params": params,
        "search": table,
        "grid_edge_warnings": warnings,
        "threshold": None if math.isinf(serving_threshold) else serving_threshold,
        "threshold_rule": "maximises F1 on validation (scenario a)"
        if a.classifier != "majority"
        else "predicts everyone not placed",
        "validation": validation_metrics,
        "test": scenarios,
        "learning_curve": curve,
        "feature_dimension": int(Xtr.shape[1]),
        "diagnostics": diagnostics.representation(
            rep, [str(r.get("model_text", "")) for r in train.records], int(Xtr.shape[1])
        ),
        "model_size_bytes": model_bytes,
        "timings": timings,
        "seed": seed,
        "environment": diagnostics.environment(),
        "config_hash": config_hash(cfg, name),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    curves = _curves(test.y, test_scores["a"], serving_threshold, test.ids, validation.y, p_val)
    curves.update(
        {
            "data_provenance": PROVENANCE,
            "banner": BANNER,
            "arm": name,
            "learning_curve": curve,
            "academic_scenarios": scenarios,
        }
    )
    (folder / "curves.json").write_text(json.dumps(curves, default=_json))
    arrays: dict[str, Any] = {"validation": p_val, "data_provenance": np.array(PROVENANCE)}
    arrays.update({f"test_{k}": v for k, v in test_scores.items()})
    np.savez_compressed(folder / "scores.npz", **arrays)
    (folder / "cell.json").write_text(json.dumps(result, indent=1, default=_json))
    return result


def _json(value: Any) -> Any:
    if isinstance(value, np.integer | np.floating):
        return value.item()
    if isinstance(value, float) and math.isinf(value):
        return None
    raise TypeError(type(value))


# ----------------------------------------------------------------------------- driver


def done(name: str, out_root: Path, cfg: dict[str, Any]) -> dict[str, Any] | None:
    path = out_root / name / "cell.json"
    if not path.is_file():
        return None
    result: dict[str, Any] = json.loads(path.read_text())
    return result if result.get("config_hash") == config_hash(cfg, name) else None


def best_text_representation(results: dict[str, dict[str, Any]]) -> str | None:
    cells = [r for n, r in results.items() if n in cl.TEXT_CELLS]
    if not cells:
        return None
    best = max(cells, key=lambda r: r["validation"]["pr_auc"] or -1.0)
    return str(best["representation"])


def run(
    cfg: dict[str, Any],
    arms: Sequence[str] | None = None,
    *,
    force: bool = False,
    frames: dict[str, Frame] | None = None,
    info: Any = None,
) -> dict[str, Any]:
    out_root = Path(cfg["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    if frames is None:
        train, validation, test, _ = synthetic_ubs.load(
            provenance=PROVENANCE,
            train_dir=Path(cfg["data"]["train_dir"]),
            test_dir=Path(cfg["data"]["test_dir"]),
        )
        frames = {"train": train, "validation": validation, "test": test}
    np.save(out_root / "test_labels.npy", frames["test"].y)
    np.save(out_root / "validation_labels.npy", frames["validation"].y)
    wanted = list(arms or cl.ALL_ARMS)
    results = {n: r for n in cl.ALL_ARMS if (r := done(n, out_root, cfg)) is not None}
    todo = [n for n in wanted if force or n not in results]
    text_first = [n for n in todo if n != "hybrid__logreg"] + [
        n for n in todo if n == "hybrid__logreg"
    ]
    best_text = best_text_representation(results)
    resources.load(cl.needs(text_first, best_text or "tfidf"), cfg["representations"])
    for name in text_first:
        if name == "hybrid__logreg":
            best_text = best_text_representation(results)
            if best_text is None:
                print("hybrid skipped: run the text cells first", file=sys.stderr)
                continue
            resources.load(cl.needs([name], best_text), cfg["representations"])
        print(f"[{datetime.now(UTC):%H:%M:%S}] {name} ...", flush=True)
        results[name] = run_arm(name, frames, cfg, out_root, best_text)
        r = results[name]
        print(
            f"    validation PR-AUC {r['validation']['pr_auc']:.3f}; test (a) PR-AUC "
            f"{r['test']['a']['pr_auc']:.3f}; {len(r['grid_edge_warnings'])} edge warnings",
            flush=True,
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The 12-cell placement study (SIMULATION)")
    parser.add_argument("--provenance", choices=["synthetic", "real"])
    parser.add_argument("--config", type=Path, default=Path("configs/placement_study.yaml"))
    parser.add_argument("--cells", help="comma-separated arm names (default: all)")
    parser.add_argument("--force", action="store_true", help="re-run arms already done")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.provenance is None:
        print(
            "refused: --provenance synthetic or --provenance real is required (CLAUDE.md rule 1)",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    if args.provenance != PROVENANCE:
        print(
            "refused: no real placement dataset exists for this study yet; it runs on the "
            "synthetic simulation only",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    cfg = load_config(args.config)
    arms = [c.strip() for c in args.cells.split(",")] if args.cells else None
    unknown = sorted(set(arms or []) - set(cl.ALL_ARMS))
    if unknown:
        print(f"unknown arms: {unknown}; known: {list(cl.ALL_ARMS)}", file=sys.stderr)
        return EXIT_REFUSED
    if not args.aggregate_only:
        run(cfg, arms, force=args.force)
    from ml.placement_study import report

    summary = report.aggregate(cfg)
    print(f"report: {cfg['output_dir']}/report.md ({summary['n_arms_done']} arms done)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
