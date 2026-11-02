"""Aggregate the arms of the placement study into summary.json, per_cell_validation.csv, the
paired comparison matrix and report.md. Reads only the arm files (never the data), so it can
be re-run at any time. Every output carries data_provenance = "synthetic"."""

import csv
import itertools
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ml.data.synthetic_ubs import BANNER, MANIFEST_NAME, PROVENANCE
from ml.datasets import load_manifest
from ml.placement_study import cells as cl
from ml.placement_study import diagnostics, run, select
from ml.placement_study import metrics as pm

SCENARIOS = {
    "a": "résumé-stated academics as given",
    "b": "every academic field removed (features and education lines of model_text)",
    "c": "30% of résumés with academics blanked (seeded stress run)",
}


def _f(x: Any, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _ci(point: dict[str, Any], metric: str) -> str:
    lo, hi = (point.get("ci95") or {}).get(metric, [None, None])
    return f"{_f(point.get(metric))} [{_f(lo)}, {_f(hi)}]"


def load_results(out_root: Path) -> dict[str, dict[str, Any]]:
    results = {}
    for name in cl.ALL_ARMS:
        path = out_root / name / "cell.json"
        if path.is_file():
            results[name] = json.loads(path.read_text())
    return results


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return [float(x) for x in adjusted]


def comparison_matrix(
    out_root: Path, results: dict[str, dict[str, Any]], y: np.ndarray, samples: int, seed: int
) -> list[dict[str, Any]]:
    """Every pair of arms (scenario a, test): paired bootstrap of the PR-AUC and ROC-AUC
    differences (same resamples for both arms), two-sided bootstrap p-value, Holm-adjusted."""
    names = [n for n in results if results[n]["kind"] != "control"]
    scores = {n: np.load(out_root / n / "scores.npz")["test_a"] for n in names}
    indices = pm.bootstrap_indices(len(y), samples, seed)
    boot: dict[str, dict[str, np.ndarray]] = {}
    for n in names:
        s = scores[n]
        boot[n] = {
            "pr_auc": np.array([pm.average_precision(y[i], s[i]) or np.nan for i in indices]),
            "roc_auc": np.array([pm.roc_auc(y[i], s[i]) or np.nan for i in indices]),
        }
    rows = []
    for a, b in itertools.combinations(names, 2):
        row: dict[str, Any] = {"a": a, "b": b}
        for metric in ("pr_auc", "roc_auc"):
            d = boot[a][metric] - boot[b][metric]
            d = d[np.isfinite(d)]
            point = (results[a]["test"]["a"][metric] or 0) - (results[b]["test"]["a"][metric] or 0)
            p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))) if len(d) else 1.0
            row[metric] = {"difference": point, "ci95": pm.interval(d), "p": p}
        rows.append(row)
    for metric in ("pr_auc", "roc_auc"):
        for row, adj in zip(rows, holm([r[metric]["p"] for r in rows]), strict=True):
            row[metric]["p_holm"] = adj
    return rows


def _pair(pairs: list[dict[str, Any]], a: str, b: str) -> dict[str, Any] | None:
    """The paired test comparison a minus b (sign and interval flipped if stored as b, a)."""
    for row in pairs:
        if (row["a"], row["b"]) == (a, b):
            return dict(row["pr_auc"])
        if (row["a"], row["b"]) == (b, a):
            lo, hi = row["pr_auc"]["ci95"]
            return {
                **row["pr_auc"],
                "difference": -row["pr_auc"]["difference"],
                "ci95": [None if hi is None else -hi, None if lo is None else -lo],
            }
    return None


def _ranks(results: dict[str, dict[str, Any]], pool: list[str], key: Any) -> dict[str, int]:
    order = sorted(pool, key=lambda n: -(key(results[n]) or -1.0))
    return {n: i + 1 for i, n in enumerate(order)}


ALPHA = 0.05
STATEMENTS = {
    "best": "The serving cell has the highest test PR-AUC of the 12 cells and the reference arms.",
    "tied": "The serving cell is statistically tied with the best arm, {best} "
    "(paired bootstrap, Holm-adjusted p >= 0.05).",
    "behind": "The serving cell is behind the best arm, {best} "
    "(paired bootstrap, Holm-adjusted p < 0.05).",
}


def chosen_model(
    serving: str | None, results: dict[str, dict[str, Any]], pairs: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The serving cell (CLAUDE.md rule 10) among the 12 cells and the reference arms: its rank
    by validation and by test PR-AUC, and whether it is statistically tied with the best arm by
    test PR-AUC (paired bootstrap over test rows, Holm-adjusted over all pairs), with exactly
    one statement."""
    pool = [n for n in cl.TEXT_CELLS + cl.REFERENCE_ARMS if n in results]
    if not serving or serving not in pool or len(pool) < len(cl.TEXT_CELLS + cl.REFERENCE_ARMS):
        return None
    val_rank = _ranks(results, pool, lambda r: r["validation"]["pr_auc"])
    test_rank = _ranks(results, pool, lambda r: r["test"]["a"]["pr_auc"])
    best = min(pool, key=lambda n: test_rank[n])
    difference = None if best == serving else _pair(pairs, serving, best)
    if best == serving:
        status = "best"
    elif difference is not None and difference["p_holm"] >= ALPHA:
        status = "tied"
    else:
        status = "behind"

    def scores(n: str) -> dict[str, Any]:
        r = results[n]
        t = r["test"]["a"]
        return {
            "validation_pr_auc": r["validation"]["pr_auc"],
            "validation_pr_auc_se": r["validation"]["pr_auc_bootstrap_se"],
            "validation_rank": val_rank[n],
            "test_pr_auc": t["pr_auc"],
            "test_pr_auc_ci95": (t.get("ci95") or {}).get("pr_auc"),
            "test_roc_auc": t["roc_auc"],
            "test_roc_auc_ci95": (t.get("ci95") or {}).get("roc_auc"),
            "test_rank": test_rank[n],
            "test_n_positives": t["n_positives"],
        }

    return {
        "data_provenance": PROVENANCE,
        "serving_cell": serving,
        "pool": pool,
        "pool_size": len(pool),
        "best_by_test": best,
        "best_by_validation": min(pool, key=lambda n: val_rank[n]),
        "status": status,
        "statement": STATEMENTS[status].format(best=best),
        "alpha": ALPHA,
        "arms": {n: scores(n) for n in dict.fromkeys([serving, best])},
        "paired_test_difference": difference,
    }


def _latency(out_root: Path) -> dict[str, Any]:
    out = {}
    for device in ("cpu", "cuda"):
        path = out_root / f"latency_{device}.json"
        if path.is_file():
            out[device] = json.loads(path.read_text())
    return out


def _dataset_info(cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("train_dir", "test_dir"):
        d = Path(cfg["data"][key])
        m = load_manifest(d)
        out[m.name] = {"sha256": m.sha256, "file": m.data_file, "synthetic": m.synthetic}
    manifest = json.loads((Path(cfg["data"]["train_dir"]) / MANIFEST_NAME).read_text())
    meta = manifest.get("metadata", {})
    out["split_counts"] = meta.get("counts")
    out["split_positives"] = meta.get("positives")
    return out


def _ceiling(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """An optional reference line for the forest plot, from the study config only (never from
    the dataset's audit files). It must name its source; without one it is not shown."""
    c = cfg.get("ceiling")
    if not isinstance(c, dict) or not c.get("source"):
        return None
    return {
        "pr_auc": c.get("pr_auc"),
        "roc_auc": c.get("roc_auc"),
        "source": str(c["source"]),
    }


def _reproducibility(cfg: dict[str, Any], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    finished = sorted(str(r["finished_at"]) for r in results.values() if r.get("finished_at"))
    fit = {
        n: sum(
            (r.get("timings") or {}).get(k) or 0.0
            for k in ("representation_fit_seconds", "classifier_fit_seconds")
        )
        for n, r in results.items()
    }
    environments = {
        json.dumps(r["environment"], sort_keys=True)
        for r in results.values()
        if r.get("environment")
    }
    return {
        "seed": cfg.get("seed"),
        "config_hash": run.config_hash(cfg),
        "config": cfg,
        "first_arm_finished_at": finished[0] if finished else None,
        "last_arm_finished_at": finished[-1] if finished else None,
        "fit_seconds_total": sum(fit.values()),
        "fit_seconds_by_arm": fit,
        # The environment each arm recorded when it ran; the one aggregating is given too.
        "arm_environments": [json.loads(e) for e in sorted(environments)],
        "arms_without_environment": sorted(
            n for n, r in results.items() if not r.get("environment")
        ),
        "aggregated_with": diagnostics.environment(),
        "aggregated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def aggregate(cfg: dict[str, Any]) -> dict[str, Any]:
    out_root = Path(cfg["output_dir"])
    results = load_results(out_root)
    data = _dataset_info(cfg)
    warnings = [w for r in results.values() for w in r.get("grid_edge_warnings", [])]
    summary: dict[str, Any] = {
        "data_provenance": PROVENANCE,
        "banner": BANNER,
        "study": cfg["study"],
        "data": data,
        "n_arms_done": len(results),
        "arms_missing": [n for n in cl.ALL_ARMS if n not in results],
        "similarity_ablation": "not evaluated on synthetic data (the dataset has no job posting)",
        "grid_edge_warnings": warnings,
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
                )
            }
            # Recorded by newer runs only: None for an arm cached from before.
            | {k: r.get(k) for k in ("diagnostics", "config_hash", "finished_at", "environment")}
            for n, r in results.items()
        },
        "ceiling": _ceiling(cfg),
        "reproducibility": _reproducibility(cfg, results),
    }
    with (out_root / "per_cell_validation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "data_provenance",
                "arm",
                "kind",
                "representation",
                "classifier",
                "params",
                "val_pr_auc",
                "val_pr_auc_se",
                "val_roc_auc",
                "val_brier",
                "threshold",
                "val_precision",
                "val_recall",
                "val_f1",
                "val_n",
                "val_n_positives",
                "val_placed_rate",
            ]
        )
        for n, r in results.items():
            v = r["validation"]
            writer.writerow(
                [
                    PROVENANCE,
                    n,
                    r["kind"],
                    r["representation"],
                    r["classifier"],
                    json.dumps(r["params"]),
                    v["pr_auc"],
                    v["pr_auc_bootstrap_se"],
                    v["roc_auc"],
                    v["brier"],
                    r["threshold"],
                    v["precision"],
                    v["recall"],
                    v["f1"],
                    v["n"],
                    v["n_positives"],
                    v["placed_rate"],
                ]
            )
    rows: list[dict[str, Any]] = []
    if len(results) >= 2:
        y = _test_labels(out_root, results)
        if y is not None:
            rows = comparison_matrix(out_root, results, y, cfg["bootstrap"]["samples"], cfg["seed"])
    (out_root / "comparison_matrix.json").write_text(
        json.dumps(
            {"data_provenance": PROVENANCE, "banner": BANNER, "scenario": "a", "pairs": rows},
            indent=1,
        )
    )
    serving = select.serving_cell(cfg) if cfg.get("serving") else None
    summary["selection"] = select.decide(results)  # the written rule, as information
    summary["chosen_model"] = chosen_model(serving, results, rows)
    summary["latency"] = _latency(out_root)
    explainer = out_root / "models" / "explain_serving_choice.json"
    summary["explanation"] = json.loads(explainer.read_text()) if explainer.is_file() else None
    finalized = out_root / "selection.json"
    if finalized.is_file():
        summary["registered"] = json.loads(finalized.read_text())
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out_root / "report.md").write_text(render(summary, rows, results), encoding="utf-8")
    return summary


def _test_labels(out_root: Path, results: dict[str, dict[str, Any]]) -> np.ndarray | None:
    path = out_root / "test_labels.npy"
    return np.load(path) if path.is_file() else None


def render(
    summary: dict[str, Any], pairs: list[dict[str, Any]], results: dict[str, dict[str, Any]]
) -> str:
    data = summary["data"]
    counts, positives = data.get("split_counts") or {}, data.get("split_positives") or {}
    out = [
        "# Placement study (12 cells + reference arms)",
        "",
        f"> **{BANNER}.** data_provenance = synthetic. These numbers describe a simulator, not "
        "real placements, and are not evidence about real students.",
        "",
        "## Data and protocol",
        "",
        "| Split | Résumés | Positives (ubs_placed, simulated) | Placed rate |",
        "|---|---|---|---|",
    ]
    for split in ("train", "validation", "test"):
        n, p = counts.get(split), positives.get(split)
        rate = f"{p / n:.4f}" if n and p is not None else "–"
        out.append(f"| {split} | {n} | {p} | {rate} |")
    out += [
        "",
        "Datasets: "
        + "; ".join(
            f"`{k}` sha256 `{v['sha256'][:16]}…`"
            for k, v in data.items()
            if isinstance(v, dict) and "sha256" in v
        )
        + ".",
        "",
        "- **Fixed split** from split_manifest.json (no re-splitting). Every representation is "
        "fitted on train only; hyper-parameters are chosen on validation PR-AUC; each arm's "
        "threshold maximises F1 on validation; the test split is scored once per arm and scenario.",
        "- **Features:** model_text (name, e-mail, phone, college, school, city and state masked) "
        "and résumé-stated academics (as stated on the résumé, unverified) with missing "
        "indicators, counts and skill flags. College, school, city and name are never features.",
        f"- **Similarity features:** {summary['similarity_ablation']}.",
        "- **Metrics:** 95% bootstrap intervals over test rows (2,000 resamples, the same "
        "resamples for every arm). Accuracy is always shown beside predicting everyone "
        '"not placed".',
        "",
    ]
    for scenario, label in SCENARIOS.items():
        out += [
            f"## Test, scenario ({scenario}): {label}",
            "",
            "| Arm | Kind | Val PR-AUC ± SE | PR-AUC | ROC-AUC | Brier | F1 | Precision | "
            "Recall | Bal. acc. | MCC | Accuracy (all not placed) | n pos |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, r in results.items():
            t = r["test"].get(scenario)
            if not t:
                continue
            v = r["validation"]
            out.append(
                f"| {name} | {r['kind']} | {_f(v['pr_auc'])} ± {_f(v['pr_auc_bootstrap_se'])} "
                f"| {_ci(t, 'pr_auc')} | {_ci(t, 'roc_auc')} | {_ci(t, 'brier')} | {_ci(t, 'f1')} "
                f"| {_ci(t, 'precision')} | {_ci(t, 'recall')} | {_ci(t, 'balanced_accuracy')} "
                f"| {_ci(t, 'mcc')} | {_f(t['accuracy'])} ({_f(t['accuracy_all_not_placed'])}) "
                f"| {t['n_positives']} |"
            )
        out.append("")
    out += [
        "## Cost",
        "",
        "| Arm | Params | Threshold | Feature dim | Model size (MB) | "
        "Fit s (repr. + classifier) | Inference s / 1,000 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        tm = r["timings"]
        size = f"{r['model_size_bytes'] / 1e6:.1f}" if r.get("model_size_bytes") else "–"
        out.append(
            f"| {name} | `{json.dumps(r['params'])}` | {_f(r['threshold'], 4)} | "
            f"{r['feature_dimension']} | {size} | {tm['representation_fit_seconds']:.1f} + "
            f"{tm['classifier_fit_seconds']:.1f} | {tm.get('inference_seconds_per_1000', 0):.2f} |"
        )
    out += [
        "",
        "BERT encoding is cached (data/cache/bert): tfidf_bert inference times exclude "
        "encoding new text, about 0.3 s per résumé on this CPU.",
        "",
    ]

    out += [
        "## Learning curves (validation PR-AUC)",
        "",
        "| Arm | 10% | 25% | 50% | 100% |",
        "|---|---|---|---|---|",
    ]
    for name, r in results.items():
        if r["learning_curve"]:
            vals = {c["fraction"]: c["validation_pr_auc"] for c in r["learning_curve"]}
            out.append(
                f"| {name} | " + " | ".join(_f(vals.get(f)) for f in (0.1, 0.25, 0.5, 1.0)) + " |"
            )
    shuffled = results.get("shuffled__tfidf__logreg")
    if shuffled:
        t = shuffled["test"]["a"]
        out += [
            "",
            f"**Shuffled-label control:** test PR-AUC {_ci(t, 'pr_auc')} against the "
            f"placed rate {_f(t['placed_rate'], 4)} (a model trained on shuffled labels must "
            "score near the placed rate).",
        ]
    out += ["", "## Grid-edge warnings", ""]
    warnings = summary["grid_edge_warnings"]
    out += [
        f"- {w['arm']}: {w['param']} = {w['value']} on the {w['edge']} edge; {w['action']}"
        for w in warnings
    ] or ["- none"]
    significant = [p for p in pairs if p["pr_auc"]["p_holm"] < 0.05]
    out += [
        "",
        "## Paired comparisons (scenario a, test)",
        "",
        f"{len(pairs)} pairs; full matrix in comparison_matrix.json. Pairs whose PR-AUC "
        f"difference has a Holm-adjusted p < 0.05: {len(significant)}.",
    ]
    for p in sorted(significant, key=lambda p: -abs(p["pr_auc"]["difference"]))[:15]:
        lo, hi = p["pr_auc"]["ci95"]
        out.append(
            f"- {p['a']} − {p['b']}: {p['pr_auc']['difference']:+.3f} "
            f"[{_f(lo)}, {_f(hi)}], p_holm {p['pr_auc']['p_holm']:.4f}"
        )
    out += render_chosen_model(summary, results)
    out += [
        "",
        "## The written selection rule (information only)",
        "",
        "The serving cell is fixed by project decision; the rule of docs/model_selection.md "
        "(validation only) is computed for information and registers nothing.",
        "",
    ]
    for title, key in (("All arms", "overall"), ("Text cells only", "text_cells_only")):
        d = summary["selection"].get(key)
        if not d:
            out.append(f"- {title}: not decided (arms missing).")
            continue
        out.append(f"- {title}: the rule would pick {d['winner']}. {d['reason']}")
    out += [
        "",
        "## Limitations",
        "",
        "- Synthetic résumés and simulated labels: the study measures how well each arm recovers "
        "the generator's labelling rule. It says nothing about real UBS placements.",
        "- Validation and test come from seed records disjoint from the training seeds, but all "
        "are generated by one simulator: real résumés will differ in style and content.",
        "- With about 61 test positives the intervals are wide; overlapping intervals mean the "
        "arms are not distinguishable on this data.",
        "- No job posting exists, so the similarity features and their ablation are not "
        "evaluated here.",
        "",
    ]
    return "\n".join(out)


def render_chosen_model(summary: dict[str, Any], results: dict[str, dict[str, Any]]) -> list[str]:
    comp = summary.get("chosen_model")
    out = ["", "## Chosen model: the serving cell", ""]
    if not comp:
        return [*out, "Not decided: arms missing, or no serving.cell in the config.", ""]
    cell, best = comp["serving_cell"], comp["best_by_test"]
    out += [
        f"The project serves one model, **{cell}**, fixed by project decision "
        "(configs/placement_study.yaml serving.cell; CLAUDE.md rule 10). Ranks are among the "
        f"{comp['pool_size']} arms: the 12 cells and the reference arms (1 = highest PR-AUC).",
        "",
        "| Arm | Role | Val PR-AUC ± SE | Val rank | Test PR-AUC [95% CI] | Test rank | "
        "Test ROC-AUC [95% CI] | n pos (test) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, sc in comp["arms"].items():
        role = " and ".join(
            r for r, n in (("serving cell", cell), ("best by test PR-AUC", best)) if n == name
        )
        lo, hi = sc["test_pr_auc_ci95"] or [None, None]
        rlo, rhi = sc["test_roc_auc_ci95"] or [None, None]
        out.append(
            f"| {name} | {role} | {_f(sc['validation_pr_auc'])} ± "
            f"{_f(sc['validation_pr_auc_se'])} | {sc['validation_rank']} | "
            f"{_f(sc['test_pr_auc'])} [{_f(lo)}, {_f(hi)}] | {sc['test_rank']} | "
            f"{_f(sc['test_roc_auc'])} [{_f(rlo)}, {_f(rhi)}] | {sc['test_n_positives']} |"
        )
    d = comp["paired_test_difference"]
    out.append("")
    if d:
        lo, hi = d["ci95"]
        out.append(
            f"Paired bootstrap on test (scenario a, same resamples for both arms), PR-AUC of "
            f"{cell} − {best}: {d['difference']:+.3f} [{_f(lo)}, {_f(hi)}], two-sided "
            f"p {_p(d['p'])}, Holm-adjusted over all pairs p {_p(d['p_holm'])} "
            f"(tied when ≥ {comp['alpha']})."
        )
    out += [
        "",
        f"Highest validation PR-AUC: {comp['best_by_validation']}.",
        "",
        f"**{comp['statement']}**",
        "",
    ]
    out += _render_serving_details(summary, results, cell)
    return out


def _render_serving_details(
    summary: dict[str, Any], results: dict[str, dict[str, Any]], cell: str
) -> list[str]:
    out = [f"### {cell}: grid, threshold and calibration", ""]
    r = results.get(cell)
    if r:
        out += [
            "Grid searched on validation PR-AUC (min_samples_leaf is widened past an edge; "
            "max_features is categorical, so it has no edge to widen):",
            "",
            "| Params | Val PR-AUC |",
            "|---|---|",
        ]
        for t in sorted(r["search"], key=lambda t: -(t["val_pr_auc"] or -1)):
            out.append(f"| `{json.dumps(t['params'], sort_keys=True)}` | {_f(t['val_pr_auc'])} |")
        edges = r.get("grid_edge_warnings") or []
        out += [
            "",
            f"Chosen: `{json.dumps(r['params'], sort_keys=True)}`. Grid edges: "
            + (
                "; ".join(
                    f"{w['param']} = {w['value']} ({w['edge']}): {w['action']}" for w in edges
                )
                if edges
                else "none (the choice is inside the grid)"
            )
            + ".",
            "",
        ]
    reg = summary.get("registered") or {}
    c = next((c for c in reg.get("candidates", []) if c["name"] == "serving_choice"), None)
    if not c or c["arm"] != cell:
        return [*out, "Not registered yet: run `make placement-study-select`.", ""]
    cal = c.get("calibration") or {}
    v, t = cal.get("validation") or {}, cal.get("test")
    out += [
        f"Registered as **serving_choice** (status candidate). Threshold {c['threshold']:.4f}, "
        f"chosen on the calibrated validation probabilities (maximises F1). At it, on "
        f"validation: precision {c['validation_precision']:.3f}, recall "
        f"{c['validation_recall']:.3f}.",
        "",
        f"Calibration: {cal.get('method', 'sigmoid')}. Brier on validation "
        f"{_f(v.get('brier'), 4)} (in-sample for the calibrator; uncalibrated "
        f"{_f(v.get('brier_uncalibrated'), 4)}).",
    ]
    if t:
        ci = t["ci95"]
        out += [
            f"Brier on test {_f(t['brier'], 4)} [{_f(ci['brier'][0], 4)}, {_f(ci['brier'][1], 4)}] "
            f"(uncalibrated {_f(t['brier_uncalibrated'], 4)}). At the threshold on test: "
            f"precision {_ci(t, 'precision')}, recall {_ci(t, 'recall')}; placed rate "
            f"{_f(t['placed_rate'], 4)}, {t['n_positives']} positives of {t['n']}.",
            "",
            f"Calibration curve on test ({t['note']}):",
            "",
            "| Predicted range | n | Positives | Mean predicted | Observed rate |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {_f(b['lower'], 4)}–{_f(b['upper'], 4)} | {b['n']} | {b['n_positives']} | "
            f"{_f(b['mean_predicted'], 4)} | {_f(b['observed_rate'], 4)} |"
            for b in t["bins"]
        ]
    else:
        out.append(f"Calibration on test: {cal.get('test_note', 'not computed')}.")
    rep = c.get("study_reproduction")
    if rep:
        out += [
            "",
            f"The refit reproduces the study's validation scores: max difference "
            f"{rep['max_abs_difference']:.1e} over {rep['n']} résumés.",
        ]
    pin = c.get("embedding_model")
    if pin:
        out += [
            "",
            f"Embedding model pinned in the registry: `{pin['name']}` revision "
            f"`{pin['revision']}` ({pin['model_version']}), baked into the ml-service image.",
        ]
    out += _render_explanation(summary.get("explanation"))
    out += ["", "### Latency of a new résumé", ""]
    latency = summary.get("latency") or {}
    for device in ("cpu", "cuda"):
        m = latency.get(device)
        if not m:
            out.append(f"- {device.upper()}: not measured.")
            continue
        if m.get("status") != "measured":
            out.append(f"- {device.upper()}: {m.get('note', 'not measured')}.")
            continue
        e = m["encode_seconds"]
        out.append(
            f"- {device.upper()} ({m['device_name']}, {m['threads']} threads): BERT encoding "
            f"median {e['median']:.2f} s, p90 {e['p90']:.2f} s, max {e['max']:.2f} s per résumé "
            f"over {m['n']} résumés ({m['median_chunks']:.0f} chunk(s) median); prediction with "
            f"the embedding cached median {m['predict_cached_seconds']['median'] * 1000:.0f} ms."
        )
    out += [
        "",
        "So POST /predictions answers 202 with a job id when the résumé's embedding is not "
        "cached; the embeddings worker computes it once per résumé text and caches it by text "
        "hash.",
        "",
    ]
    return out


def _render_explanation(e: dict[str, Any] | None) -> list[str]:
    out = ["", "### Explanation (docs/explain.md)", ""]
    if not e:
        return [*out, "Not built yet: run `make placement-study-explain`."]
    out.append(
        f"Method: {e['method']} (SHAP over résumé sections through the full serving pipeline; "
        "contributions are of whole sections, not word-level reasons)."
    )
    g = e.get("global_sections")
    if g:
        out += [
            "",
            f"Global mean absolute section contribution (calibrated probability) over {g['n']} "
            "validation résumés (seeded sample):",
            "",
            "| Section | Mean abs. contribution | When present | Share present |",
            "|---|---|---|---|",
        ]
        ranked = sorted(g["mean_abs_contribution"].items(), key=lambda kv: -kv[1])
        out += [
            f"| {p} | {v:.4f} | {g['mean_abs_contribution_when_present'][p]:.4f} | "
            f"{g['share_present'][p]:.2f} |"
            for p, v in ranked
        ]
        st = g["stability"]
        if st["mean"] is not None:
            out += [
                "",
                f"Ranking stability across PermutationExplainer seeds: mean Spearman "
                f"{st['mean']:.2f} (min {st['min']:.2f}) over {st['n_comparisons']} comparisons.",
            ]
    f = e.get("fidelity") or {}
    if f.get("kind") == "companion":
        out += [
            "",
            f"Companion model (logistic regression on the structured features): fidelity to the "
            f"serving model on validation, Spearman {_f(f['spearman'])}; label agreement "
            f"{_f(f['label_agreement'])} (a companion flagging nobody: "
            f"{_f(f['label_agreement_if_companion_flagged_nobody'])}), Cohen's kappa "
            f"{_f(f['cohen_kappa'])}; serving flags {f['serving_flagged']}, companion "
            f"{f['companion_flagged']} of {f['n']}.",
        ]
    return out
