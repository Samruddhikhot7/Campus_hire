"""The 12-combination role study: python -m ml.role_study.run --config configs/role_study.yaml

Reads a registered role-label dataset (make role-labels-export), refuses one tagged synthetic,
and evaluates 4 representations x 3 classifiers with repeated, group-aware, nested
cross-validation, plus controls (majority, keyword rules, shuffled labels) and the optional
"weak by design" fold-trained Word2Vec arm. Writes to output_dir:

  per_fold.csv        every outer-fold score (long format) with seed and dataset fingerprint
  folds.csv           fold assignment of every résumé, per task and repeat
  best_params.jsonl   hyper-parameters chosen by the inner grid search, per fold
  learning_curve.csv  score against training size
  summary.json        cell summaries with bootstrap intervals, statistics, controls check
  results.json        the bundle make role-study imports into the experiments table
  run.json            config, seeds, package and model versions, timings
  report.md           the human-readable report

If the data cannot support the study (too few résumés or roles with too few positives), it
writes report.md saying what is missing and exits with status 2.
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np

from ml.datasets import (
    DatasetRefusedError,
    RegisteredDataset,
    load_jsonl,
    manifest_extras,
    open_dataset,
)
from ml.role_study import config as study_config
from ml.role_study import metrics, report, representations, resources, stats
from ml.role_study.classifiers import MULTILABEL, PRIMARY
from ml.role_study.groups import GroupConfig, split_groups
from ml.role_study.protocol import (
    CONTROL_ARM,
    EXTRA_ARM,
    MAIN_ARM,
    Cell,
    fit_predict_fold,
    fold_metrics,
    outer_splits,
    stratify_labels,
)

NAMESPACE = uuid.UUID("2a0b7f0e-5d3c-4e7a-8f1b-0c9d6e5a2026")
TIME_METRICS = ("fit_seconds", "predict_seconds")
PACKAGES = ("scikit-learn", "numpy", "scipy", "gensim", "torch", "transformers")


class StudyRefusedError(RuntimeError):
    """The data cannot support the study; report.md says what is missing."""


@dataclass
class StudyData:
    dataset: RegisteredDataset
    extras: dict[str, Any]
    ids: list[str]
    texts: np.ndarray
    project_names: list[list[str]]
    roles: list[str]
    positives: dict[str, int]
    excluded_roles: dict[str, int]
    Y: np.ndarray
    primary: np.ndarray  # index into roles, -1 when unknown (tie) or not a modelled role


@dataclass
class CellResult:
    cell: Cell
    display: tuple[str, str]  # (representation, algorithm) as reported
    fold_scores: list[dict[str, Any]] = field(default_factory=list)
    oof: list[tuple[np.ndarray, np.ndarray | None]] = field(default_factory=list)


def load_data(path: Path, cfg: dict[str, Any]) -> StudyData:
    dataset = open_dataset(path)  # refuses synthetic, fixtures and tampered files
    extras = manifest_extras(dataset)
    records = sorted(load_jsonl(dataset), key=lambda r: str(r["resume_id"]))
    all_roles = list(extras.get("roles") or sorted({r for rec in records for r in rec["roles"]}))
    counts = {r: sum(r in rec["roles"] for rec in records) for r in all_roles}
    min_pos = cfg["min_positives_per_role"]
    roles = [r for r in all_roles if counts[r] >= min_pos]
    excluded = {r: counts[r] for r in all_roles if counts[r] < min_pos}
    problems = []
    if len(records) < cfg["min_records"]:
        problems.append(f"{len(records)} labelled résumés; at least {cfg['min_records']} needed")
    if len(roles) < 2:
        problems.append(
            f"{len(roles)} role(s) with >= {min_pos} positives; at least 2 needed "
            f"(positives per role: {counts})"
        )
    if problems:
        raise StudyRefusedError("; ".join(problems))
    index = {r: i for i, r in enumerate(roles)}
    Y = np.array([[int(r in rec["roles"]) for r in roles] for rec in records], dtype=int)
    primary = np.array([index.get(rec.get("primary_role") or "", -1) for rec in records])
    return StudyData(
        dataset=dataset,
        extras=extras,
        ids=[str(r["resume_id"]) for r in records],
        texts=np.array([str(r["text_masked"]) for r in records], dtype=object),
        project_names=[list(r.get("project_names") or []) for r in records],
        roles=roles,
        positives={r: counts[r] for r in roles},
        excluded_roles=excluded,
        Y=Y,
        primary=primary,
    )


def _cells(cfg: dict[str, Any], task: str) -> list[tuple[Cell, tuple[str, str]]]:
    reps, algs = cfg["representations"], cfg["classifiers"]["main"]
    out = [(Cell(task, rep, alg, MAIN_ARM), (rep, alg)) for rep in reps["main"] for alg in algs]
    out += [(Cell(task, rep, alg, EXTRA_ARM), (rep, alg)) for rep in reps["extra"] for alg in algs]
    out.append((Cell(task, "majority", "baseline", CONTROL_ARM), ("majority", "baseline")))
    out.append(
        (Cell(task, "keyword_rules", "baseline", CONTROL_ARM), ("keyword_rules", "baseline"))
    )
    shuffled = cfg["controls"]["shuffled_labels"]
    rep, alg = shuffled["representation"], shuffled["algorithm"]
    out.append((Cell(task, rep, alg, CONTROL_ARM), ("shuffled_labels", f"{rep}+{alg}")))
    return out


def _metric_fn(task: str, labels: list[str], key: str) -> stats.MetricFn:
    def fn(y: np.ndarray, p: np.ndarray, q: np.ndarray | None) -> float | None:
        m = (
            metrics.multilabel(y, p, q, labels)
            if task == MULTILABEL
            else metrics.single_label(y, p, q, labels)
        )
        return m[key]

    return fn


def _bootstrap_all(
    task: str, y: np.ndarray, oof: stats.OOF, labels: list[str], samples: int, seed: int
) -> dict[str, tuple[float | None, float | None]]:
    """95% intervals for every metric from one set of resamples (over students)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    collected: dict[str, list[float]] = {}
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        per_key: dict[str, list[float]] = {}
        for p, q in oof:
            m = (
                metrics.multilabel(y[idx], p[idx], None if q is None else q[idx], labels)
                if task == MULTILABEL
                else metrics.single_label(y[idx], p[idx], None if q is None else q[idx], labels)
            )
            for k, v in m.items():
                if v is not None:
                    per_key.setdefault(k, []).append(v)
        for k, vals in per_key.items():
            collected.setdefault(k, []).append(float(np.mean(vals)))
    out: dict[str, tuple[float | None, float | None]] = {}
    for k, vals in collected.items():
        if len(vals) >= samples // 2:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[k] = (float(lo), float(hi))
    return out


def _summarise(
    res: CellResult, task: str, y: np.ndarray, labels: list[str], cfg: dict[str, Any], seed: int
) -> list[dict[str, Any]]:
    by_metric: dict[str, list[float]] = {}
    for row in res.fold_scores:
        for k, v in row["metrics"].items():
            if v is not None:
                by_metric.setdefault(k, []).append(v)
    cis = _bootstrap_all(task, y, res.oof, labels, cfg["bootstrap"]["samples"], seed)
    rep, alg = res.display
    rows = []
    for k in sorted(by_metric):
        if k == "accuracy" and task != PRIMARY:
            continue
        vals = by_metric[k]
        lo, hi = (None, None) if k in TIME_METRICS else cis.get(k, (None, None))
        rows.append(
            {
                "task": task,
                "representation": rep,
                "algorithm": alg,
                "arm": res.cell.arm,
                "metric": k,
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "ci_low": lo,
                "ci_high": hi,
                "n_folds": len(vals),
            }
        )
    return rows


def _subsample_groups(
    train: np.ndarray, groups: np.ndarray, fraction: float, rng: np.random.Generator
) -> np.ndarray:
    if fraction >= 1:
        return train
    target = int(np.ceil(fraction * len(train)))
    chosen: list[int] = []
    for g in rng.permutation(np.unique(groups[train])):
        chosen.extend(train[groups[train] == g].tolist())
        if len(chosen) >= target:
            break
    return np.array(sorted(chosen))


def _task_arrays(data: StudyData, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row indices used, target, stratification labels) for a task."""
    if task == MULTILABEL:
        idx = np.arange(len(data.ids))
        return idx, data.Y, stratify_labels(data.Y, data.primary)
    idx = np.flatnonzero(data.primary >= 0)
    return idx, data.primary[idx], data.primary[idx]


def run_task(
    data: StudyData, groups: np.ndarray, task: str, cfg: dict[str, Any], seed: int
) -> dict[str, Any]:
    idx, target, strat = _task_arrays(data, task)
    texts, grp = data.texts[idx], groups[idx]
    labels = data.roles
    cv = cfg["cv"]
    splits = outer_splits(strat, grp, cv["repeats"], cv["folds"], seed)
    perm = np.random.default_rng(seed).permutation(len(target))
    results: list[CellResult] = []
    folds_out: list[dict[str, Any]] = []
    params_out: list[dict[str, Any]] = []
    for cell, display in _cells(cfg, task):
        shuffled = display[0] == "shuffled_labels"
        y = target[perm] if shuffled else target
        res = CellResult(cell, display)
        for r, repeat_splits in enumerate(splits):
            pred = np.zeros_like(y)
            proba: np.ndarray | None = None
            for f, (train, test) in enumerate(repeat_splits):
                out = fit_predict_fold(
                    cell,
                    texts,
                    y,
                    labels,
                    strat[perm] if shuffled else strat,
                    grp,
                    train,
                    test,
                    cfg,
                    seed + r,
                )
                pred[test] = out.pred
                if out.proba is not None:
                    if proba is None:
                        proba = np.zeros((len(y), out.proba.shape[1]))
                    proba[test] = out.proba
                res.fold_scores.append(
                    {
                        "repeat": r,
                        "fold": f,
                        "n_train": len(train),
                        "n_test": len(test),
                        "metrics": fold_metrics(task, y[test], out, labels),
                    }
                )
                if out.best_params:
                    params_out.append(
                        {
                            "task": task,
                            "cell": f"{display[0]}+{display[1]}",
                            "repeat": r,
                            "fold": f,
                            "params": out.best_params,
                        }
                    )
            res.oof.append((pred, proba))
        results.append(res)
    for r, repeat_splits in enumerate(splits):
        for f, (_, test) in enumerate(repeat_splits):
            folds_out.extend(
                {
                    "task": task,
                    "resume_id": data.ids[idx[i]],
                    "group": int(grp[i]),
                    "repeat": r,
                    "fold": f,
                }
                for i in test
            )

    cells = []
    for res in results:
        y = target[perm] if res.display[0] == "shuffled_labels" else target
        cells.extend(_summarise(res, task, y, labels, cfg, seed))

    main = {f"{r.display[0]}+{r.display[1]}": r for r in results if r.cell.arm == MAIN_ARM}
    fold_scores = {
        name: np.array([s["metrics"][metrics.PRIMARY_METRIC] or 0.0 for s in r.fold_scores])
        for name, r in main.items()
    }
    fn = _metric_fn(task, labels, metrics.PRIMARY_METRIC)

    def diff_ci(a: str, b: str) -> tuple[float | None, float | None]:
        return stats.bootstrap_diff_ci(
            fn, target, main[a].oof, main[b].oof, cfg["bootstrap"]["samples"], seed
        )

    comparison = stats.compare_cells(fold_scores, diff_ci)

    shuffled_cell = next(
        c
        for c in cells
        if c["representation"] == "shuffled_labels" and c["metric"] == "balanced_accuracy"
    )
    present = int((np.bincount(target, minlength=len(labels)) > 0).sum()) if task == PRIMARY else 0
    chance = 0.5 if task == MULTILABEL else 1.0 / max(present, 1)
    lo, hi = shuffled_cell["ci_low"], shuffled_cell["ci_high"]
    at_chance = bool(
        (lo is not None and hi is not None and lo <= chance <= hi)
        or abs(shuffled_cell["mean"] - chance) < 0.1
    )
    return {
        "task": task,
        "n": len(idx),
        "labels": labels,
        "cells": cells,
        "comparison": comparison,
        "shuffled_check": {
            "metric": "balanced_accuracy",
            "chance": chance,
            "mean": shuffled_cell["mean"],
            "ci": [lo, hi],
            "at_chance": at_chance,
        },
        "fold_rows": [
            {
                "task": task,
                "arm": r.cell.arm,
                "representation": r.display[0],
                "algorithm": r.display[1],
                **s,
            }
            for r in results
            for s in r.fold_scores
        ],
        "folds": folds_out,
        "best_params": params_out,
        "_splits": splits,
        "_arrays": (idx, target, strat),
    }


def learning_curve(
    data: StudyData, groups: np.ndarray, task_out: dict[str, Any], cfg: dict[str, Any], seed: int
) -> list[dict[str, Any]]:
    lc = cfg["learning_curve"]
    task = task_out["task"]
    idx, target, strat = task_out["_arrays"]
    texts, grp = data.texts[idx], groups[idx]
    chosen = []
    for entry in lc["cells"]:
        if entry == "best":
            best = task_out["comparison"].get("best")
            if best:
                rep, alg = best.split("+")
                chosen.append((rep, alg))
        else:
            chosen.append((entry[0], entry[1]))
    rows = []
    for rep, alg in dict.fromkeys(chosen):
        cell = Cell(task, rep, alg, MAIN_ARM)
        for fraction in lc["fractions"]:
            scores, sizes = [], []
            for r, repeat_splits in enumerate(task_out["_splits"][: lc["repeats"]]):
                for f, (train, test) in enumerate(repeat_splits):
                    rng = np.random.default_rng(seed + 1000 * r + f)
                    sub = _subsample_groups(train, grp, fraction, rng)
                    out = fit_predict_fold(
                        cell, texts, target, data.roles, strat, grp, sub, test, cfg, seed + r
                    )
                    m = fold_metrics(task, target[test], out, data.roles)
                    scores.append(m[metrics.PRIMARY_METRIC] or 0.0)
                    sizes.append(len(sub))
            rows.append(
                {
                    "task": task,
                    "cell": f"{rep}+{alg}",
                    "fraction": fraction,
                    "mean_n_train": float(np.mean(sizes)),
                    "macro_f1_mean": float(np.mean(scores)),
                    "macro_f1_sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                    "n_folds": len(scores),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in columns})


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def _refusal_report(out_dir: Path, cfg: dict[str, Any], reason: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report.refusal(cfg, reason), encoding="utf-8")


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    started = datetime.now(UTC)
    seed = int(cfg["seed"])
    out_dir = Path(cfg["output_dir"])
    data = load_data(Path(cfg["dataset"]), cfg)
    groups, group_info = split_groups(
        data.texts.tolist(), data.project_names, GroupConfig(**cfg["groups"]), seed
    )
    reps = cfg["representations"]
    model_versions = resources.load(representations.needs(reps["main"] + reps["extra"]), reps)

    tasks = [run_task(data, groups, t, cfg, seed) for t in cfg["tasks"]]
    lc_task = next((t for t in tasks if t["task"] == MULTILABEL), tasks[0])
    curve = learning_curve(data, groups, lc_task, cfg, seed)
    finished = datetime.now(UTC)

    manifest = data.dataset.manifest
    identity = {
        k: v for k, v in cfg.items() if k != "output_dir"
    }  # where results go is not part of it
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run_id = uuid.uuid5(NAMESPACE, f"{manifest.sha256}|{config_hash}")
    fold_scheme = (
        f"repeated StratifiedGroupKFold {cfg['cv']['repeats']}x{cfg['cv']['folds']}, "
        f"inner {cfg['cv']['inner_folds']}-fold"
    )
    agreement = data.extras.get("agreement") or {}
    summary = {
        "run_id": str(run_id),
        "study": cfg["study"],
        "dataset": {"name": manifest.name, "sha256": manifest.sha256, "path": str(cfg["dataset"])},
        "n_records": len(data.ids),
        "roles": data.roles,
        "positives_per_role": data.positives,
        "excluded_roles": data.excluded_roles,
        "n_with_primary": int((data.primary >= 0).sum()),
        "primary_counts": {
            data.roles[k]: v for k, v in sorted(Counter(data.primary[data.primary >= 0]).items())
        },
        "groups": group_info,
        "annotator_agreement": {
            "kappa_per_role": agreement.get("kappa_per_role"),
            "pairs": [
                {k: p[k] for k in ("annotators", "n_shared", "kappa_primary")}
                for p in agreement.get("pairs", [])
            ],
            "guidelines_version": data.extras.get("guidelines_version"),
        },
        "fold_scheme": fold_scheme,
        "keyword_rules_missing": [
            r for r in data.roles if not cfg["controls"]["keyword_rules"]["keywords"].get(r)
        ],
        "seed": seed,
        "model_versions": model_versions,
        "tasks": [
            {
                k: v
                for k, v in t.items()
                if not k.startswith("_") and k not in ("fold_rows", "folds", "best_params")
            }
            for t in tasks
        ],
        "learning_curve": curve,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    fold_rows = []
    for t in tasks:
        for row in t["fold_rows"]:
            for metric, value in row["metrics"].items():
                if metric == "accuracy" and t["task"] != PRIMARY:
                    continue
                fold_rows.append(
                    {
                        "run_id": str(run_id),
                        "seed": seed,
                        "dataset_sha256": manifest.sha256,
                        **{
                            k: row[k]
                            for k in (
                                "task",
                                "arm",
                                "representation",
                                "algorithm",
                                "repeat",
                                "fold",
                                "n_train",
                                "n_test",
                            )
                        },
                        "metric": metric,
                        "value": value,
                    }
                )
    columns = [
        "run_id",
        "seed",
        "dataset_sha256",
        "task",
        "arm",
        "representation",
        "algorithm",
        "repeat",
        "fold",
        "n_train",
        "n_test",
        "metric",
        "value",
    ]
    _write_csv(out_dir / "per_fold.csv", fold_rows, columns)
    _write_csv(
        out_dir / "folds.csv",
        [f for t in tasks for f in t["folds"]],
        ["task", "resume_id", "group", "repeat", "fold"],
    )
    with (out_dir / "best_params.jsonl").open("w", encoding="utf-8") as fh:
        for t in tasks:
            for p in t["best_params"]:
                fh.write(json.dumps(p, sort_keys=True, default=str) + "\n")
    _write_csv(
        out_dir / "learning_curve.csv",
        curve,
        ["task", "cell", "fraction", "mean_n_train", "macro_f1_mean", "macro_f1_sd", "n_folds"],
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    run_meta = {
        "run_id": str(run_id),
        "study": cfg["study"],
        "dataset": {"name": manifest.name, "sha256": manifest.sha256},
        "synthetic": manifest.synthetic,
        "n_samples": len(data.ids),
        "config": cfg,
        "config_sha256": config_hash,
        "fold_scheme": fold_scheme,
        "seeds": {"base": seed, "outer_repeats": [seed + r for r in range(cfg["cv"]["repeats"])]},
        "versions": _versions(),
        "model_versions": model_versions,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
    }
    (out_dir / "run.json").write_text(json.dumps(run_meta, indent=1, default=str) + "\n")
    bundle = {
        "run": run_meta,
        "summary": {
            k: summary[k]
            for k in (
                "tasks",
                "annotator_agreement",
                "groups",
                "learning_curve",
                "positives_per_role",
            )
        },
        "folds": [
            {
                k: r[k]
                for k in (
                    "task",
                    "arm",
                    "representation",
                    "algorithm",
                    "repeat",
                    "fold",
                    "metric",
                    "value",
                    "n_test",
                )
            }
            for r in fold_rows
        ],
        "cells": [c for t in tasks for c in t["cells"]],
    }
    (out_dir / "results.json").write_text(json.dumps(bundle, default=str) + "\n")
    (out_dir / "report.md").write_text(report.render(summary, run_meta), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The 12-combination role study")
    parser.add_argument("--config", type=Path, default=Path("configs/role_study.yaml"))
    args = parser.parse_args(argv)
    cfg = study_config.load(args.config)
    try:
        summary = run(cfg)
    except FileNotFoundError:
        reason = f"no registered role-label dataset at {cfg['dataset']}"
        _refusal_report(Path(cfg["output_dir"]), cfg, reason)
        print(f"study not run: {reason}\nsee {cfg['output_dir']}/report.md", file=sys.stderr)
        return 2
    except DatasetRefusedError as exc:
        _refusal_report(Path(cfg["output_dir"]), cfg, f"dataset refused: {exc}")
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except StudyRefusedError as exc:
        _refusal_report(Path(cfg["output_dir"]), cfg, str(exc))
        print(f"study not run: {exc}\nsee {cfg['output_dir']}/report.md", file=sys.stderr)
        return 2
    for t in summary["tasks"]:
        print(f"{t['task']}: {t['comparison']['verdict']}")
    print(f"report: {cfg['output_dir']}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
