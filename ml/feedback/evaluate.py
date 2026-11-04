"""Evaluate aspect sentiment on faculty-labelled rows: stratified cross-validation and bootstrap
intervals, never a single 80/20 split.

    python -m ml.feedback.evaluate --provenance real --labels data/annotations/feedback_labels.jsonl
        [--finetune] [--config configs/feedback.json]       (make feedback-eval)

Labelled rows, one JSON object per line: {"sentence": ..., "aspect": ..., "sentiment": ...}
with an aspect from the configuration and positive, neutral or negative. The file is the
labellers' work: this module never creates labels.

Folds are StratifiedKFold on the sentiment (seeded); the lexicon baseline is scored on the same
folds as the fine-tuned model so the two are comparable. The pooled out-of-fold predictions give
macro-F1, per-class F1 and accuracy beside the majority-class baseline, with percentile
bootstrap intervals over rows. Output: <out>/metrics.json with the labels' SHA-256 and the fold
assignments.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ml.feedback import finetune
from ml.feedback.lexicon import DEFAULT_CONFIG, LexiconModel, load_config

LABELS = finetune.LABELS
FitPredict = Callable[[Sequence[dict[str, str]], Sequence[dict[str, str]], int], list[str]]


class EvaluationError(ValueError):
    pass


def read_labels(path: Path, cfg: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("aspect") not in cfg["aspects"] or r.get("sentiment") not in LABELS:
            raise EvaluationError(
                f"line {n}: aspect must be configured and sentiment one of {LABELS}"
            )
        if not str(r.get("sentence") or "").strip():
            raise EvaluationError(f"line {n}: empty sentence")
        rows.append(
            {"sentence": str(r["sentence"]), "aspect": r["aspect"], "sentiment": r["sentiment"]}
        )
    return rows


def _f1(y: Sequence[str], p: Sequence[str], label: str) -> float:
    tp = sum(a == label and b == label for a, b in zip(y, p, strict=True))
    fp = sum(a != label and b == label for a, b in zip(y, p, strict=True))
    fn = sum(a == label and b != label for a, b in zip(y, p, strict=True))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def scores(y: Sequence[str], p: Sequence[str]) -> dict[str, float]:
    per = {f"f1_{lab}": _f1(y, p, lab) for lab in LABELS}
    majority = max(LABELS, key=list(y).count)
    return {
        "macro_f1": float(np.mean(list(per.values()))),
        **per,
        "accuracy": float(np.mean([a == b for a, b in zip(y, p, strict=True)])),
        "accuracy_majority_baseline": float(np.mean([a == majority for a in y])),
    }


def bootstrap(y: Sequence[str], p: Sequence[str], n_boot: int, seed: int) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    ya, pa = np.array(y), np.array(p)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, len(ya), len(ya))
        for k, v in scores(list(ya[idx]), list(pa[idx])).items():
            draws.setdefault(k, []).append(v)
    return {
        k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()
    }


def folds(rows: Sequence[dict[str, str]], k: int, seed: int) -> list[int]:
    from sklearn.model_selection import StratifiedKFold

    y = [r["sentiment"] for r in rows]
    smallest = min(y.count(lab) for lab in set(y))
    k = min(k, smallest)
    if k < 2:
        raise EvaluationError("every sentiment needs at least 2 labelled rows for cross-validation")
    assignment = [0] * len(rows)
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y)):
        for i in test:
            assignment[int(i)] = f
    return assignment


def cross_validate(
    rows: Sequence[dict[str, str]],
    fit_predict: FitPredict,
    assignment: Sequence[int],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    predicted: list[str] = [""] * len(rows)
    for f in sorted(set(assignment)):
        train = [r for r, a in zip(rows, assignment, strict=True) if a != f]
        test_idx = [i for i, a in enumerate(assignment) if a == f]
        for i, label in zip(
            test_idx, fit_predict(train, [rows[i] for i in test_idx], seed + f), strict=True
        ):
            predicted[i] = label
    y = [r["sentiment"] for r in rows]
    return {
        "n": len(rows),
        "metrics": scores(y, predicted),
        "ci95": bootstrap(y, predicted, n_boot, seed),
    }


def lexicon_fit_predict(cfg: dict[str, Any]) -> FitPredict:
    model = LexiconModel(cfg)
    return lambda _train, test, _seed: [model.sentiment(r["sentence"], r["aspect"]) for r in test]


def evaluate(
    rows: Sequence[dict[str, str]], cfg: dict[str, Any], *, finetune_too: bool
) -> dict[str, Any]:
    ev = cfg["evaluation"]
    seed, n_boot = int(ev["seed"]), int(ev["bootstrap"])
    if finetune_too:
        finetune.check_enough(len(rows), cfg)  # refuse before any work
    assignment = folds(rows, int(ev["cv_folds"]), seed)
    out: dict[str, Any] = {
        "counts": {lab: sum(r["sentiment"] == lab for r in rows) for lab in LABELS},
        "n_folds": len(set(assignment)),
        "fold_assignment": assignment,
        "lexicon": cross_validate(rows, lexicon_fit_predict(cfg), assignment, n_boot, seed),
    }
    if finetune_too:
        out["bert_finetuned"] = cross_validate(
            rows, lambda tr, te, s: finetune.fit_predict(tr, te, cfg, s), assignment, n_boot, seed
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate feedback aspect sentiment")
    parser.add_argument("--provenance", choices=["real", "synthetic"])
    parser.add_argument(
        "--labels", type=Path, default=Path("data/annotations/feedback_labels.jsonl")
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/results/feedback_eval"))
    args = parser.parse_args(argv)
    if args.provenance is None:
        print(
            "refused: --provenance real or --provenance synthetic is required (CLAUDE.md rule 1)",
            file=sys.stderr,
        )
        return 2
    if not args.labels.is_file():
        print(
            f"no labelled feedback at {args.labels}: needed, one JSON object per line, "
            '{"sentence": ..., "aspect": ..., "sentiment": "positive|neutral|negative"}, '
            "labelled by faculty. Nothing was created.",
            file=sys.stderr,
        )
        return 2
    cfg = load_config(args.config)
    try:
        rows = read_labels(args.labels, cfg)
        result = evaluate(rows, cfg, finetune_too=args.finetune)
    except finetune.FineTuneRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (EvaluationError, json.JSONDecodeError) as exc:
        print(f"invalid labels in {args.labels}: {exc}. Nothing was trained.", file=sys.stderr)
        return 2
    out = args.out / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_provenance": args.provenance,
        "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "config_version": cfg["version"],
        **result,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    lex = result["lexicon"]
    f1, ci = lex["metrics"]["macro_f1"], lex["ci95"]["macro_f1"]
    print(f"lexicon macro-F1 {f1:.3f} {ci} (n={lex['n']}); {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
