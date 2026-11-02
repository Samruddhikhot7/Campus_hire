"""Validate the similarity signals against human fit ratings: `make similarity-validate`.

    python -m ml.similarity.validate [--ratings DIR] [--scores FILE] [--out DIR]

Inputs
  --ratings  a registered dataset (ml/datasets.py) whose data file follows
             docs/ratings_schema.json: 1-5 fit ratings of résumé-posting pairs by several raters
  --scores   JSON Lines exported from similarity_results (`make similarity-export`): one line per
             pair with resume_id, posting_id, coverage, lexical, semantic, combined, model_version

Report (<out>/<timestamp>/report.json)
  * Krippendorff's alpha (ordinal) over pairs with at least two ratings; the architecture asks
    for alpha >= 0.6 before ratings are trusted.
  * Consensus = mean rating of a pair. For each signal and the combined score: Spearman and
    Kendall correlation with the consensus, and NDCG@10 per posting (mean over postings).
  * 95% percentile bootstrap intervals, resampling résumés (BOOTSTRAP_SAMPLES, fixed seed).
  * Weights fitted by non-negative least squares (scipy.optimize.nnls) of the consensus, scaled
    to [0, 1], on the three signals, then normalised to sum to 1, only when enough ratings exist
    (MIN_PAIRS_FOR_FIT pairs with MIN_RATERS raters each, alpha >= MIN_ALPHA, every signal
    present). Their out-of-fold Spearman (GroupKFold by résumé) is reported next to the equal
    average. Fitted weights are written to <out>/<timestamp>/weights.json with validated true;
    point SIMILARITY_WEIGHTS_FILE at it to use them. Otherwise the equal weights stay.

Without a ratings dataset the harness prints what is needed and exits with status 2.
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupKFold

from ml.datasets import DatasetRefusedError, load_json, open_dataset
from ml.role_study import agreement
from ml.similarity.combine import SIGNALS

SEED = 20261031
BOOTSTRAP_SAMPLES = 2000
MIN_RATERS = 3
MIN_ALPHA = 0.6
MIN_PAIRS_FOR_FIT = 100
FIT_FOLDS = 5
NDCG_K = 10
SCALE_MIN, SCALE_MAX = 1, 5
SCORE_KEYS = (*SIGNALS, "combined")

NEEDED = f"""No fit ratings found. To validate the similarity weights:

  1. Choose real postings (from the placement office) and a sample of consented résumés, and
     compute matches for every pair (POST /api/v1/matches, or the admin shortlist).
  2. Export the scores:          make similarity-export
  3. Have at least {MIN_RATERS} raters (faculty or placement cell) rate each pair 1-5 without
     seeing any system score. Record them as docs/ratings_schema.json describes.
  4. Register the file as data/datasets/fit_ratings/ with a dataset.json manifest
     (synthetic false, sha256, consent basis, label definition).
  5. Run:                        make similarity-validate

Weights are fitted only with at least {MIN_PAIRS_FOR_FIT} pairs rated by {MIN_RATERS}+ raters and
Krippendorff's alpha >= {MIN_ALPHA}. Until then every match uses the equal average, flagged
"unvalidated".
"""


# ------------------------------------------------------------------ agreement


def krippendorff_alpha(units: list[list[float]], metric: str = "ordinal") -> float | None:
    """Krippendorff's alpha; see ml/role_study/agreement.py (shared with the annotation tool)."""
    return agreement.krippendorff_alpha(units, metric)


# ------------------------------------------------------------------ metrics


def _rank_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    usable = [r for r in rows if r.get(key) is not None]
    if len(usable) < 3 or len({r["consensus"] for r in usable}) < 2:
        return {"spearman": None, "kendall": None, "ndcg_at_10": None}
    y = np.array([r["consensus"] for r in usable])
    s = np.array([r[key] for r in usable], dtype=float)
    by_posting: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in usable:
        by_posting[r["posting_id"]].append(r)
    ndcgs = [
        ndcg_score(
            [[r["consensus"] - SCALE_MIN for r in group]],
            [[r[key] for r in group]],
            k=NDCG_K,
        )
        for group in by_posting.values()
        if len(group) >= 2
    ]
    return {
        "spearman": float(spearmanr(y, s).statistic) if np.ptp(s) > 0 else None,
        "kendall": float(kendalltau(y, s).statistic) if np.ptp(s) > 0 else None,
        "ndcg_at_10": float(np.mean(ndcgs)) if ndcgs else None,
    }


def bootstrap(
    rows: list[dict[str, Any]], key: str, samples: int, seed: int
) -> dict[str, dict[str, float | None]]:
    point = _rank_metrics(rows, key)
    by_resume: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_resume[r["resume_id"]].append(r)
    resumes = sorted(by_resume)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        picked = rng.choice(len(resumes), len(resumes), replace=True)
        sample = [row for i in picked for row in by_resume[resumes[i]]]
        for metric, value in _rank_metrics(sample, key).items():
            if value is not None and not np.isnan(value):
                draws[metric].append(value)
    return {
        metric: {
            "value": point[metric],
            "ci_low": float(np.percentile(draws[metric], 2.5)) if draws[metric] else None,
            "ci_high": float(np.percentile(draws[metric], 97.5)) if draws[metric] else None,
        }
        for metric in point
    }


# ------------------------------------------------------------------ weights


def fit_weights(x: np.ndarray, y: np.ndarray) -> dict[str, float] | None:
    coef, _ = nnls(x, y)
    if coef.sum() <= 0:
        return None
    return {s: float(c / coef.sum()) for s, c in zip(SIGNALS, coef, strict=True)}


def out_of_fold(rows: list[dict[str, Any]], seed: int) -> dict[str, float | None]:
    x = np.array([[r[s] for s in SIGNALS] for r in rows], dtype=float)
    y = (np.array([r["consensus"] for r in rows]) - SCALE_MIN) / (SCALE_MAX - SCALE_MIN)
    groups = [r["resume_id"] for r in rows]
    folds = GroupKFold(n_splits=min(FIT_FOLDS, len(set(groups))), shuffle=True, random_state=seed)
    fitted = np.zeros(len(rows))
    for train, test in folds.split(x, y, groups):
        w = fit_weights(x[train], y[train]) or {s: 1 / len(SIGNALS) for s in SIGNALS}
        fitted[test] = x[test] @ np.array([w[s] for s in SIGNALS])
    equal = x.mean(axis=1)
    return {
        "spearman_fitted_oof": float(spearmanr(y, fitted).statistic),
        "spearman_equal": float(spearmanr(y, equal).statistic),
    }


# ------------------------------------------------------------------ run


def _load_ratings(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset = open_dataset(path)  # refuses synthetic ratings
    payload = load_json(dataset)
    if not isinstance(payload, dict) or payload.get("synthetic") is not False:
        raise DatasetRefusedError("ratings file must state synthetic: false")
    ratings = payload.get("ratings") or []
    for r in ratings:
        if not (isinstance(r.get("rating"), int) and SCALE_MIN <= r["rating"] <= SCALE_MAX):
            raise DatasetRefusedError(f"rating out of range for {r.get('resume_id')}")
    return ratings, {"name": dataset.manifest.name, "sha256": dataset.manifest.sha256}


def _load_scores(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[(str(row["resume_id"]), str(row["posting_id"]))] = row
    return out


def validate(
    ratings_dir: Path,
    scores_file: Path,
    out_root: Path,
    seed: int = SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    ratings, ratings_ds = _load_ratings(ratings_dir)
    scores = _load_scores(scores_file)
    by_pair: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in ratings:
        by_pair[(str(r["resume_id"]), str(r["posting_id"]))].append(r["rating"])
    alpha = krippendorff_alpha([[float(v) for v in vals] for vals in by_pair.values()])
    rows: list[dict[str, Any]] = []
    unscored = 0
    for (resume_id, posting_id), vals in sorted(by_pair.items()):
        score = scores.get((resume_id, posting_id))
        if score is None:
            unscored += 1
            continue
        rows.append(
            {
                "resume_id": resume_id,
                "posting_id": posting_id,
                "n_raters": len(vals),
                "consensus": float(np.mean(vals)),
                **{k: score.get(k) for k in SCORE_KEYS},
            }
        )
    enough = [
        r for r in rows if r["n_raters"] >= MIN_RATERS and all(r[s] is not None for s in SIGNALS)
    ]
    can_fit = len(enough) >= MIN_PAIRS_FOR_FIT and alpha is not None and alpha >= MIN_ALPHA
    weights = None
    oof = None
    if can_fit:
        x = np.array([[r[s] for s in SIGNALS] for r in enough], dtype=float)
        y = (np.array([r["consensus"] for r in enough]) - SCALE_MIN) / (SCALE_MAX - SCALE_MIN)
        weights = fit_weights(x, y)
        oof = out_of_fold(enough, seed)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = out_root / stamp
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "created_utc": stamp,
        "ratings_dataset": ratings_ds,
        "scores_file": str(scores_file),
        "model_versions": sorted({str(s.get("model_version")) for s in scores.values()}),
        "seed": seed,
        "bootstrap_samples": samples,
        "n_ratings": len(ratings),
        "n_pairs_rated": len(by_pair),
        "n_pairs_scored": len(rows),
        "n_pairs_without_scores": unscored,
        "n_pairs_with_min_raters": len(enough),
        "krippendorff_alpha_ordinal": alpha,
        "agreement_sufficient": bool(alpha is not None and alpha >= MIN_ALPHA),
        "metrics": {k: bootstrap(rows, k, samples, seed) for k in SCORE_KEYS},
        "weights_fit": {
            "performed": weights is not None,
            "criteria": {
                "min_pairs": MIN_PAIRS_FOR_FIT,
                "min_raters": MIN_RATERS,
                "min_alpha": MIN_ALPHA,
            },
            "weights": weights,
            "out_of_fold": oof,
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if weights is not None:
        (out / "weights.json").write_text(
            json.dumps(
                {"weights": weights, "validated": True, "report": str(out / "report.json")},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    report["output_dir"] = str(out)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ratings", type=Path, default=Path("data/datasets/fit_ratings"))
    parser.add_argument("--scores", type=Path, default=Path("data/results/similarity_scores.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/results/similarity_validation"))
    args = parser.parse_args(argv)
    if not (args.ratings / "dataset.json").is_file():
        print(NEEDED)
        return 2
    if not args.scores.is_file():
        print(f"No scores at {args.scores}. Run `make similarity-export` first.\n\n{NEEDED}")
        return 2
    try:
        report = validate(args.ratings, args.scores, args.out)
    except DatasetRefusedError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "n_pairs_scored",
                    "krippendorff_alpha_ordinal",
                    "weights_fit",
                    "output_dir",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
