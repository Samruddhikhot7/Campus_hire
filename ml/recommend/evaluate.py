"""Precision at 5 of the recommendation lists, from faculty ratings
(docs/recommendation_ratings_schema.json).

    python -m ml.recommend.evaluate --provenance real
        [--ratings data/annotations/recommendation_ratings.json]      (make recommend-eval)

precision@5 of one rated list = useful items among its top 5 / the number of items rated (at
most 5). Reported: the mean over lists with a percentile bootstrap interval that resamples
résumés (all lists of one résumé together), and the number of lists, résumés and raters. With no
ratings file it says what is needed and exits; it never creates ratings.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

K = 5
DEFAULT_RATINGS = Path("data/annotations/recommendation_ratings.json")
NEEDED = (
    "no recommendation ratings at {path}. Needed: faculty ratings of the top-5 lists shown by "
    "GET /recommendations, in the format of docs/recommendation_ratings_schema.json. Nothing "
    "was created."
)


class RatingsError(ValueError):
    pass


def validate(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("synthetic", "guidelines_version", "lists"):
        if key not in payload:
            raise RatingsError(f"missing {key}")
    lists = payload["lists"]
    if not lists:
        raise RatingsError("no rated lists")
    for n, item in enumerate(lists, start=1):
        for key in ("recommendation_id", "resume_id", "rater_id", "items"):
            if not item.get(key):
                raise RatingsError(f"list {n}: missing {key}")
        ranks = [i["rank"] for i in item["items"]]
        if (
            len(item["items"]) > K
            or len(set(ranks)) != len(ranks)
            or not all(1 <= r <= K for r in ranks)
        ):
            raise RatingsError(f"list {n}: at most {K} items with distinct ranks 1 to {K}")
        if not all(isinstance(i.get("useful"), bool) for i in item["items"]):
            raise RatingsError(f"list {n}: every item needs useful true or false")
    return list(lists)


def precision_at_k(items: Sequence[dict[str, Any]], k: int = K) -> float:
    top = sorted(items, key=lambda i: i["rank"])[:k]
    return sum(bool(i["useful"]) for i in top) / len(top)


def evaluate(lists: Sequence[dict[str, Any]], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    values = np.array([precision_at_k(lst["items"]) for lst in lists])
    resumes = sorted({str(lst["resume_id"]) for lst in lists})
    by_resume = {
        r: [i for i, lst in enumerate(lists) if str(lst["resume_id"]) == r] for r in resumes
    }
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(resumes), len(resumes))
        idx = [i for j in picked for i in by_resume[resumes[j]]]
        draws.append(float(values[idx].mean()))
    return {
        "precision_at_5": float(values.mean()),
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "n_lists": len(lists),
        "n_resumes": len(resumes),
        "n_raters": len({str(lst["rater_id"]) for lst in lists}),
        "bootstrap": {"n": n_boot, "seed": seed, "unit": "résumé"},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precision at 5 from faculty ratings")
    parser.add_argument("--provenance", choices=["real", "synthetic"])
    parser.add_argument("--ratings", type=Path, default=DEFAULT_RATINGS)
    args = parser.parse_args(argv)
    if args.provenance is None:
        print(
            "refused: --provenance real or --provenance synthetic is required (CLAUDE.md rule 1)",
            file=sys.stderr,
        )
        return 2
    if not args.ratings.is_file():
        print(NEEDED.format(path=args.ratings), file=sys.stderr)
        return 2
    payload = json.loads(args.ratings.read_text(encoding="utf-8"))
    if bool(payload.get("synthetic")) != (args.provenance == "synthetic"):
        print(
            "refused: the ratings file's synthetic flag disagrees with --provenance",
            file=sys.stderr,
        )
        return 2
    try:
        result = evaluate(validate(payload))
    except RatingsError as exc:
        print(f"invalid ratings: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"data_provenance": args.provenance, **result}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
