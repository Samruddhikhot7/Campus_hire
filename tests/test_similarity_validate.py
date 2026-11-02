"""ml.similarity.validate on generated FIXTURE ratings (tests the harness, not the signals)."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from ml.datasets import MANIFEST_NAME
from ml.similarity import validate as v


def _pairwise_alpha_interval(units: list[list[float]]) -> float:
    """Independent definition: 1 - D_o / D_e over pairable values, squared difference."""
    pairable = [u for u in units if len(u) >= 2]
    values = [x for u in pairable for x in u]
    n = len(values)
    d_o = (
        sum(
            sum((a - b) ** 2 for a, b in itertools.permutations(u, 2)) / (len(u) - 1)
            for u in pairable
        )
        / n
    )
    d_e = sum((a - b) ** 2 for a, b in itertools.permutations(values, 2)) / (n * (n - 1))
    return 1 - d_o / d_e


def test_alpha_matches_pairwise_definition() -> None:
    units: list[list[float]] = [[1, 2, 2], [3, 3], [4, 5, 4], [2, 1], [5, 5, 5], [3]]
    assert v.krippendorff_alpha(units, "interval") == pytest.approx(_pairwise_alpha_interval(units))


def test_alpha_limits() -> None:
    assert v.krippendorff_alpha([[1.0, 1.0], [3.0, 3.0, 3.0], [5.0, 5.0]]) == pytest.approx(1.0)
    disagreement = v.krippendorff_alpha([[1.0, 5.0], [5.0, 1.0], [1.0, 5.0]])
    assert disagreement is not None
    assert disagreement < 0
    assert v.krippendorff_alpha([[2]]) is None


def _write_ratings(root: Path, ratings: list[dict]) -> Path:
    root.mkdir(parents=True)
    data = root / "FIXTURE_ratings.json"
    data.write_text(
        json.dumps(
            {
                "synthetic": False,
                "scale": {"min": 1, "max": 5, "labels": {}},
                "guidelines_version": "FIXTURE",
                "ratings": ratings,
            }
        )
    )
    (root / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "name": "FIXTURE_ratings",
                "synthetic": False,
                "data_file": data.name,
                "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                "consent_basis": "n/a: FIXTURE harness test",
                "label_definition": "FIXTURE",
            }
        )
    )
    return root


def _fixture(tmp_path: Path, n_resumes: int, n_postings: int, raters: int) -> tuple[Path, Path]:
    rng = np.random.default_rng(3)
    true_w = np.array([0.6, 0.1, 0.3])
    ratings, scores = [], []
    for r, p in itertools.product(range(n_resumes), range(n_postings)):
        x = rng.uniform(0, 1, 3)
        consensus = 1 + 4 * float(x @ true_w)
        rid, pid = f"FIXR{r:03d}", f"FIXP{p}"
        scores.append(
            {
                "resume_id": rid,
                "posting_id": pid,
                "coverage": x[0],
                "lexical": x[1],
                "semantic": x[2],
                "combined": float(x.mean()),
                "model_version": "fx",
            }
        )
        for k in range(raters):
            rating = int(np.clip(round(consensus + rng.normal(0, 0.3)), 1, 5))
            ratings.append(
                {"resume_id": rid, "posting_id": pid, "rater_id": f"R{k}", "rating": rating}
            )
    score_file = tmp_path / "FIXTURE_scores.jsonl"
    score_file.write_text("\n".join(json.dumps(s) for s in scores))
    return _write_ratings(tmp_path / "ratings", ratings), score_file


def test_without_ratings_prints_what_is_needed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert v.main(["--ratings", str(tmp_path / "none"), "--out", str(tmp_path / "o")]) == 2
    assert "No fit ratings found" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_report_without_fit_when_too_few_pairs(tmp_path: Path) -> None:
    ratings, scores = _fixture(tmp_path, n_resumes=10, n_postings=2, raters=3)
    report = v.validate(ratings, scores, tmp_path / "out", samples=50)
    assert report["n_pairs_scored"] == 20
    assert report["weights_fit"]["performed"] is False
    assert not (Path(report["output_dir"]) / "weights.json").exists()
    spearman = report["metrics"]["coverage"]["spearman"]
    assert spearman["ci_low"] <= spearman["value"] <= spearman["ci_high"]
    assert report["metrics"]["coverage"]["ndcg_at_10"]["value"] is not None


def test_fit_recovers_weights_when_enough_ratings(tmp_path: Path) -> None:
    ratings, scores = _fixture(tmp_path, n_resumes=60, n_postings=3, raters=3)
    report = v.validate(ratings, scores, tmp_path / "out", samples=50)
    assert report["krippendorff_alpha_ordinal"] >= 0.6
    fit = report["weights_fit"]
    assert fit["performed"] is True
    assert sum(fit["weights"].values()) == pytest.approx(1.0)
    assert fit["weights"]["coverage"] == pytest.approx(0.6, abs=0.1)
    assert fit["out_of_fold"]["spearman_fitted_oof"] > fit["out_of_fold"]["spearman_equal"]
    saved = json.loads((Path(report["output_dir"]) / "weights.json").read_text())
    assert saved["validated"] is True


def test_synthetic_ratings_refused(tmp_path: Path) -> None:
    ratings, scores = _fixture(tmp_path, n_resumes=4, n_postings=1, raters=2)
    manifest = json.loads((ratings / MANIFEST_NAME).read_text())
    manifest["synthetic"] = True
    (ratings / MANIFEST_NAME).write_text(json.dumps(manifest))
    assert (
        v.main(["--ratings", str(ratings), "--scores", str(scores), "--out", str(tmp_path / "o")])
        == 2
    )
