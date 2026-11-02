"""ml.placement.train_simulated on a tiny generated FIXTURE dataset (synthetic, tagged so)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ml.datasets import MANIFEST_NAME, DatasetRefusedError, open_dataset
from ml.placement import train_simulated as ts

NUMERIC = ("cgpa", "n_projects", "n_internships")


def _write(root: Path, name: str, records: list[dict], seed: int) -> Path:
    root.mkdir(parents=True)
    data = root / "FIXTURE_records.json"
    data.write_text(json.dumps({"metadata": {"name": "FIXTURE"}, "records": records}))
    manifest = {
        "name": name,
        "synthetic": True,
        "data_file": data.name,
        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "consent_basis": "n/a: FIXTURE",
        "label_definition": f"FIXTURE simulated label, seed {seed}",
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest))
    return root


def _records(n: int, prefix: str, split: str | None, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        cgpa = float(rng.uniform(6, 10))
        y = int(rng.random() < (0.1 + 0.4 * (cgpa > 9)))
        out.append(
            {
                "resume_id": f"{prefix}{i:04d}",
                "split": split or ("validation" if i % 4 == 0 else "train"),
                "y": y,
                "X": {
                    "numeric_raw": {
                        "cgpa": cgpa,
                        "n_projects": int(rng.integers(0, 5)),
                        "n_internships": int(rng.integers(0, 3)),
                    },
                    "categorical": {
                        "branch": str(rng.choice(["CSE", "IT"])),
                        "graduation_year": "2026",
                    },
                    "skills": ["fixture-skill"] if rng.random() < 0.5 else [],
                },
            }
        )
    return out


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    train = _write(tmp_path / "train", "FIXTURE_train", _records(600, "FTR", None, 1), 1)
    test = _write(tmp_path / "test", "FIXTURE_test", _records(300, "FTE", "test", 2), 2)
    return train, test


def test_simulated_dataset_refused_without_opt_in(dirs: tuple[Path, Path]) -> None:
    with pytest.raises(DatasetRefusedError, match="synthetic"):
        open_dataset(dirs[0])
    assert open_dataset(dirs[0], allow_simulated=True).manifest.synthetic is True


def test_run_writes_simulated_outputs(dirs: tuple[Path, Path], tmp_path: Path) -> None:
    metrics = ts.run(dirs[0], dirs[1], tmp_path / "out", seed=7, bootstrap_samples=100)
    out = Path(metrics["output_dir"])
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["SIMULATED"] is True
    assert saved["data_gate"]["status"] == "simulated"
    assert "SIMULATED" in (out / "report.md").read_text()
    assert (out / "model.joblib").exists()
    rows = (out / "test_predictions.csv").read_text().splitlines()
    assert rows[0] == "resume_id,y_simulated,p_selected_model"
    assert len(rows) == 301
    selected = saved["models"][saved["selected_model"]]
    assert selected["within_10_positives_per_predictor"]
    for key in ("pr_auc", "roc_auc", "f1", "brier"):
        m = selected["test"][key]
        assert m["ci_low"] <= m["value"] <= m["ci_high"]
    assert saved["counts"]["test"]["positives"] > 0


def test_overlapping_ids_refused(tmp_path: Path) -> None:
    train = _write(tmp_path / "train", "FIXTURE_train", _records(200, "SAME", None, 1), 1)
    test = _write(tmp_path / "test", "FIXTURE_test", _records(50, "SAME", "test", 2), 2)
    with pytest.raises(ValueError, match="both train and test"):
        ts.load_data(train, test)


def test_threshold_and_metrics() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    t = ts.threshold_max_f1(y, p)
    m = ts.point_metrics(y, p, t)
    assert 0 < t <= 0.8
    assert m["roc_auc"] == pytest.approx(0.75)
    assert set(m) == {"pr_auc", "roc_auc", "f1", "precision", "recall", "brier"}
