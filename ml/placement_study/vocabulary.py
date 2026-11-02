"""The serving model's vocabulary coverage on its own validation split: the reference the real
data check compares real résumés with (a domain-shift indicator). Offline; stored in the
registry record as metrics.vocabulary_reference, then make placement-study-register.

    python -m ml.placement_study.vocabulary --provenance synthetic \
        --config configs/placement_study.yaml        (make placement-study-vocabulary)

SIMULATION: computed on the synthetic UBS validation split.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vocabulary coverage reference (offline)")
    parser.add_argument("--provenance", choices=["synthetic", "real"])
    parser.add_argument("--config", type=Path, default=Path("configs/placement_study.yaml"))
    args = parser.parse_args(argv)
    if args.provenance != "synthetic":
        print("refused: --provenance synthetic is required (CLAUDE.md rule 1)", file=sys.stderr)
        return 2
    import joblib
    import yaml

    from ml.data import synthetic_ubs
    from ml.placement_study.serve import vocabulary_coverage

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    registry = out_dir / "models" / "registry_serving_choice.json"
    record = json.loads(registry.read_text(encoding="utf-8"))
    artifact = joblib.load(out_dir / record["artifact_uri"])
    _, validation, _, _ = synthetic_ubs.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    values = [
        v
        for v in vocabulary_coverage(artifact, [r["model_text"] for r in validation.records])
        if v is not None
    ]
    record["metrics"]["vocabulary_reference"] = {
        "data_provenance": "synthetic",
        "split": "validation",
        "n": len(values),
        "mean": float(np.mean(values)),
        "p10": float(np.percentile(values, 10)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }
    registry.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(record["metrics"]["vocabulary_reference"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
