"""Register the applications export as data/datasets/placement_applications.

    python -m ml.placement.register --out data/datasets/placement_applications \
        --consent-from data/datasets/college_2026_curated < bundle.json

The bundle comes from `python -m app.services.placement_dataset export`.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.curation.college_import import write_manifest
from ml.datasets import DatasetRefusedError, open_dataset

LABEL_DEFINITION = (
    "label = 1: the application's outcome is 'selected' in the placement office's verified "
    "records; label = 0: 'rejected'. Withdrawn and unknown outcomes are excluded. One row per "
    "student and posting version; features come from the résumé snapshot dated before the drive, "
    "including its academic values as stated on the résumé (unverified)."
)


def register(bundle: dict[str, Any], out: Path, consent_basis: str) -> Path:
    if not consent_basis.strip():
        raise DatasetRefusedError("a consent basis is required")
    if bundle.get("kind") != "placement_applications":
        raise DatasetRefusedError("not a placement_applications bundle")
    out.mkdir(parents=True, exist_ok=True)
    data_file = "records.jsonl"
    with (out / data_file).open("w", encoding="utf-8") as fh:
        for row in bundle["rows"]:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    (out / data_file).chmod(0o600)
    write_manifest(
        out,
        data_file,
        name=out.name,
        consent_basis=consent_basis,
        label_definition=LABEL_DEFINITION,
        companies=bundle["companies"],
        counts=bundle["counts"],
        excluded=bundle["excluded"],
        exported_at=bundle["exported_at"],
        registered_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    open_dataset(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    consent = parser.add_mutually_exclusive_group(required=True)
    consent.add_argument("--consent-basis")
    consent.add_argument("--consent-from", type=Path)
    args = parser.parse_args(argv)
    basis = args.consent_basis or open_dataset(args.consent_from).manifest.consent_basis
    print(f"registered {register(json.load(sys.stdin), args.out, basis)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
