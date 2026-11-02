"""Register an annotation export as a dataset under data/datasets/.

    python -m ml.role_study.register role_labels --out data/datasets/role_labels \
        --consent-from data/datasets/college_2026_curated < bundle.json
    python -m ml.role_study.register fit_ratings --out data/datasets/fit_ratings \
        --consent-from data/datasets/college_2026_curated < ratings.json

The bundle comes from `python -m app.services.annotations export-roles|export-ratings` (masked
text and pseudonymous ids only). The manifest is synthetic: false, with the SHA-256 of the data
file, the consent basis (copied from the source dataset's manifest, or given), and the label
definition. For role labels it also carries the role list and the annotator agreement, which
the study report quotes.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.curation.college_import import write_manifest
from ml.datasets import DatasetRefusedError, open_dataset

ROLE_LABEL_DEFINITION = (
    "Each résumé was labelled independently by two or more annotators (faculty or placement "
    "cell) with every role family it suits, and one primary role. A role is positive when a "
    "strict majority of the résumé's annotators chose it (two annotators: both); primary_role "
    "is the majority choice, null on a tie. Suitability judged from the masked résumé text only."
)
FIT_RATING_DEFINITION = (
    "Fit of a résumé to a real posting version on 1-5 (anchors in the data file), rated "
    "independently by faculty or placement-cell raters without seeing any system score."
)


def register(kind: str, bundle: dict[str, Any], out: Path, consent_basis: str) -> Path:
    if not consent_basis.strip():
        raise DatasetRefusedError("a consent basis is required")
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    if kind == "role_labels":
        data_file = "records.jsonl"
        with (out / data_file).open("w", encoding="utf-8") as fh:
            for record in bundle["records"]:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        extras = {
            "roles": bundle["roles"],
            "guidelines_version": bundle["guidelines_version"],
            "agreement": bundle["agreement"],
            "consensus_rule": bundle["consensus_rule"],
            "n_records": len(bundle["records"]),
        }
        definition = ROLE_LABEL_DEFINITION
    elif kind == "fit_ratings":
        if bundle.get("synthetic") is not False:
            raise DatasetRefusedError("fit ratings must state synthetic: false")
        data_file = "ratings.json"
        (out / data_file).write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
        extras = {"n_ratings": len(bundle["ratings"])}
        definition = FIT_RATING_DEFINITION
    else:
        raise ValueError(kind)
    (out / data_file).chmod(0o600)
    write_manifest(
        out,
        data_file,
        name=out.name,
        consent_basis=consent_basis,
        label_definition=definition,
        exported_at=bundle.get("exported_at", now),
        registered_at=now,
        **extras,
    )
    open_dataset(out)  # verify what was written
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["role_labels", "fit_ratings"])
    parser.add_argument("--out", type=Path, required=True)
    consent = parser.add_mutually_exclusive_group(required=True)
    consent.add_argument("--consent-basis")
    consent.add_argument("--consent-from", type=Path, help="copy from this dataset's manifest")
    args = parser.parse_args(argv)
    basis = args.consent_basis or open_dataset(args.consent_from).manifest.consent_basis
    path = register(args.kind, json.load(sys.stdin), args.out, basis)
    print(f"registered {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
