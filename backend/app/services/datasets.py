"""Register datasets in the `datasets` table from their manifests (dataset.json on stdin).

    python -m app.services.datasets register --task placement_selection < dataset.json

`make datasets-register` registers the simulated UBS datasets (provenance synthetic). The
manifest must state provenance, the label definition, n_records, the SHA-256 fingerprint and
the consent basis; registration is idempotent by name.
"""

import argparse
import json
import sys
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Dataset
from app.db.session import get_sessionmaker

REQUIRED = ("name", "provenance", "label_definition", "sha256", "consent_basis")


class RegistrationError(ValueError):
    pass


def register(db: Session, manifest: dict[str, Any], task: str) -> Dataset:
    missing = [k for k in REQUIRED if not manifest.get(k)]
    if missing:
        raise RegistrationError(f"manifest lacks {', '.join(missing)}")
    provenance = manifest["provenance"]
    if provenance not in ("real", "synthetic"):
        raise RegistrationError("provenance must be 'real' or 'synthetic'")
    if (provenance == "synthetic") != bool(manifest.get("synthetic", provenance == "synthetic")):
        raise RegistrationError("the manifest's synthetic flag and provenance disagree")
    row = db.scalar(select(Dataset).where(Dataset.name == manifest["name"]))
    if row is None:
        row = Dataset(id=uuid.uuid4(), name=manifest["name"])
        db.add(row)
    row.provenance = provenance
    row.task = task
    row.label_definition = manifest["label_definition"]
    row.n_rows = int(manifest.get("n_records") or manifest.get("n_rows") or 0)
    row.fingerprint = manifest["sha256"]
    row.consent_basis = manifest["consent_basis"]
    row.details = {k: v for k, v in manifest.items() if k not in REQUIRED}
    db.commit()
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register a dataset manifest (stdin)")
    parser.add_argument("command", choices=["register"])
    parser.add_argument("--task", required=True)
    args = parser.parse_args(argv)
    try:
        with get_sessionmaker()() as session:
            row = register(session, json.load(sys.stdin), args.task)
            print({"name": row.name, "provenance": row.provenance, "n_rows": row.n_rows})
    except RegistrationError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
