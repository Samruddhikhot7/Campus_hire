"""The only entry point through which ml/ code may obtain a dataset.

A dataset is a directory holding the data file and a `dataset.json` manifest:

    {
      "name": "placement_2023_batch",
      "synthetic": false,
      "data_file": "records.parquet",
      "sha256": "<hex digest of data_file>",
      "consent_basis": "<who consented, to what, when>",
      "label_definition": "<what a positive label means>"
    }

`open_dataset` refuses a manifest that is tagged synthetic, that omits the tag, whose
fingerprint does not match, or that lives under tests/fixtures/. Readers of a verified
data file (`load_json`, `load_jsonl`) live here too; tests/test_no_synthetic_in_ml.py forbids
ml/ code from calling raw loaders anywhere else.
"""

import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST_NAME = "dataset.json"
REQUIRED_FIELDS = ("name", "synthetic", "data_file", "sha256", "consent_basis", "label_definition")


class DatasetRefusedError(RuntimeError):
    """Raised when a dataset may not be used for training or evaluation."""


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    synthetic: bool
    data_file: str
    sha256: str
    consent_basis: str
    label_definition: str


@dataclass(frozen=True)
class RegisteredDataset:
    manifest: DatasetManifest
    path: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(dataset_dir: Path) -> DatasetManifest:
    raw = json.loads((dataset_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    missing = [f for f in REQUIRED_FIELDS if f not in raw]
    if missing:
        raise DatasetRefusedError(f"manifest missing fields: {', '.join(missing)}")
    if not isinstance(raw["synthetic"], bool):
        raise DatasetRefusedError("manifest field 'synthetic' must be true or false")
    return DatasetManifest(**{f: raw[f] for f in REQUIRED_FIELDS})


def _is_fixture_path(path: Path) -> bool:
    parts = path.resolve().parts
    return any(a == "tests" and b == "fixtures" for a, b in itertools.pairwise(parts))


def open_dataset(dataset_dir: Path, *, allow_simulated: bool = False) -> RegisteredDataset:
    """Validate a dataset for training or evaluation and return its verified data path.

    `allow_simulated=True` admits a dataset tagged synthetic. It exists only for the
    simulation exception recorded in CLAUDE.md rule 1: the caller must label every output as
    simulated (the manifest's `synthetic` stays true and travels with the dataset).
    """
    dataset_dir = Path(dataset_dir)
    if _is_fixture_path(dataset_dir):
        raise DatasetRefusedError("datasets under tests/fixtures/ are never used by ml/")
    manifest = load_manifest(dataset_dir)
    if manifest.synthetic and not allow_simulated:
        raise DatasetRefusedError(f"dataset {manifest.name!r} is tagged synthetic")
    path = dataset_dir / manifest.data_file
    if not path.resolve().is_relative_to(dataset_dir.resolve()):
        raise DatasetRefusedError("data_file must be inside the dataset directory")
    actual = sha256_file(path)
    if actual != manifest.sha256.lower():
        raise DatasetRefusedError(f"dataset {manifest.name!r} fingerprint mismatch")
    return RegisteredDataset(manifest=manifest, path=path)


def load_json(dataset: RegisteredDataset) -> Any:
    """Read a verified JSON data file."""
    return json.loads(dataset.path.read_text(encoding="utf-8"))


def load_jsonl(dataset: RegisteredDataset) -> list[Any]:
    """Read a verified JSON Lines data file (one JSON value per non-empty line)."""
    lines = dataset.path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def manifest_extras(dataset: RegisteredDataset) -> dict[str, Any]:
    """Fields of a verified dataset's manifest beyond the required ones (e.g. role lists)."""
    raw = json.loads((dataset.path.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if k not in REQUIRED_FIELDS}
