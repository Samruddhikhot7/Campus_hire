"""Loader for the SIMULATED UBS résumé dataset (provenance "synthetic", CLAUDE.md rule 1).

    train, validation, test, info = load(provenance="synthetic")

Files (registered datasets, opened through ml.datasets.open_dataset(allow_simulated=True)):
  data/datasets/ubs_simulation_train/  the 20,000-record file + split_manifest.json
  data/datasets/ubs_simulation_test/   the 4,000-record file
The data file names come from each dataset.json. The split comes ONLY from split_manifest.json,
used exactly as given: every id must appear in it exactly once, its split must agree with the
record's own split field, and the counts and positives must match the manifest's metadata.
Nothing is re-split. This module never opens label_generation_audit.json or source_trace.json
(FORBIDDEN_FILES; a test enforces it).

Each split is returned as a Frame: ids, records, y. A record holds
  model_text  the résumé text with name, e-mail, phone, college and school names, city and
              state masked. The education lines stay (with their marks).
  numeric     résumé-stated academics (cgpa, tenth_percentage, twelfth_percentage,
              entrance_percentile, has_entrance_exam) and counts (skills by category, projects,
              project technologies, internships, internship months, certifications,
              achievements, coding profiles, positions, coursework), max problems solved, max
              rating and has_coding_rating.
  categorical branch, graduation_year (résumé-stated)
  skills      the résumé's skill names (the skill vocabulary is fitted on train in the Pipeline)
The record's academic values are the résumé's own stated values, as stated on the résumé
(unverified); no other academic source exists. Name, e-mail, phone, college, school and city are
never features. There is no job posting, so no similarity features (not evaluated here).
"""

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ml.data.masking import _HEADINGS_RE, mask_model_text
from ml.datasets import DatasetRefusedError, RegisteredDataset, load_json, open_dataset

PROVENANCE = "synthetic"
BANNER = "SIMULATION: synthetic data, labels are simulated, not real placements"
TRAIN_DIR = Path("data/datasets/ubs_simulation_train")
TEST_DIR = Path("data/datasets/ubs_simulation_test")
MANIFEST_NAME = "split_manifest.json"
FORBIDDEN_FILES = frozenset({"label_generation_audit.json", "source_trace.json"})
SPLITS = ("train", "validation", "test")

ACADEMIC_NUMERIC = (
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "entrance_percentile",
    "has_entrance_exam",
)
ACADEMIC_CATEGORICAL = ("branch", "graduation_year")
COUNT_NUMERIC = (
    "n_skills_technical",
    "n_programming_languages",
    "n_frameworks_libraries",
    "n_databases",
    "n_tools_platforms",
    "n_technical_concepts",
    "n_soft_skills",
    "n_projects",
    "n_project_technologies",
    "n_internships",
    "internship_months_total",
    "n_certifications",
    "n_achievements",
    "n_coding_profiles",
    "n_positions_of_responsibility",
    "n_coursework",
    "max_problems_solved",
    "max_rating",
    "has_coding_rating",
)
NUMERIC = ACADEMIC_NUMERIC + COUNT_NUMERIC
CATEGORICAL = ACADEMIC_CATEGORICAL


class ManifestError(DatasetRefusedError):
    """The split manifest is missing, incomplete or disagrees with the data."""


@dataclass
class Frame:
    split: str
    ids: list[str]
    records: list[dict[str, Any]]
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)


@dataclass
class LoadInfo:
    provenance: str
    datasets: dict[str, dict[str, str]]
    manifest_sha256: str
    counts: dict[str, int]
    positives: dict[str, int]
    notes: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- scenarios


_ACADEMIC_VALUE_RE = re.compile(
    r"(?:\b(?:c\.?g\.?p\.?a|s\.?g\.?p\.?a|gpa|cpi|percentage|percent|aggregate|marks|score)\b"
    r"\s*[:\-–]?\s*\d{1,3}(?:\.\d{1,2})?(?:\s*/\s*(?:10|4)(?:\.0+)?)?\s*%?)"
    r"|(?:\d{1,3}(?:\.\d{1,2})?\s*%)"
    r"|(?:\b(?:mht[\s-]?cet|jee(?:\s+main|\s+advanced)?|cet|gate)\b[^.\n,;|]{0,30}?"
    r"\d{1,3}(?:\.\d{1,4})?\s*percentile)"
    r"|(?:\d{1,3}(?:\.\d{1,4})?\s*percentile[^.\n,;|]{0,30})",
    re.IGNORECASE,
)


def strip_academic_text(text: str) -> str:
    """The résumé without academic lines: the Education section and every stated mark,
    percentage or entrance percentile are removed."""
    out: list[str] = []
    in_education = False
    for line in text.splitlines():
        if _HEADINGS_RE.match(line):
            in_education = bool(re.match(r"^\s*(education|academic)", line, re.IGNORECASE))
            if in_education:
                continue
        if in_education:
            continue
        out.append(_ACADEMIC_VALUE_RE.sub("", line))
    return "\n".join(out)


def strip_academics(record: dict[str, Any]) -> dict[str, Any]:
    """Scenario (b): every academic field removed from the features and from model_text."""
    numeric = dict(record["numeric"])
    for name in ACADEMIC_NUMERIC:
        numeric[name] = None
    categorical = dict.fromkeys(ACADEMIC_CATEGORICAL)
    return {
        **record,
        "numeric": numeric,
        "categorical": {**record["categorical"], **categorical},
        "model_text": strip_academic_text(record["model_text"]),
        "academics_stated": False,
    }


def stress(frame: Frame, rate: float, seed: int) -> tuple[Frame, list[str]]:
    """Scenario (c): a seeded share of the résumés have their academic fields blanked."""
    rng = random.Random(seed)  # noqa: S311 - a reproducible experiment, not security
    chosen = set(rng.sample(range(len(frame)), round(rate * len(frame))))
    records = [strip_academics(r) if i in chosen else r for i, r in enumerate(frame.records)]
    return replace(frame, records=records), sorted(frame.ids[i] for i in chosen)


def without_academics(frame: Frame) -> Frame:
    return replace(frame, records=[strip_academics(r) for r in frame.records])


# ----------------------------------------------------------------------------- loading


def _records(dataset: RegisteredDataset) -> list[dict[str, Any]]:
    payload = load_json(dataset)
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise DatasetRefusedError(f"{dataset.manifest.name}: expected a list of records")
    return records


def to_record(raw: dict[str, Any]) -> dict[str, Any]:
    x = raw["X"]
    numeric_raw = x.get("numeric_raw") or {}
    numeric = {name: numeric_raw.get(name) for name in NUMERIC}
    categorical = {name: (x.get("categorical") or {}).get(name) for name in CATEGORICAL}
    return {
        "model_text": mask_model_text(str(x.get("text_original") or "")),
        "numeric": numeric,
        "categorical": categorical,
        "skills": [str(s) for s in x.get("skills") or []],
        "academics_stated": any(
            numeric.get(n) is not None for n in ("cgpa", "tenth_percentage", "twelfth_percentage")
        ),
    }


def read_manifest(path: Path) -> tuple[dict[str, str], dict[str, Any], str]:
    if path.name in FORBIDDEN_FILES:
        raise ManifestError(f"{path.name} is never opened")
    if not path.is_file():
        raise ManifestError(f"split manifest not found: {path}")
    raw = path.read_bytes()
    payload = json.loads(raw)
    split = payload.get("split")
    if not isinstance(split, dict) or not split:
        raise ManifestError("split_manifest.json has no 'split' mapping")
    bad = {v for v in split.values() if v not in SPLITS}
    if bad:
        raise ManifestError(f"unknown split names in the manifest: {sorted(bad)}")
    import hashlib

    return split, payload.get("metadata") or {}, hashlib.sha256(raw).hexdigest()


def load(
    *,
    provenance: str,
    train_dir: Path = TRAIN_DIR,
    test_dir: Path = TEST_DIR,
) -> tuple[Frame, Frame, Frame, LoadInfo]:
    if provenance != PROVENANCE:
        raise DatasetRefusedError(f"this loader serves provenance 'synthetic', not {provenance!r}")
    datasets = [
        open_dataset(train_dir, allow_simulated=True),
        open_dataset(test_dir, allow_simulated=True),
    ]
    for dataset in datasets:
        if not dataset.manifest.synthetic:
            raise DatasetRefusedError(f"{dataset.manifest.name} is not tagged synthetic")
        if dataset.path.name in FORBIDDEN_FILES:
            raise DatasetRefusedError(f"{dataset.path.name} is never opened")
    split, meta, manifest_sha = read_manifest(train_dir / MANIFEST_NAME)
    raw = _records(datasets[0]) + _records(datasets[1])
    ids = [str(r["resume_id"]) for r in raw]
    if len(set(ids)) != len(ids):
        raise ManifestError("a resume_id occurs twice in the data")
    missing = sorted(set(ids) - set(split))
    extra = sorted(set(split) - set(ids))
    if missing or extra:
        raise ManifestError(
            f"manifest and data differ: {len(missing)} ids missing from the "
            f"manifest, {len(extra)} manifest ids not in the data"
        )
    for r in raw:
        own = r.get("split")
        if own is not None and own != split[str(r["resume_id"])]:
            raise ManifestError(
                f"{r['resume_id']}: record says {own}, manifest says {split[str(r['resume_id'])]}"
            )
    frames = {}
    for name in SPLITS:
        chosen = [r for r in raw if split[str(r["resume_id"])] == name]
        frames[name] = Frame(
            name,
            [str(r["resume_id"]) for r in chosen],
            [to_record(r) for r in chosen],
            np.array([int(r["y"]) for r in chosen]),
        )
    counts = {n: len(f) for n, f in frames.items()}
    positives = {n: int(f.y.sum()) for n, f in frames.items()}
    for key, observed in (("counts", counts), ("positives", positives)):
        expected = meta.get(key)
        if expected and {k: int(v) for k, v in expected.items()} != observed:
            raise ManifestError(f"manifest metadata {key} {expected} != data {observed}")
    info = LoadInfo(
        provenance=PROVENANCE,
        datasets={
            d.manifest.name: {"sha256": d.manifest.sha256, "file": d.path.name} for d in datasets
        },
        manifest_sha256=manifest_sha,
        counts=counts,
        positives=positives,
    )
    return frames["train"], frames["validation"], frames["test"], info


def skill_document_frequency(frame: Frame) -> Counter[str]:
    return Counter(s.casefold() for r in frame.records for s in set(r["skills"]))
