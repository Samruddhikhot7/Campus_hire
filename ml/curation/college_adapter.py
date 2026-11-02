"""Loader adapter for the curated real college dataset (data/datasets/college_2026_curated).

The curated files differ from what the app's code paths expect, so this adapter translates
them; it only reads, and never modifies the files.

  * Manifest: dataset.json states "synthetic": false and no "provenance". registration()
    gives the registry manifest (provenance "real", n_records counted) for
    app/services/datasets.py.
  * Records: records.jsonl rows (resume_id, text_masked, cgpa_self_reported, branch,
    field_of_study, end_year, projects, skills, n_internships, ...) become the inputs of
    ml/placement_study/real_record.build: masked text, profile items in the parser's stored
    shape, and (canonical skill, category) pairs. Academic values are the ones the résumé
    states (cgpa_self_reported, end_year); nothing comes from any other source.

Standard library only (the realcheck worker runs it).
"""

import hashlib
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

from ml.parsing.pii import build_masker
from ml.skills.taxonomy import Taxonomy, normalise


class AdapterError(ValueError):
    pass


def manifest(dataset_dir: Path) -> dict[str, Any]:
    path = dataset_dir / "dataset.json"
    if not path.is_file():
        raise AdapterError(f"{path} is missing")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def data_path(dataset_dir: Path, meta: dict[str, Any]) -> Path:
    path = (dataset_dir / str(meta.get("data_file") or "records.jsonl")).resolve()
    if not path.is_relative_to(dataset_dir.resolve()) or not path.is_file():
        raise AdapterError("the manifest's data_file is not a file in the dataset folder")
    return path


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registration(dataset_dir: Path) -> dict[str, Any]:
    """The registry manifest for app/services/datasets.py, derived without changing a file."""
    meta = manifest(dataset_dir)
    if meta.get("synthetic") is not False:
        raise AdapterError("the manifest does not state synthetic: false")
    path = data_path(dataset_dir, meta)
    n = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {**meta, "provenance": "real", "n_records": n}


def records(dataset_dir: Path) -> Iterator[dict[str, Any]]:
    path = data_path(dataset_dir, manifest(dataset_dir))
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def _field(value: Any) -> dict[str, Any]:
    return {"value": value}


def _number(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _count(value: Any) -> int:
    n = _number(value)
    return int(n) if n is not None and n > 0 else 0


def skill_lookup(taxonomy: Taxonomy) -> dict[str, tuple[str, str]]:
    """normalised name or alias -> (canonical name, category)."""
    out: dict[str, tuple[str, str]] = {}
    for s in taxonomy.skills:
        for name in s.names():
            out.setdefault(normalise(name), (s.canonical_name, s.category))
    return out


def to_inputs(
    row: dict[str, Any], lookup: dict[str, tuple[str, str]]
) -> tuple[str, list[dict[str, Any]], list[tuple[str, str]], bool]:
    """(masked text, profile items, skill pairs, parse_ok) for one record. The text is masked
    again here (name and its handles, e-mail, phone), whatever the curation step did;
    real_record.build then masks institutions, city and state."""
    raw = str(row.get("text_masked") or "")
    masker, _ = build_masker(raw.splitlines())
    text = masker.mask(raw)
    education: dict[str, Any] = {}
    if (cgpa := _number(row.get("cgpa_self_reported"))) is not None:
        education["cgpa"] = _field(cgpa)
    if branch := row.get("field_of_study") or row.get("branch"):
        education["branch"] = _field(str(branch))
    if (year := _number(row.get("end_year"))) is not None:
        education["graduation_year"] = _field(int(year))
    items: list[dict[str, Any]] = [{"item_type": "education", "data": {"fields": education}}]
    projects = row.get("projects") or []
    parse_ok = bool(text.strip()) and isinstance(projects, list)
    for p in projects if isinstance(projects, list) else []:
        items.append(
            {
                "item_type": "project",
                "data": {
                    "fields": {
                        "title": _field(str(p.get("name") or "")),
                        "technologies": _field([str(t) for t in p.get("technologies") or []]),
                    }
                },
            }
        )
    for kind, key in (
        ("internship", "n_internships"),
        ("certification", "n_certifications"),
        ("achievement", "n_achievements"),
    ):
        items += [{"item_type": kind, "data": {"fields": {}}} for _ in range(_count(row.get(key)))]
    found = {
        lookup[normalise(str(s))] for s in (row.get("skills") or []) if normalise(str(s)) in lookup
    }
    return text, items, sorted(found), parse_ok


def labelled_placed(row: dict[str, Any], field: str = "ubs_placed") -> bool | None:
    value = row.get(field)
    if value in (None, ""):
        return None
    return str(value).strip() in ("1", "true", "True")


SNAPSHOT = date(2026, 6, 30)  # résumés of the 2026 batch: a fixed snapshot for durations
