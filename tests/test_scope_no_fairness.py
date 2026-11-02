"""Fairness is out of scope (scope change in docs/architecture.md). No code in backend/, ml/ or
frontend/ builds a fairness feature, touches the fairness database objects or stores a sensitive
attribute, and Fairlearn is not a dependency.

Sensitive-attribute names may appear only where they are refused: the leakage audit's
excluded_features list in configs/placement.yaml (outside the searched folders).
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEARCHED = ("backend", "ml", "frontend/src", "frontend/index.html")
SUFFIXES = {".py", ".ts", ".tsx", ".js", ".html", ".ini", ".mako", ".sql", ".json", ".toml"}
FORBIDDEN = re.compile(
    r"fairness|fairlearn|exponentiatedgradient|student_sensitive_attributes|fairness_audits"
    r"|fairness_job|schema\s*=\s*[\"']audit[\"']",
    re.IGNORECASE,
)
SENSITIVE = re.compile(r"\b(gender|caste|religion|disability)\b", re.IGNORECASE)
# No response may carry these keys (the provenance guard checks every API test's responses).
SENSITIVE_KEYS = ("gender", "sex", "caste", "religion", "disability", "ethnicity", "region")


def _files() -> list[Path]:
    out: list[Path] = []
    for root in SEARCHED:
        path = REPO / root
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            out += [
                p
                for p in path.rglob("*")
                if p.is_file()
                and p.suffix in SUFFIXES
                and "node_modules" not in p.parts
                and "__pycache__" not in p.parts
            ]
    return out


def test_no_code_names_fairness_or_its_database_objects() -> None:
    hits = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _files()
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1)
        if FORBIDDEN.search(line)
    ]
    assert hits == []
    assert not (REPO / "ml" / "fairness").exists()


def test_no_sensitive_attribute_is_collected_or_stored() -> None:
    hits = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _files()
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1)
        if SENSITIVE.search(line)
    ]
    assert hits == []
    from app.db import models  # noqa: F401 - registers the tables
    from app.db.base import Base

    columns = {(t.name, c.name) for t in Base.metadata.tables.values() for c in t.columns}
    names = {c for _, c in columns}
    assert not names & {"gender", "caste", "religion", "disability", "region"}
    # "category" is a skill-taxonomy column only, never a person's category.
    assert {t for t, c in columns if c == "category"} == {"skills"}
    assert all(t.schema is None for t in Base.metadata.tables.values())


def test_fairlearn_is_not_a_dependency() -> None:
    assert "fairlearn" not in (REPO / "pyproject.toml").read_text().casefold()
