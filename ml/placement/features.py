"""Placement features: one row per application, from data available before the drive.

Pure Python (the api builds the same row at serving time). Inputs:
  academics   the résumé's academic values, as stated on the résumé (unverified), from its
              education profile items (ml/parsing/academics.from_profile_items). No other
              academic source exists: never the students table or a college record.
  items       the résumé snapshot's profile items [{"item_type", "data"}] in the stored shape
              data = {"fields": {name: {"value": ...}}}
  text        the snapshot's masked text (coding evidence)
  similarity  the similarity result of that snapshot against that posting version
  posting     {"role_family": ...}
"""

import re
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from ml.parsing.academics import field_value

CODING_EVIDENCE = re.compile(
    r"\b(github|gitlab|leetcode|codechef|codeforces|hackerrank|hackerearth|kaggle|"
    r"geeksforgeeks|atcoder|spoj|topcoder)\b",
    re.IGNORECASE,
)
MONTH = re.compile(r"^((?:19|20)\d{2})(?:-(0[1-9]|1[0-2]))?$")


def _month_index(value: Any, snapshot: date) -> int | None:
    text = str(value or "").strip().lower()
    if text == "present":
        return snapshot.year * 12 + snapshot.month - 1
    m = MONTH.match(text)
    if not m:
        return None
    return int(m.group(1)) * 12 + (int(m.group(2)) - 1 if m.group(2) else 0)


def project_titles(items: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        str(title)
        for item in items
        if item.get("item_type") == "project"
        and (title := field_value(item.get("data") or {}, "title"))
    ]


def internship_months(items: Sequence[Mapping[str, Any]], snapshot: date) -> float:
    total = 0
    for item in items:
        if item.get("item_type") != "internship":
            continue
        data = item.get("data") or {}
        start = _month_index(field_value(data, "start"), snapshot)
        end = _month_index(field_value(data, "end"), snapshot)
        if start is not None and end is not None and end >= start:
            total += end - start + 1
    return float(total)


def feature_row(
    academics: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    text: str,
    similarity: Mapping[str, Any] | None,
    posting: Mapping[str, Any],
    snapshot: date,
) -> dict[str, Any]:
    counts = dict.fromkeys(("project", "internship", "certification"), 0)
    for item in items:
        if item.get("item_type") in counts:
            counts[str(item["item_type"])] += 1
    signals = (similarity or {}).get("signals") or {}

    def score(name: str) -> float | None:
        value = (signals.get(name) or {}).get("score")
        return None if value is None else float(value)

    return {
        "cgpa": academics.get("cgpa"),
        "tenth_percentage": academics.get("tenth_percentage"),
        "twelfth_percentage": academics.get("twelfth_percentage"),
        "entrance_percentile": academics.get("entrance_percentile"),
        "branch": academics.get("branch"),
        "n_projects": counts["project"],
        "n_internships": counts["internship"],
        "internship_months": internship_months(items, snapshot),
        "n_certifications": counts["certification"],
        "coding_evidence": len(CODING_EVIDENCE.findall(text or "")),
        "skill_coverage": score("coverage"),
        "lexical_similarity": score("lexical"),
        "semantic_similarity": score("semantic"),
        "role_family": posting.get("role_family"),
    }


def columns(cfg: Mapping[str, Any], drop_group: str | None = None) -> tuple[list[str], list[str]]:
    """(numeric, categorical) feature names from the config, optionally without one group."""
    feats = cfg["features"]
    numeric = [n for n, spec in feats.get("numeric", {}).items() if spec.get("group") != drop_group]
    categorical = [
        n for n, spec in feats.get("categorical", {}).items() if spec.get("group") != drop_group
    ]
    return numeric, categorical


def n_predictors(
    rows: Sequence[Mapping[str, Any]], numeric: list[str], categorical: list[str]
) -> int:
    """Candidate predictors: numeric features plus (levels - 1) per categorical feature."""
    total = len(numeric)
    for name in categorical:
        levels = {r["features"].get(name) for r in rows if r["features"].get(name) is not None}
        total += max(len(levels) - 1, 0)
    return total
