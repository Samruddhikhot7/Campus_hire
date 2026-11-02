"""Leakage audit of a placement dataset. Run before every training; training stops on failure.

    python -m ml.placement.leakage --config configs/placement.yaml   (exit 1 on failure)

Fails when:
  * a feature in the data is not declared in the config, or is declared but not available
    before the drive (`available: pre_drive`);
  * a feature is an excluded attribute (sensitive attributes, name, college, city, ...) or its
    name points at the outcome (offer, selected, placed, package, ctc, ...);
  * the résumé snapshot is not dated strictly before the drive;
  * the snapshot text contains an offer word ("placed at", "offer letter", ...) or the name of
    the posting's own employer (the text feeds the similarity features).
Names of other companies in the text are reported as warnings (students often mention products
such as "Google Cloud"); review them.
"""

import argparse
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

OUTCOME_NAME = re.compile(
    r"(offer|select|placed|placement_status|outcome|result|package|ctc|lpa|salary|stipend|join|hired)",
    re.IGNORECASE,
)


@dataclass
class AuditResult:
    problems: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    n_rows: int = 0

    @property
    def passed(self) -> bool:
        return not self.problems

    def summary(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "problems": self.problems,
            "n_warnings": len(self.warnings),
            "warnings": self.warnings[:200],
        }


def _phrase(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w]){re.escape(term)}(?![\w])", re.IGNORECASE)


def _as_date(value: Any) -> date | None:
    if value is None or isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def audit(
    rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], companies: Iterable[str]
) -> AuditResult:
    result = AuditResult(n_rows=len(rows))
    declared: dict[str, Mapping[str, Any]] = {
        **cfg["features"].get("numeric", {}),
        **cfg["features"].get("categorical", {}),
    }
    excluded = {e.casefold() for e in cfg.get("excluded_features", [])}

    def fail(kind: str, detail: str, **extra: Any) -> None:
        result.problems.append({"kind": kind, "detail": detail, **extra})

    for name, spec in declared.items():
        if spec.get("available") != "pre_drive":
            fail("not_pre_drive", f"feature {name!r} is not marked available: pre_drive")
    seen = sorted({k for r in rows for k in (r.get("features") or {})})
    for name in seen:
        if name not in declared:
            fail("undeclared_feature", f"feature {name!r} is in the data but not in the config")
    for name in sorted(set(seen) | set(declared)):
        tokens = set(re.split(r"[^a-z0-9]+", name.casefold()))
        if name.casefold() in excluded or tokens & excluded:
            fail("excluded_feature", f"feature {name!r} is an excluded attribute")
        elif OUTCOME_NAME.search(name):
            fail("outcome_feature", f"feature {name!r} looks like an outcome")

    offer = [(w, _phrase(w)) for w in cfg.get("leakage_audit", {}).get("offer_words", [])]
    employers = [(c, _phrase(c)) for c in sorted(set(companies)) if len(c.strip()) >= 3]
    for row in rows:
        rid = row.get("application_id")
        drive, snapshot = _as_date(row.get("drive_date")), _as_date(row.get("resume_snapshot_date"))
        if drive is None or snapshot is None:
            fail("missing_dates", "drive_date and resume_snapshot_date are required", row=rid)
        elif snapshot >= drive:
            fail(
                "snapshot_after_drive",
                f"résumé snapshot {snapshot} is not before the drive {drive}",
                row=rid,
            )
        text = str(row.get("text_masked") or "")
        for word, pattern in offer:
            if pattern.search(text):
                fail("offer_word_in_text", f"text contains {word!r}", row=rid)
        own = str(row.get("company") or "")
        for name, pattern in employers:
            if pattern.search(text):
                if name.casefold() == own.casefold():
                    fail("employer_in_text", f"text names the posting's employer {name!r}", row=rid)
                else:
                    result.warnings.append({"row": rid, "company": name})
    return result


def main(argv: list[str] | None = None) -> int:
    from ml.datasets import load_jsonl, manifest_extras, open_dataset
    from ml.placement import config as placement_config

    parser = argparse.ArgumentParser(description="Leakage audit of the placement dataset")
    parser.add_argument("--config", type=Path, default=Path("configs/placement.yaml"))
    args = parser.parse_args(argv)
    cfg = placement_config.load(args.config)
    dataset = open_dataset(Path(cfg["dataset"]))
    result = audit(load_jsonl(dataset), cfg, manifest_extras(dataset).get("companies", []))
    for p in result.problems[:50]:
        print(f"FAIL {p['kind']}: {p['detail']}" + (f" (row {p['row']})" if p.get("row") else ""))
    print(
        f"{'passed' if result.passed else 'FAILED'}: {len(result.problems)} problems, "
        f"{len(result.warnings)} warnings, {result.n_rows} rows"
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
