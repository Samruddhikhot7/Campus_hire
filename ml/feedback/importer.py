"""Feedback CSV import. Standard library only.

Columns read: drive_or_company, text, date, consent. Every other column (a roll number, a name,
an e-mail) is ignored and never stored. Rows without consent are dropped: consent must be one of
yes, y, true, 1 (any case). E-mail addresses and phone numbers in the text are masked
(ml/parsing/pii.py) before it is stored or analysed, and so is a labelled name ("Name: ...").
Names written into running text cannot be found without a model, so the text itself is never
returned by any endpoint.

drive_or_company is free text in the file, so it could hold a person's name. It is kept only
when it matches a company name already stored in the system (case and spacing ignored), and is
then stored under that stored name. Any other value is dropped and counted, never stored or
echoed back. No company name is ever made up.
"""

import csv
import io
from collections.abc import Iterable
from datetime import date
from typing import Any

from ml.parsing.pii import NAME_LABEL_RE, NAME_MASK, mask_contacts

COLUMNS = ("drive_or_company", "text", "date", "consent")
CONSENT_YES = frozenset({"yes", "y", "true", "1"})
MAX_TEXT = 5000


class FeedbackImportError(ValueError):
    pass


def mask(text: str) -> str:
    lines = [
        NAME_LABEL_RE.sub(lambda m: m.group(0).replace(m.group(1), NAME_MASK), ln)
        for ln in text.splitlines()
    ]
    return mask_contacts("\n".join(lines))


def normalise(name: str) -> str:
    return " ".join(name.split()).casefold()


def parse(data: bytes, known_companies: Iterable[str]) -> dict[str, Any]:
    """`known_companies`: the company names stored in the system."""
    canonical = {normalise(n): n for n in known_companies}
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FeedbackImportError("the file is not UTF-8") from None
    reader = csv.DictReader(io.StringIO(text))
    header = {h.strip() for h in (reader.fieldnames or ())}
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise FeedbackImportError(f"missing columns: {', '.join(missing)}")
    rows: list[dict[str, Any]] = []
    dropped_consent = dropped_invalid = dropped_unknown = total = 0
    for raw in reader:
        total += 1
        r = {k.strip(): (v or "").strip() for k, v in raw.items() if k and k.strip() in COLUMNS}
        if r["consent"].casefold() not in CONSENT_YES:
            dropped_consent += 1
            continue
        if not r["drive_or_company"] or not r["text"]:
            dropped_invalid += 1
            continue
        try:
            when = date.fromisoformat(r["date"]) if r["date"] else None
        except ValueError:
            dropped_invalid += 1
            continue
        company = canonical.get(normalise(r["drive_or_company"]))
        if company is None:  # not a stored company: possibly personal, never kept
            dropped_unknown += 1
            continue
        rows.append(
            {
                "drive_or_company": company,
                "date": when,
                "text_masked": mask(r["text"][:MAX_TEXT]),
            }
        )
    return {
        "rows": rows,
        "rows_total": total,
        "rows_dropped_no_consent": dropped_consent,
        "rows_dropped_invalid": dropped_invalid,
        "rows_dropped_unknown_company": dropped_unknown,
    }
