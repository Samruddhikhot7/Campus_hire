"""Feedback CSV import. Standard library only.

Columns read: drive_or_company, text, date, consent. Every other column (a roll number, a name,
an e-mail) is ignored and never stored. Rows without consent are dropped: consent must be one of
yes, y, true, 1 (any case). E-mail addresses and phone numbers in the text are masked
(ml/parsing/pii.py) before it is stored or analysed, and so is a labelled name ("Name: ...").
Names written into running text cannot be found without a model, so the text itself is never
returned by any endpoint.
"""

import csv
import io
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


def parse(data: bytes) -> dict[str, Any]:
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
    dropped_consent = dropped_invalid = total = 0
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
        rows.append(
            {
                "drive_or_company": r["drive_or_company"][:200],
                "date": when,
                "text_masked": mask(r["text"][:MAX_TEXT]),
            }
        )
    return {
        "rows": rows,
        "rows_total": total,
        "rows_dropped_no_consent": dropped_consent,
        "rows_dropped_invalid": dropped_invalid,
    }
