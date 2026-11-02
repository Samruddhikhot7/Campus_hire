"""CSV exports that a spreadsheet cannot execute (CSV or formula injection, OWASP).

A text cell that starts with =, +, -, @, a tab or a carriage return is read by Excel, LibreOffice
and Google Sheets as a formula. Such cells get a leading apostrophe, which the spreadsheet shows
as text. Numbers, booleans and None are written as they are.
"""

import csv
import io
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def cell(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(FORMULA_STARTS):
        return "'" + value
    return value


def write(
    rows: Iterable[Mapping[str, Any]], fields: Sequence[str], first_line: str | None = None
) -> str:
    """The CSV text: an optional first line (the SIMULATION line of CLAUDE.md rule 1), the
    header, then every row with only `fields`, each cell made safe."""
    buffer = io.StringIO()
    if first_line:
        buffer.write(first_line + "\n")
    writer = csv.DictWriter(buffer, fieldnames=list(fields), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: cell(row.get(k)) for k in fields})
    return buffer.getvalue()
