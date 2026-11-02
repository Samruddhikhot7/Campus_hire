"""Academic data is read only from the résumé. The students table keeps its academic columns
(cgpa, tenth_pct, twelfth_pct, backlogs) for now, unused: nothing in ml/ or backend/ reads them."""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# Where the columns are defined, and nowhere else.
ALLOWED = {
    "backend/app/db/models.py",
    "backend/alembic/versions/0004_placement.py",
    "backend/app/services/ground_truth.py",  # names them only to refuse them on import
}
STUDENTS_COLUMNS = re.compile(
    r"\b(tenth_pct|twelfth_pct|backlogs|verified_at)\b|\bstudents?\.(cgpa|branch|graduation_year)\b",
    re.IGNORECASE,
)


def _sources() -> list[Path]:
    return sorted((REPO / "ml").rglob("*.py")) + sorted((REPO / "backend").rglob("*.py"))


@pytest.mark.parametrize("path", _sources(), ids=lambda p: str(p.relative_to(REPO)))
def test_no_code_reads_the_students_academic_columns(path: Path) -> None:
    rel = str(path.relative_to(REPO))
    if rel in ALLOWED:
        return
    hits = [
        f"{n}: {line.strip()}"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if STUDENTS_COLUMNS.search(line)
    ]
    assert hits == [], f"{rel} reads the students table's academic columns: {hits}"


def test_the_columns_still_exist_unused() -> None:
    models = (REPO / "backend/app/db/models.py").read_text()
    for column in ("cgpa", "tenth_pct", "twelfth_pct", "backlogs"):
        assert f"    {column}:" in models
