import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

HOOK = Path(__file__).resolve().parents[1] / "infra" / "hooks" / "check_staged_files.py"


def _load_hook() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_staged_files", HOOK)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hook = _load_hook()


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/students.json",
        "data/.keep",
        "./data/x.parquet",
        "resume.pdf",
        "docs/report.PDF",
        "backend/export.csv",
        "frontend/public/cv.docx",
        "tests/other/sample.csv",
    ],
)
def test_blocked(path: str) -> None:
    assert hook.violation(path) is not None


@pytest.mark.parametrize(
    "path",
    [
        "tests/fixtures/FIXTURE_resume.pdf",
        "tests/fixtures/sub/FIXTURE_table.csv",
        "backend/app/main.py",
        "docs/data-model.md",
        "ml/datasets.py",
        "metadata/notes.txt",
    ],
)
def test_allowed(path: str) -> None:
    assert hook.violation(path) is None


def test_main_exit_codes() -> None:
    assert hook.main(["backend/app/main.py"]) == 0
    assert hook.main(["backend/app/main.py", "data/x.csv"]) == 1
