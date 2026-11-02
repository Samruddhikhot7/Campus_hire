"""Serving code never fits (CLAUDE.md rule 3): walk every serving module with `ast` and fail on
any `.fit(` call. Training code (ml/placement_study/run.py, select.py, ...) is not serving."""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVING = [
    *sorted((REPO / "backend" / "app").rglob("*.py")),
    REPO / "ml" / "service.py",
    REPO / "ml" / "placement" / "serve.py",
    REPO / "ml" / "placement_study" / "serve.py",
    REPO / "ml" / "placement_study" / "real_record.py",
    REPO / "ml" / "explain" / "serve.py",
    REPO / "ml" / "recommend" / "plan.py",
    REPO / "ml" / "recommend" / "whatif.py",
    REPO / "ml" / "recommend" / "whatif_inputs.py",
    REPO / "ml" / "feedback" / "lexicon.py",
    REPO / "ml" / "similarity" / "engine.py",
    REPO / "ml" / "similarity" / "embedding.py",
]


def fit_calls(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        f"{path.relative_to(REPO)}:{node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fit"
    ]


def test_serving_code_has_no_fit_call() -> None:
    found = [hit for path in SERVING for hit in fit_calls(path)]
    assert found == []


def test_the_walk_finds_a_fit(tmp_path: Path) -> None:
    probe = REPO / "tests" / "fixtures" / "FIXTURE_fit_probe.py"
    probe.write_text("model.fit(X, y)  # FIXTURE\n", encoding="utf-8")
    try:
        assert fit_calls(probe) == ["tests/fixtures/FIXTURE_fit_probe.py:1"]
    finally:
        probe.unlink()
