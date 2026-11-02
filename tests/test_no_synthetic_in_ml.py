"""Enforces CLAUDE.md rule 1: no synthetic data and no test fixtures in ml/ code paths.

Static checks over every module under ml/:
  * no import of tests / tests.fixtures, and no string literal pointing into tests/fixtures;
  * no synthetic-data generators (sklearn.datasets, faker, ...);
  * no raw dataset loaders outside ml/datasets.py, so every training or evaluation path goes
    through ml.datasets.open_dataset, which refuses a dataset whose manifest says synthetic.
Behavioural checks prove that open_dataset does refuse, and that any manifest present under
data/ (gitignored, local only) that is tagged synthetic would be refused.
"""

import ast
import hashlib
import json
from pathlib import Path

import pytest

from ml.datasets import MANIFEST_NAME, DatasetRefusedError, open_dataset

REPO = Path(__file__).resolve().parents[1]
ML_DIR = REPO / "ml"
GUARD_MODULE = ML_DIR / "datasets.py"

FORBIDDEN_IMPORT_PREFIXES = ("tests", "sklearn.datasets", "faker", "mimesis", "sdv")
# Attribute or function names that read a dataset straight from disk or the network.
RAW_LOADERS = frozenset(
    {
        "read_csv",
        "read_excel",
        "read_parquet",
        "read_json",
        "read_table",
        "read_feather",
        "read_pickle",
        "read_sql",
        "loadtxt",
        "genfromtxt",
        "load_dataset",
        "fetch_openml",
    }
)


def _ml_modules() -> list[Path]:
    return sorted(ML_DIR.rglob("*.py"))


def _imported_modules(tree: ast.AST) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name | ast.Attribute)
            and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
            in {"import_module", "__import__"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.append(node.args[0].value)
    return names


def _called_names(tree: ast.AST) -> set[str]:
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called.add(node.func.attr)
    return called


def _string_literals(tree: ast.AST) -> list[str]:
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


@pytest.mark.parametrize("module", _ml_modules(), ids=lambda p: str(p.relative_to(REPO)))
def test_ml_module_does_not_import_fixtures_or_generators(module: Path) -> None:
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    bad = [
        name
        for name in _imported_modules(tree)
        if any(name == p or name.startswith(p + ".") for p in FORBIDDEN_IMPORT_PREFIXES)
    ]
    assert not bad, f"{module} imports forbidden modules: {bad}"


@pytest.mark.parametrize("module", _ml_modules(), ids=lambda p: str(p.relative_to(REPO)))
def test_ml_module_does_not_reference_fixture_paths(module: Path) -> None:
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    # The guard module names tests/fixtures only in its docstring and refusal message.
    if module == GUARD_MODULE:
        return
    bad = [s for s in _string_literals(tree) if "fixtures" in s.replace("\\", "/")]
    assert not bad, f"{module} references fixture paths: {bad}"


@pytest.mark.parametrize("module", _ml_modules(), ids=lambda p: str(p.relative_to(REPO)))
def test_ml_module_loads_data_only_through_guard(module: Path) -> None:
    if module == GUARD_MODULE:
        return
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    bad = sorted(_called_names(tree) & RAW_LOADERS)
    assert not bad, f"{module} calls raw loaders {bad}; use ml.datasets.open_dataset"


def test_scanner_detects_violations() -> None:
    """The static checks above must actually fire on offending code."""
    tree = ast.parse(
        "from tests.fixtures import x\n"
        "import sklearn.datasets\n"
        "import pandas as pd\n"
        "df = pd.read_csv('tests/fixtures/a.csv')\n"
    )
    assert "tests.fixtures" in _imported_modules(tree)
    assert "sklearn.datasets" in _imported_modules(tree)
    assert "read_csv" in _called_names(tree)
    assert any("fixtures" in s for s in _string_literals(tree))


def _write_dataset(root: Path, *, synthetic: object, tamper: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    payload = b"FIXTURE\n"
    (root / "data.bin").write_bytes(payload)
    digest = hashlib.sha256(payload + (b"x" if tamper else b"")).hexdigest()
    manifest: dict[str, object] = {
        "name": "guard-check",
        "data_file": "data.bin",
        "sha256": digest,
        "consent_basis": "n/a: guard test",
        "label_definition": "n/a: guard test",
    }
    if synthetic is not None:
        manifest["synthetic"] = synthetic
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_guard_refuses_synthetic_dataset(tmp_path: Path) -> None:
    with pytest.raises(DatasetRefusedError, match="synthetic"):
        open_dataset(_write_dataset(tmp_path / "ds", synthetic=True))


@pytest.mark.parametrize("value", [None, "false", 0])
def test_guard_refuses_missing_or_non_boolean_tag(tmp_path: Path, value: object) -> None:
    with pytest.raises(DatasetRefusedError):
        open_dataset(_write_dataset(tmp_path / "ds", synthetic=value))


def test_guard_refuses_fingerprint_mismatch(tmp_path: Path) -> None:
    with pytest.raises(DatasetRefusedError, match="fingerprint"):
        open_dataset(_write_dataset(tmp_path / "ds", synthetic=False, tamper=True))


def test_guard_refuses_fixture_location(tmp_path: Path) -> None:
    with pytest.raises(DatasetRefusedError, match="fixtures"):
        open_dataset(_write_dataset(tmp_path / "tests" / "fixtures" / "ds", synthetic=False))


def test_guard_admits_synthetic_only_with_explicit_opt_in(tmp_path: Path) -> None:
    root = _write_dataset(tmp_path / "ds", synthetic=True)
    dataset = open_dataset(root, allow_simulated=True)
    assert dataset.manifest.synthetic is True  # the tag travels with the dataset


def _opt_in_callers() -> list[Path]:
    return [
        m
        for m in _ml_modules()
        if m != GUARD_MODULE and "allow_simulated=True" in m.read_text(encoding="utf-8")
    ]


def test_only_the_simulation_modules_opt_in() -> None:
    """CLAUDE.md rule 1: only the labelled simulation modules may open synthetic data, and they
    label their outputs."""
    trainer, loader = (
        ML_DIR / "placement" / "train_simulated.py",
        ML_DIR / "data" / "synthetic_ubs.py",
    )
    assert sorted(_opt_in_callers()) == sorted([trainer, loader])
    source = trainer.read_text(encoding="utf-8")
    assert '"SIMULATED": True' in source
    assert 'DATA_GATE_STATUS = "simulated"' in source
    source = loader.read_text(encoding="utf-8")
    assert 'PROVENANCE = "synthetic"' in source
    assert "SIMULATION: synthetic data, labels are simulated, not real placements" in source


def test_guard_accepts_tagged_real_dataset(tmp_path: Path) -> None:
    dataset = open_dataset(_write_dataset(tmp_path / "ds", synthetic=False))
    assert dataset.manifest.synthetic is False


_LOCAL_MANIFESTS = sorted((REPO / "data").rglob(MANIFEST_NAME)) if (REPO / "data").is_dir() else []


@pytest.mark.skipif(not _LOCAL_MANIFESTS, reason="no datasets registered under data/")
@pytest.mark.parametrize("manifest", _LOCAL_MANIFESTS, ids=str)
def test_registered_synthetic_datasets_are_refused(manifest: Path) -> None:
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    if raw.get("synthetic") is not False:
        with pytest.raises(DatasetRefusedError):
            open_dataset(manifest.parent)
