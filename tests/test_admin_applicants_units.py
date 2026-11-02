"""CSV formula-injection safety and the admin outlook rule (a probability only when the data gate
passed). No database."""

import csv
import io
from typing import Any

import pytest

from app.api import admin_applicants
from app.core import csv_safe
from app.db.models import Analysis


@pytest.mark.parametrize("value", ["=1+1", "+cmd", "-2+3", "@SUM(A1)", "\tx", "\rx"])
def test_formula_cells_become_text(value: str) -> None:
    assert csv_safe.cell(value) == "'" + value


@pytest.mark.parametrize("value", ["qualified", "", None, 0.27, -0.5, 3, True])
def test_other_cells_are_unchanged(value: Any) -> None:
    assert csv_safe.cell(value) == value


def test_write_keeps_only_the_fields_and_the_first_line() -> None:
    rows = [{"a": '=HYPERLINK("x")', "b": 1, "secret": "masked text"}]
    text = csv_safe.write(rows, ["a", "b"], "SIMULATION: synthetic data")
    lines = text.splitlines()
    assert lines[0] == "SIMULATION: synthetic data"
    parsed = list(csv.DictReader(io.StringIO("\n".join(lines[1:]))))
    assert parsed == [{"a": '\'=HYPERLINK("x")', "b": "1"}]
    assert "masked text" not in text


def outlook_for(monkeypatch: pytest.MonkeyPatch, outlook: dict[str, Any] | None) -> dict[str, Any]:
    monkeypatch.setattr(admin_applicants, "_outlook", lambda db, a: (outlook, None))
    analysis = Analysis(stages={"predict": {"status": "skipped_below_threshold"}})
    return admin_applicants.outlook_fields(None, analysis)  # type: ignore[arg-type]


PROBABILITY = {
    "status": "ready",
    "kind": "probability",
    "probability": 0.31,
    "data_gate_status": "passed (synthetic: not evidence for real students)",
    "data_provenance": "synthetic",
    "label": "likely",
    "threshold": 0.3,
    "precision_at_threshold": 0.4,
    "recall_at_threshold": 0.6,
    "placed_rate": 0.2,
    "n_positives": 150,
}


def test_a_probability_is_shown_only_when_the_gate_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = outlook_for(monkeypatch, PROBABILITY)
    assert shown["placement_probability"] == 0.31
    assert shown["precision_at_threshold"] == 0.4  # the call's quality beside it (rule 9)
    assert shown["n_positives"] == 150
    gated = outlook_for(monkeypatch, {**PROBABILITY, "data_gate_status": "failed"})
    assert gated["placement_probability"] is None
    assert "precision_at_threshold" not in gated
    pending = outlook_for(monkeypatch, {**PROBABILITY, "status": "pending"})
    assert pending["placement_probability"] is None


def test_readiness_is_never_a_probability(monkeypatch: pytest.MonkeyPatch) -> None:
    readiness = {
        "status": "ready",
        "kind": "readiness",
        "readiness": {"score": 0.6},
        "label": "indicative, not a prediction",
        "data_gate_status": "failed",
        "data_provenance": "real",
    }
    shown = outlook_for(monkeypatch, readiness)
    assert shown["placement_probability"] is None
    assert shown["readiness"] == {"score": 0.6}
    assert shown["label"] == "indicative, not a prediction"


def test_below_the_threshold_there_is_no_outlook(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = outlook_for(monkeypatch, None)
    assert shown["status"] == "skipped_below_threshold"
    assert shown["kind"] is None
    assert shown["placement_probability"] is None
