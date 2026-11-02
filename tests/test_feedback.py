"""Feedback analytics (ml/feedback) on FIXTURE files. No database."""

import json
from pathlib import Path
from typing import Any

import pytest

from ml.feedback import evaluate, finetune, importer, lexicon

FIXTURES = Path(__file__).parent / "fixtures"
CFG = lexicon.load_config()
MODEL = lexicon.LexiconModel(CFG)
IDENTIFIERS = ("FIX-00", "Ada Fixturova", "Fixture", "fixture.student@example.com", "90000 00001")


def imported() -> dict[str, Any]:
    return importer.parse((FIXTURES / "FIXTURE_feedback.csv").read_bytes())


def test_ten_configured_aspects_and_three_sentiments() -> None:
    assert len(CFG["aspects"]) == 10
    assert CFG["sentiments"] == ["positive", "neutral", "negative"]


def test_rows_without_consent_are_dropped() -> None:
    out = imported()
    assert out["rows_total"] == 6
    assert out["rows_dropped_no_consent"] == 2  # "no" and empty
    assert len(out["rows"]) == 4


def test_no_student_identifier_in_any_output() -> None:
    out = imported()
    rows = out["rows"]
    stored = json.dumps(rows, default=str)
    assert "FIX-00" not in stored
    assert "Ada Fixturova" not in stored
    assert "fixture.student@example.com" not in stored  # e-mail in the text is masked
    assert "[EMAIL]" in stored
    analysed = {
        g: [lexicon.analyse(r["text_masked"], MODEL) for r in rows if r["drive_or_company"] == g]
        for g in ("FIXTURE Corp", "FIXTURE Labs")
    }
    heat = json.dumps(lexicon.heatmap(analysed, CFG))
    for ident in IDENTIFIERS[:2] + IDENTIFIERS[3:]:
        assert ident not in heat
    assert "text" not in heat


def test_missing_column_is_refused() -> None:
    with pytest.raises(importer.FeedbackImportError, match="consent"):
        importer.parse(b"drive_or_company,text,date\nX,Y,2026-01-01\n")


def test_lexicon_aspects_and_negation() -> None:
    assert lexicon.analyse("The HR round was friendly.", MODEL) == [
        {"aspect": "hr_round", "sentiment": "positive"}
    ]
    assert lexicon.analyse("The technical round was not easy.", MODEL) == [
        {"aspect": "technical_round", "sentiment": "negative"},
        {"aspect": "interview_difficulty", "sentiment": "negative"},
    ]
    assert lexicon.analyse("We met on Monday.", MODEL) == [
        {"aspect": "overall", "sentiment": "neutral"}
    ]


def test_heatmap_counts() -> None:
    groups = {"FIXTURE Corp": [lexicon.analyse("Salary was good. Results were delayed.", MODEL)]}
    cells = lexicon.heatmap(groups, CFG)[0]["cells"]
    assert cells["salary"]["positive"] == 1
    assert cells["timeline"]["negative"] == 1
    assert set(cells) == set(CFG["aspects"])


def test_finetune_refused_on_a_tiny_fixture() -> None:
    rows = evaluate.read_labels(FIXTURES / "FIXTURE_feedback_labels.jsonl", CFG)
    with pytest.raises(finetune.FineTuneRefusedError) as exc:
        evaluate.evaluate(rows, CFG, finetune_too=True)
    assert str(exc.value) == (
        "fine-tuning refused: 9 labelled rows, at least 500 are needed (491 more)"
    )


def test_stratified_cv_with_bootstrap_intervals() -> None:
    rows = evaluate.read_labels(FIXTURES / "FIXTURE_feedback_labels.jsonl", CFG)
    out = evaluate.evaluate(
        rows, {**CFG, "evaluation": {**CFG["evaluation"], "bootstrap": 200}}, finetune_too=False
    )
    assert out["n_folds"] == 3  # the smallest class has 3 rows
    assert len(out["fold_assignment"]) == len(rows)
    for sentiment in ("positive", "neutral", "negative"):  # every fold holds every sentiment
        folds = {
            f
            for r, f in zip(rows, out["fold_assignment"], strict=True)
            if r["sentiment"] == sentiment
        }
        assert folds == {0, 1, 2}
    lex = out["lexicon"]
    lo, hi = lex["ci95"]["macro_f1"]
    assert lo <= lex["metrics"]["macro_f1"] <= hi
    assert "accuracy_majority_baseline" in lex["metrics"]


def test_eval_runner_needs_labels_and_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "labels.jsonl"
    assert evaluate.main(["--provenance", "real", "--labels", str(missing)]) == 2
    assert "Nothing was created" in capsys.readouterr().err
    assert not missing.exists()
    assert evaluate.main(["--labels", str(missing)]) == 2
    labels = FIXTURES / "FIXTURE_feedback_labels.jsonl"
    args = ["--provenance", "synthetic", "--labels", str(labels), "--out", str(tmp_path / "o")]
    assert evaluate.main([*args, "--finetune"]) == 2
    assert "491 more" in capsys.readouterr().err
    assert evaluate.main(args) == 0
    (metrics,) = (tmp_path / "o").glob("*/metrics.json")
    payload = json.loads(metrics.read_text())
    assert payload["data_provenance"] == "synthetic"
    assert len(payload["labels_sha256"]) == 64
