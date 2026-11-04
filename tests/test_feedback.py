"""Feedback analytics (ml/feedback) on FIXTURE files. No database."""

import json
from pathlib import Path
from typing import Any

import pytest

from ml.feedback import aspects, evaluate, finetune, importer, lexicon

FIXTURES = Path(__file__).parent / "fixtures"
CFG = lexicon.load_config()
MODEL = lexicon.LexiconModel(CFG)
IDENTIFIERS = ("FIX-00", "Ada Fixturova", "Fixture", "fixture.student@example.com", "90000 00001")
KNOWN_COMPANIES = ["FIXTURE Corp", "FIXTURE Labs"]


def imported() -> dict[str, Any]:
    return importer.parse((FIXTURES / "FIXTURE_feedback.csv").read_bytes(), KNOWN_COMPANIES)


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
        importer.parse(b"drive_or_company,text,date\nX,Y,2026-01-01\n", KNOWN_COMPANIES)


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


def test_heatmap_rows_are_flat_counts_and_skip_unconfigured_aspects() -> None:
    groups = {
        "FIXTURE Corp": [
            [{"aspect": "salary", "sentiment": "positive"}],
            [{"aspect": "removed_aspect", "sentiment": "negative"}],  # no longer configured
        ]
    }
    heat = lexicon.heatmap(groups, CFG)
    rows = lexicon.heatmap_rows(heat)
    assert len(rows) == len(CFG["aspects"]) * len(CFG["sentiments"])
    assert set(rows[0]) == {"drive_or_company", "aspect", "sentiment", "count"}
    counted = {(r["aspect"], r["sentiment"]): r["count"] for r in rows if r["count"]}
    assert counted == {("salary", "positive"): 1}
    assert heat[0]["n_feedback"] == 2


def test_aspect_configuration_is_validated() -> None:
    ok = aspects.validate(
        {"hr_round": [" HR ", "hr", "Human  Resources"], "overall": []}, "overall"
    )
    assert ok == {"hr_round": ["hr", "human resources"], "overall": []}
    defaults = aspects.validate(CFG["aspects"], CFG["fallback_aspect"])
    assert len(defaults) == aspects.MAX_ASPECTS == 10
    eleven = {f"aspect_{i}": [f"word{i}"] for i in range(11)}
    with pytest.raises(aspects.AspectConfigError, match="between 1 and 10"):
        aspects.validate(eleven, "aspect_0")
    with pytest.raises(aspects.AspectConfigError, match="fallback"):
        aspects.validate({"hr_round": ["hr"]}, "overall")
    with pytest.raises(aspects.AspectConfigError, match="already used by"):
        aspects.validate({"hr_round": ["hr"], "overall": ["hr"]}, "overall")
    with pytest.raises(aspects.AspectConfigError, match="keywords are needed"):
        aspects.validate({"hr_round": [], "overall": []}, "overall")


@pytest.mark.parametrize(
    ("name", "keywords"),
    [
        ("gender_experience", ["round"]),
        ("hr_round", ["female candidates"]),
        ("caste_category", ["hr"]),
        ("hr_round", ["Region"]),
        ("disability_access", ["ramp"]),
    ],
)
def test_aspects_never_name_a_sensitive_attribute(name: str, keywords: list[str]) -> None:
    with pytest.raises(aspects.AspectConfigError, match="sensitive attribute"):
        aspects.validate({name: keywords, "overall": []}, "overall")


def test_saved_aspects_replace_only_the_aspects() -> None:
    saved = {"aspects": {"venue": ["venue"], "overall": []}, "fallback_aspect": "overall"}
    cfg = aspects.apply(CFG, saved, 3)
    assert cfg["aspects"] == saved["aspects"]
    assert cfg["lexicon"] == CFG["lexicon"]
    assert cfg["version"] == f"{CFG['version']}+aspects-3"
    assert aspects.apply(CFG, None, None) is CFG
    model = lexicon.LexiconModel(cfg)
    assert lexicon.analyse("The venue was crowded. Salary was good.", model) == [
        {"aspect": "venue", "sentiment": "negative"},
        {"aspect": "overall", "sentiment": "positive"},  # salary is no longer an aspect
    ]


def test_eval_runner_refuses_labels_without_annotations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rows without an aspect or sentiment annotation are not guessed: the runner stops."""
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"sentence": "FIXTURE text", "sentiment": "positive"}) + "\n")
    args = ["--provenance", "real", "--labels", str(labels), "--out", str(tmp_path / "o")]
    assert evaluate.main([*args, "--finetune"]) == 2
    assert "invalid labels" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_drive_or_company_must_be_a_stored_company() -> None:
    """A free-text drive_or_company could hold a person's name: only names of stored companies
    are kept (case and spacing ignored, stored under the stored name); others are counted and
    dropped, and never appear in the output."""
    data = (
        b"drive_or_company,text,date,consent\n"
        b"  fixture   corp ,Good HR round.,2026-09-01,yes\n"
        b"Ada Fixturova,Good HR round.,2026-09-01,yes\n"
        b"FIXTURE Unknown Ltd,Good HR round.,2026-09-01,yes\n"
    )
    out = importer.parse(data, KNOWN_COMPANIES)
    assert [r["drive_or_company"] for r in out["rows"]] == ["FIXTURE Corp"]
    assert out["rows_dropped_unknown_company"] == 2
    assert out["rows_dropped_invalid"] == 0
    assert "Ada Fixturova" not in json.dumps(out, default=str)
    assert importer.parse(data, [])["rows"] == []  # no stored company: nothing is kept
