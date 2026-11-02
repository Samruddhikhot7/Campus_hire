"""The evaluation harness: refuses to run without real annotations, and its metrics are right.

Metric tests use in-memory values, not annotation files: the harness must never be run on
fixtures, and nothing here produces a reported number.
"""

import hashlib
import json
from pathlib import Path

import pytest

from ml.parsing import evaluate
from ml.parsing.evaluate import Counts, DocumentScore, match_fields, prf, summarise


def test_missing_annotations_prints_what_is_needed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "parsing_eval"
    assert evaluate.run(dataset, results_dir=tmp_path / "results") == 2
    out = capsys.readouterr().out
    assert "nothing was evaluated" in out
    assert "docs/annotation_schema.json" in out
    assert not dataset.exists(), "the harness must not create annotation files"
    assert not (tmp_path / "results").exists()


def _register(dataset: Path, annotations: dict[str, object], *, synthetic: bool) -> None:
    dataset.mkdir(parents=True)
    payload = json.dumps(annotations).encode()
    (dataset / "annotations.json").write_bytes(payload)
    (dataset / "dataset.json").write_text(
        json.dumps(
            {
                "name": "guard-check",
                "synthetic": synthetic,
                "data_file": "annotations.json",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "consent_basis": "n/a: guard test",
                "label_definition": "n/a: guard test",
            }
        )
    )


def test_synthetic_dataset_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _register(tmp_path / "ds", {"schema_version": "1.0"}, synthetic=True)
    assert evaluate.run(tmp_path / "ds", results_dir=tmp_path / "results") == 2
    assert "synthetic" in capsys.readouterr().err


def test_annotations_must_declare_not_synthetic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = {"schema_version": "1.0", "synthetic": True, "documents": [{}]}
    _register(tmp_path / "ds", body, synthetic=False)
    assert evaluate.run(tmp_path / "ds", results_dir=tmp_path / "results") == 2
    assert "synthetic: false" in capsys.readouterr().err


def test_unknown_fields_cannot_be_annotated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = {
        "document_id": "d1",
        "file": "files/d1.pdf",
        "sha256": "0" * 64,
        "annotator_id": "a1",
        "sections": ["education"],
        "items": [{"item_type": "education", "fields": {"percentage": "9"}}],
    }
    body = {"schema_version": "1.0", "synthetic": False, "documents": [doc]}
    _register(tmp_path / "ds", body, synthetic=False)
    assert evaluate.run(tmp_path / "ds", results_dir=tmp_path / "results") == 2
    assert "percentage" in capsys.readouterr().err


def test_schema_file_is_valid_json_and_requires_not_synthetic() -> None:
    schema = json.loads(Path("docs/annotation_schema.json").read_text())
    assert schema["properties"]["synthetic"] == {
        "const": False,
        "description": "Must be false. The harness refuses any other value.",
    }
    education = schema["$defs"]["document"]["properties"]["items"]["items"]["oneOf"][0]
    stated = education["properties"]["fields"]["properties"]["cgpa"]  # as stated on the résumé
    assert stated["maximum"] == 10


def test_field_matching_counts() -> None:
    gold = [("title", "fixture tracker"), ("start", "2024-06"), ("technologies", "python")]
    pred = [("title", "fixture trackr"), ("start", "2024-07"), ("links", "x")]
    counts, missed, spurious = match_fields(gold, pred)
    assert (counts["title"].tp, counts["title"].fp, counts["title"].fn) == (1, 0, 0)  # fuzzy
    assert (counts["start"].tp, counts["start"].fp, counts["start"].fn) == (0, 1, 1)  # exact
    assert counts["technologies"].fn == 1
    assert counts["links"].fp == 1
    assert {m[0] for m in missed} == {"start", "technologies"}
    assert {s[0] for s in spurious} == {"start", "links"}


def test_prf_and_undefined_values() -> None:
    assert prf(Counts(tp=2, fp=2, fn=0)) == {"precision": 0.5, "recall": 1.0, "f1": 2 / 3}
    assert prf(Counts()) == {"precision": None, "recall": None, "f1": None}


def test_bootstrap_interval_contains_point_estimate() -> None:
    docs = []
    for i in range(20):
        hit = i % 4 != 0
        docs.append(
            DocumentScore(
                f"d{i}",
                fields={"project.title": Counts(tp=int(hit), fp=int(not hit), fn=int(not hit))},
                sections={"projects": Counts(tp=1)},
                failures=[] if hit else ["field_wrong:project.title"],
            )
        )
    report = summarise(docs, samples=500, seed=1)
    title = report["fields_by_section"]["project"]["fields"]["title"]
    assert title["precision"] == 0.75
    low, high = title["ci95"]["precision"]
    assert low <= 0.75 <= high
    assert high - low > 0  # an interval, not a point
    assert report["failure_types"][0] == {
        "type": "field_wrong:project.title",
        "count": 5,
        "examples": ["d0", "d4", "d8"],
    }
