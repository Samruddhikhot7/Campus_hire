"""ml.curation.college_import on a three-record FIXTURE export (invented people)."""

import csv
import json
import shutil
from pathlib import Path

import pytest

from ml.curation.college_import import curate, main, normalise_skill, project_keys, register
from ml.datasets import DatasetRefusedError, load_jsonl, open_dataset
from ml.parsing.pii import build_masker, detect_names, mask_contacts

FIXTURE = Path(__file__).parent / "fixtures" / "FIXTURE_college_export.json"
CONSENT = "FIXTURE: invented records, no consent needed"


@pytest.fixture
def curated(tmp_path: Path) -> tuple[list[dict], dict, Path]:
    raw = tmp_path / "raw"
    register(FIXTURE, raw, CONSENT, "fixture_export")
    report = curate(raw, tmp_path / "curated", tmp_path / "report")
    records = load_jsonl(open_dataset(tmp_path / "curated"))
    return records, report, tmp_path


def _by_id(records: list[dict]) -> dict[str, dict]:
    return {r["resume_id"]: r for r in records}


def test_register_requires_consent(tmp_path: Path) -> None:
    with pytest.raises(DatasetRefusedError, match="consent"):
        register(FIXTURE, tmp_path / "raw", "  ", "fixture_export")


def test_register_writes_real_manifest(tmp_path: Path) -> None:
    dataset = register(FIXTURE, tmp_path / "raw", CONSENT, "fixture_export")
    assert dataset.manifest.synthetic is False
    assert "unknown, not a confirmed negative" in dataset.manifest.label_definition


def test_curated_manifest_links_to_source(curated: tuple[list[dict], dict, Path]) -> None:
    _, report, tmp = curated
    manifest = json.loads((tmp / "curated" / "dataset.json").read_text())
    assert manifest["synthetic"] is False
    assert manifest["derived_from"]["sha256"] == report["source_sha256"]
    assert manifest["consent_basis"] == CONSENT


def test_no_identifier_survives(curated: tuple[list[dict], dict, Path]) -> None:
    records, _, _ = curated
    blob = json.dumps(records).lower()
    for token in ("ada", "quill", "fixturova", "boris", "fixturov", "cleo", "fixturez"):
        assert token not in blob, token
    for token in ("@example", "9000000001", "90000 00002", "9000000003", "01/01/2000", "borisfx"):
        assert token not in blob, token
    text = _by_id(records)["FIX0001"]["text_masked"]
    assert "[DOB]" in text
    assert "[LOCATION]" in text
    assert "400001" not in text
    # Section headings are not mistaken for handles.
    assert "\nEducation\n" in text


def test_both_field_layouts_normalise(curated: tuple[list[dict], dict, Path]) -> None:
    rec = _by_id(curated[0])
    assert (rec["FIX0001"]["branch"], rec["FIX0001"]["cgpa_self_reported"]) == ("CSE", 8.1)
    assert (rec["FIX0002"]["branch"], rec["FIX0002"]["cgpa_self_reported"]) == ("IT", 7.5)
    assert rec["FIX0003"]["branch"] == "Electronics"
    assert rec["FIX0003"]["cgpa_self_reported"] is None
    assert rec["FIX0002"]["start_year"] == 2022
    assert rec["FIX0001"]["skills"] == ["c++", "node.js", "react"]


def test_team_project_shares_group(curated: tuple[list[dict], dict, Path]) -> None:
    rec = _by_id(curated[0])
    assert rec["FIX0001"]["group_id"] == rec["FIX0002"]["group_id"]
    assert rec["FIX0003"]["group_id"] != rec["FIX0001"]["group_id"]


def test_copied_claim_is_flagged(curated: tuple[list[dict], dict, Path]) -> None:
    rec = _by_id(curated[0])
    claims = rec["FIX0002"]["unsupported_claims"]
    assert any(c["copied_from"] == ["FIX0003"] for c in claims)
    assert "claims_copied_from_other_record" in rec["FIX0002"]["quality_flags"]
    assert rec["FIX0001"]["unsupported_claims"] == []


def test_quality_flags_and_gate(curated: tuple[list[dict], dict, Path]) -> None:
    records, report, tmp = curated
    rec = _by_id(records)
    assert "mentions_target_employer" in rec["FIX0003"]["quality_flags"]
    assert "template_leftover" in rec["FIX0003"]["quality_flags"]
    assert "dob_present_masked" in rec["FIX0001"]["quality_flags"]
    assert report["label"]["positive_ids"] == ["FIX0001"]
    assert report["data_gate"]["passed"] is False
    rows = list(csv.DictReader((tmp / "report" / "skill_counts.csv").read_text().splitlines()))
    assert rows[0] == {"skill": "react", "n_resumes": "2"}


def test_duplicate_ids_refused(tmp_path: Path) -> None:
    payload = json.loads(FIXTURE.read_text())
    payload["resumes"][1]["resume_id"] = "FIX0001"
    source = tmp_path / "FIXTURE_dup.json"
    source.write_text(json.dumps(payload))
    register(source, tmp_path / "raw", CONSENT, "fixture_dup")
    with pytest.raises(DatasetRefusedError, match="unique"):
        curate(tmp_path / "raw", tmp_path / "out", tmp_path / "rep")


def test_tampered_source_refused(tmp_path: Path) -> None:
    register(FIXTURE, tmp_path / "raw", CONSENT, "fixture_export")
    with (tmp_path / "raw" / FIXTURE.name).open("a") as fh:
        fh.write(" ")
    assert (
        main(
            [
                "curate",
                "--raw",
                str(tmp_path / "raw"),
                "--out",
                str(tmp_path / "o"),
                "--report",
                str(tmp_path / "r"),
            ]
        )
        == 2
    )


def test_cli_round_trip(tmp_path: Path) -> None:
    shutil.copy(FIXTURE, tmp_path / FIXTURE.name)
    assert (
        main(
            [
                "register",
                "--source",
                str(tmp_path / FIXTURE.name),
                "--dest",
                str(tmp_path / "raw"),
                "--consent",
                CONSENT,
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "curate",
                "--raw",
                str(tmp_path / "raw"),
                "--out",
                str(tmp_path / "o"),
                "--report",
                str(tmp_path / "r"),
            ]
        )
        == 0
    )
    assert (tmp_path / "r" / "quality_report.md").read_text().startswith("# Import report")


def test_project_keys_meet_across_wordings() -> None:
    assert project_keys("W-SAFE") & project_keys("Women safety application W-SAFE")
    assert project_keys("Gestura") & project_keys("Sign language Interpretation (Gestura)")
    assert not project_keys("Portfolio Website")


def test_normalise_skill() -> None:
    assert normalise_skill("  Java (Basic) ") == "java"
    assert normalise_skill("React   Native") == "react native"


def test_phone_under_pin_code_is_masked() -> None:
    masked = mask_contacts("Fixtureville 400001\n9000000001\n")
    assert "9000000001" not in masked
    assert "400001" in masked


def test_middle_name_from_header_is_masked() -> None:
    lines = ["Ada Quill Fixturova", "FIXTURE", "Name: Ada Fixturova"]
    assert set(detect_names(lines)) == {"Ada Quill Fixturova", "Ada Fixturova"}
    masker, found = build_masker(lines)
    assert found
    assert "Quill" not in masker.mask("\n".join(lines))
