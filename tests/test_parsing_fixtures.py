"""Each FIXTURE file behaves as specified, through the whole parsing pipeline."""

import re
import shutil

import pytest
from fastapi.testclient import TestClient

from ml.parsing import extract as extract_module
from ml.parsing.fields import SpacyOrgExtractor
from ml.parsing.pipeline import ParserConfig, parse_document
from ml.parsing.validation import FileRejectedError, FileType, RejectCode, validate_upload
from ml.service import create_app as create_ml_app
from tests.conftest import fixture_bytes

HAS_TESSERACT = shutil.which("tesseract") is not None
NAME_PARTS = ("ada", "fixturova", "adafixturova")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
TEN_DIGITS = re.compile(r"(?:\d[\s().+-]*){10,}")


@pytest.fixture(scope="module")
def config() -> ParserConfig:
    return ParserConfig(orgs=SpacyOrgExtractor())


def assert_no_pii(text: str) -> None:
    assert not EMAIL.search(text), "e-mail survived masking"
    assert not TEN_DIGITS.search(text), "phone number survived masking"
    lowered = text.lower()
    for part in NAME_PARTS:
        assert not re.search(rf"(?<![a-z]){part}(?![a-z])", lowered), f"name part {part!r} survived"


PARSEABLE = [
    ("FIXTURE_resume_text.pdf", FileType.PDF),
    ("FIXTURE_resume_two_column.pdf", FileType.PDF),
    ("FIXTURE_resume.docx", FileType.DOCX),
    ("FIXTURE_resume.txt", FileType.TXT),
    ("FIXTURE_resume_no_headings.txt", FileType.TXT),
]


@pytest.mark.parametrize(("name", "file_type"), PARSEABLE)
def test_masked_text_has_no_email_phone_or_name(
    name: str, file_type: FileType, config: ParserConfig
) -> None:
    result = parse_document(file_type, fixture_bytes(name), config)
    assert result.name_masked
    assert_no_pii(result.text_masked)
    for section in result.sections:
        assert_no_pii(section.text)
    for item in result.items:
        assert_no_pii(str(item.data))
    # The raw text still has them: masking is what removed them.
    assert "ada.fixturova@example.com" in result.text_raw


@pytest.mark.parametrize(("name", "file_type"), PARSEABLE)
def test_academics_are_read_as_stated_on_the_resume(
    name: str, file_type: FileType, config: ParserConfig
) -> None:
    result = parse_document(file_type, fixture_bytes(name), config)
    degree = next(i for i in result.items if i.item_type == "education")
    fields = degree.data["fields"]
    assert fields["cgpa"]["value"] == 8.1  # "CGPA: 8.1", a value above 4: out of 10
    assert fields["cgpa"]["match_type"] == "stated"
    assert "8.1" in fields["cgpa_original"]["value"]
    # Two-column layouts can split the year off the degree line: then it is simply not stated.
    assert fields.get("graduation_year", {"value": 2025})["value"] == 2025


def test_text_pdf(config: ParserConfig) -> None:
    result = parse_document(FileType.PDF, fixture_bytes("FIXTURE_resume_text.pdf"), config)
    assert result.extraction_method == "pymupdf"
    assert result.ocr_pages == []
    types = [s.section_type for s in result.sections]
    assert types == [
        "header",
        "education",
        "skills",
        "projects",
        "internships",
        "certifications",
        "achievements",
    ]
    assert all(s.method == "exact" for s in result.sections[1:])
    for s in result.sections:
        assert result.text_masked[s.span_start : s.span_end] == s.text

    by_type = {i.item_type: i.data["fields"] for i in result.items}
    education = by_type["education"]
    assert education["degree"]["value"] == "B.Tech"
    assert education["field_of_study"]["value"] == "Computer Engineering"
    assert education["institution"]["value"] == "Fixture Institute of Technology"
    assert (education["start"]["value"], education["end"]["value"]) == ("2021", "2025")
    project = by_type["project"]
    assert project["title"]["value"] == "Fixture Tracker"
    assert project["technologies"]["value"] == ["Python", "Flask"]
    assert project["links"]["value"] == ["github.com/[NAME]/tracker"]
    internship = by_type["internship"]
    assert internship["organisation"]["value"] == "Fixture Labs Pvt Ltd"
    assert internship["role"]["value"] == "Software Intern"
    assert (internship["start"]["value"], internship["end"]["value"]) == ("2024-06", "2024-08")
    assert by_type["certification"]["issuer"]["value"] == "Coursera"
    assert result.skills == []  # stub SkillMatcher until the taxonomy exists


def test_two_column_pdf_is_read_column_by_column(config: ParserConfig) -> None:
    result = parse_document(FileType.PDF, fixture_bytes("FIXTURE_resume_two_column.pdf"), config)
    assert result.two_column_pages == [0]
    text = result.text_masked
    # Left column (skills, certifications) entirely before the right (education, projects, ...).
    left_end = text.index("FIXTURE Cloud Basics")
    assert text.index("SKILLS") < left_end < text.index("EDUCATION") < text.index("PROJECTS")
    assert text.index("EDUCATION") < text.index("INTERNSHIPS")


def test_docx(config: ParserConfig) -> None:
    result = parse_document(FileType.DOCX, fixture_bytes("FIXTURE_resume.docx"), config)
    assert result.extraction_method == "python-docx"
    assert {s.section_type for s in result.sections} >= {"education", "projects", "internships"}
    assert all(s.confidence >= 0.95 for s in result.sections if s.section_type != "header")


def test_headingless_text_falls_back_to_line_classifier(config: ParserConfig) -> None:
    result = parse_document(FileType.TXT, fixture_bytes("FIXTURE_resume_no_headings.txt"), config)
    methods = {s.method for s in result.sections}
    assert "classifier" in methods
    assert {"exact", "fuzzy"}.isdisjoint(methods)
    assert "education" in {s.section_type for s in result.sections}
    # Classifier sections are unreliable, so every field they produce is flagged for review.
    assert result.items
    assert all(i.flagged for i in result.items)


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract is not installed")
def test_scanned_pdf_is_ocred(config: ParserConfig) -> None:
    result = parse_document(FileType.PDF, fixture_bytes("FIXTURE_resume_scanned.pdf"), config)
    assert result.ocr_pages == [0]
    assert result.extraction_method == "pymupdf+ocr"
    assert "EDUCATION" in result.text_masked
    assert "education" in {s.section_type for s in result.sections}
    assert_no_pii(result.text_masked)


def test_scanned_pdf_without_ocr_is_rejected_as_no_text(
    config: ParserConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_tesseract(page: object, language: str) -> list[object]:
        raise RuntimeError("tesseract missing")

    monkeypatch.setattr(extract_module, "_ocr_page", no_tesseract)
    with pytest.raises(FileRejectedError) as err:
        parse_document(FileType.PDF, fixture_bytes("FIXTURE_resume_scanned.pdf"), config)
    assert err.value.code is RejectCode.NO_TEXT


def test_pdfplumber_fallback(config: ParserConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(data: bytes, ocr_language: str = "eng") -> object:
        raise ValueError("pymupdf could not read the file")

    monkeypatch.setattr(extract_module, "extract_pdf_pymupdf", broken)
    result = parse_document(FileType.PDF, fixture_bytes("FIXTURE_resume_text.pdf"), config)
    assert result.extraction_method == "pdfplumber"
    assert "pymupdf_failed" in result.warnings
    assert "education" in {s.section_type for s in result.sections}


def test_encrypted_pdf_is_rejected(config: ParserConfig) -> None:
    data = fixture_bytes("FIXTURE_resume_encrypted.pdf")
    validate_upload("FIXTURE_resume_encrypted.pdf", data)  # passes the cheap upload checks
    with pytest.raises(FileRejectedError) as err:
        parse_document(FileType.PDF, data, config)
    assert err.value.code is RejectCode.PASSWORD_PROTECTED


def test_oversized_file_is_rejected(oversized_pdf: bytes) -> None:
    with pytest.raises(FileRejectedError) as err:
        validate_upload("FIXTURE_oversized.pdf", oversized_pdf)
    assert err.value.code is RejectCode.TOO_LARGE


def test_wrong_file_type_is_rejected() -> None:
    data = fixture_bytes("FIXTURE_wrong_type.pdf")
    with pytest.raises(FileRejectedError) as err:
        validate_upload("FIXTURE_wrong_type.pdf", data)
    assert err.value.code is RejectCode.TYPE_MISMATCH
    with pytest.raises(FileRejectedError) as err:
        validate_upload("FIXTURE_wrong_type.png", data)
    assert err.value.code is RejectCode.UNSUPPORTED_TYPE


def test_ml_service_parse_endpoint() -> None:
    with TestClient(create_ml_app()) as client:
        ok = client.post(
            "/parse?file_type=pdf",
            content=fixture_bytes("FIXTURE_resume_text.pdf"),
            headers={"Content-Type": "application/octet-stream"},
        )
        rejected = client.post(
            "/parse?file_type=pdf",
            content=fixture_bytes("FIXTURE_resume_encrypted.pdf"),
            headers={"Content-Type": "application/octet-stream"},
        )
    assert ok.status_code == 200
    assert ok.json()["parser_version"].startswith("parsing-")
    assert rejected.status_code == 422
    assert rejected.json()["code"] == "password_protected"
