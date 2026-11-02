"""Unit tests for the parsing components, on short hand-written strings."""

import ast
import socket
import struct
import sys
import threading
from pathlib import Path

import pytest

from ml.parsing.antivirus import (
    ClamdScanner,
    DisabledScanner,
    ScanResult,
    parse_clamd_reply,
    scanner_from_env,
)
from ml.parsing.confidence import score
from ml.parsing.document import Line
from ml.parsing.fields import NoOrgExtractor, find_dates, find_links, normalize_date
from ml.parsing.layout import Block, reading_order
from ml.parsing.pii import Masker, build_masker, detect_name, mask_contacts
from ml.parsing.pipeline import ParserConfig, parse_document
from ml.parsing.profile_fields import validate_field_value
from ml.parsing.sections import SectionType, match_heading, segment
from ml.parsing.skills import StubSkillMatcher
from ml.parsing.validation import FileRejectedError, FileType, RejectCode, validate_upload
from tests.conftest import fixture_bytes

REPO = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------- validation


def test_password_protected_docx_is_rejected() -> None:
    ole = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 64
    with pytest.raises(FileRejectedError) as err:
        validate_upload("FIXTURE.docx", ole)
    assert err.value.code is RejectCode.PASSWORD_PROTECTED


@pytest.mark.parametrize(
    ("name", "data", "code"),
    [
        ("a.txt", b"", RejectCode.EMPTY),
        ("a.txt", b"FIXTURE\x00binary", RejectCode.TYPE_MISMATCH),
        ("a.txt", b"%PDF-1.7 FIXTURE", RejectCode.TYPE_MISMATCH),
        ("a.docx", b"FIXTURE plain text", RejectCode.TYPE_MISMATCH),
        ("a.exe", b"MZ FIXTURE", RejectCode.UNSUPPORTED_TYPE),
        ("noextension", b"FIXTURE", RejectCode.UNSUPPORTED_TYPE),
    ],
)
def test_validation_rejections(name: str, data: bytes, code: RejectCode) -> None:
    with pytest.raises(FileRejectedError) as err:
        validate_upload(name, data)
    assert err.value.code is code


def test_size_cap_is_exact() -> None:
    validate_upload("a.txt", b"x" * 100, max_bytes=100)
    with pytest.raises(FileRejectedError):
        validate_upload("a.txt", b"x" * 101, max_bytes=100)


@pytest.mark.parametrize(
    "module",
    ["ml/parsing/validation.py", "ml/parsing/antivirus.py", "ml/parsing/profile_fields.py"],
)
def test_modules_imported_by_the_api_use_only_the_standard_library(module: str) -> None:
    tree = ast.parse((REPO / module).read_text())
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for name in names:
            top = name.split(".")[0]
            assert top in sys.stdlib_module_names or name in {"ml.parsing.validation"}, (
                f"{module} imports {name}"
            )


# ----------------------------------------------------------------------------- antivirus


def test_clamd_reply_parsing() -> None:
    assert parse_clamd_reply("stream: OK").clean
    infected = parse_clamd_reply("stream: Eicar-Test-Signature FOUND")
    assert not infected.clean
    assert infected.signature == "Eicar-Test-Signature"
    with pytest.raises(FileRejectedError):
        parse_clamd_reply("stream: something odd")


def _fake_clamd(reply: bytes) -> tuple[int, list[bytes]]:
    """A one-connection clamd stand-in that records the streamed bytes."""
    server = socket.create_server(("127.0.0.1", 0))
    received: list[bytes] = []

    def serve() -> None:
        conn, _ = server.accept()
        with conn:
            buf = b""
            while not buf.endswith(b"\0\0\0\0"):
                buf += conn.recv(65536)
            assert buf.startswith(b"zINSTREAM\0")
            payload, rest = b"", buf[len(b"zINSTREAM\0") :]
            while True:
                (size,) = struct.unpack("!L", rest[:4])
                if size == 0:
                    break
                payload += rest[4 : 4 + size]
                rest = rest[4 + size :]
            received.append(payload)
            conn.sendall(reply + b"\0")
        server.close()

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1], received


def test_clamd_scanner_streams_file_and_reads_verdict() -> None:
    port, received = _fake_clamd(b"stream: OK")
    result = ClamdScanner("127.0.0.1", port, timeout=5).scan(b"FIXTURE" * 20000)
    assert result.clean
    assert received == [b"FIXTURE" * 20000]


def test_clamd_unreachable_is_a_scan_failure() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(FileRejectedError) as err:
        ClamdScanner("127.0.0.1", port, timeout=1).scan(b"FIXTURE")
    assert err.value.code is RejectCode.SCAN_FAILED


def test_infected_file_is_rejected_by_pipeline() -> None:
    class Infected:
        def scan(self, data: bytes) -> ScanResult:
            return ScanResult(clean=False, signature="FIXTURE-Signature", scanner="fake")

    with pytest.raises(FileRejectedError) as err:
        parse_document(
            FileType.TXT, fixture_bytes("FIXTURE_resume.txt"), ParserConfig(scanner=Infected())
        )
    assert err.value.code is RejectCode.INFECTED


def test_disabled_scanner_refused_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AV_BACKEND", "disabled")
    monkeypatch.setenv("APP_ENV", "development")
    assert isinstance(scanner_from_env(), DisabledScanner)
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError):
        scanner_from_env()


# ----------------------------------------------------------------------------- layout


def test_reading_order_two_columns_with_banner() -> None:
    blocks = [
        Block((40, 10, 560, 30), 0),  # full-width banner
        Block((40, 50, 200, 60), 1),
        Block((330, 50, 560, 60), 2),
        Block((40, 70, 200, 80), 3),
        Block((330, 75, 560, 85), 4),
    ]
    ordered, two = reading_order(blocks, 595)
    assert two
    assert [b.index for b in ordered] == [0, 1, 3, 2, 4]


def test_right_aligned_dates_stay_on_their_rows() -> None:
    blocks = [
        Block((40, 50, 250, 60), 0),
        Block((480, 50, 560, 60), 1),  # date on the same row
        Block((40, 70, 250, 80), 2),
        Block((480, 70, 560, 80), 3),
    ]
    ordered, two = reading_order(blocks, 595)
    assert not two
    assert [b.index for b in ordered] == [0, 1, 2, 3]


# ----------------------------------------------------------------------------- PII


def test_mask_contacts() -> None:
    text = "mail a.b+c@example.co.in or call +91 90000 00001 / (020) 2345-6789"
    masked = mask_contacts(text)
    assert masked == "mail [EMAIL] or call [PHONE] / [PHONE]"
    assert (
        mask_contacts("B.Tech 2021 - 2025, batch 2026-10-31")
        == "B.Tech 2021 - 2025, batch 2026-10-31"
    )


def test_name_detection_and_handles() -> None:
    lines = ["RESUME", "Ada Fixturova", "Pune"]
    assert detect_name(lines) == "Ada Fixturova"
    assert detect_name(["Name: Ada Fixturova"]) == "Ada Fixturova"
    assert detect_name(["EDUCATION", "B.Tech 2021"]) is None
    masker = Masker(["Ada Fixturova"])
    text = "ADA FIXTUROVA github.com/adafixturova linkedin.com/in/fixturova-ada ada_fixturova99"
    assert "ada" not in masker.mask(text).lower()
    assert "fixturova" not in masker.mask(text).lower()


def test_known_names_are_masked_even_if_not_detected() -> None:
    masker, found = build_masker(
        ["EDUCATION", "Worked with Fixturova"], known_names=["Ada Fixturova"]
    )
    assert found
    assert masker.mask("Worked with Fixturova") == "Worked with [NAME]"


# ----------------------------------------------------------------------------- sections


def test_heading_matching_with_layout_cues() -> None:
    exact = match_heading(Line("Work Experience"), None)
    assert exact is not None
    assert exact.section_type is SectionType.EXPERIENCE
    assert exact.match_type == "exact"
    # A misspelt heading is accepted only with a layout cue.
    assert match_heading(Line("Educaton", bold=True), None) is not None
    assert match_heading(Line("Educaton"), None) is None
    assert match_heading(Line("EDUCATON"), None) is not None  # ALL CAPS is a cue
    assert match_heading(Line("Education at a glance and much more text here"), None) is None


def test_inline_heading_and_ambiguous_labels() -> None:
    lines = [
        Line("Ada"),
        Line("Skills: Python, SQL"),
        Line("PROJECTS"),
        Line("Tracker"),
        Line("Technologies: React, Node"),
    ]
    sections = segment(lines)
    types = [s.section_type for s in sections]
    assert types == [SectionType.HEADER, SectionType.SKILLS, SectionType.PROJECTS]
    assert sections[1].lines[0].text == "Python, SQL"
    assert [ln.text for ln in sections[2].lines] == ["Tracker", "Technologies: React, Node"]


# ----------------------------------------------------------------------------- fields


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("Jun 2024 - Aug 2024", "2024-06", "2024-08"),
        ("January 2023 – Present", "2023-01", "present"),
        ("06/2022 to 09/2022", "2022-06", "2022-09"),
        ("2021 - 2025", "2021", "2025"),
        ("Sept'23 - Dec 2023", None, None),  # two-digit years are not guessed
    ],
)
def test_date_ranges(text: str, start: str | None, end: str | None) -> None:
    found = find_dates(text)
    if start is None:
        assert found is None or found.start is None
    else:
        assert found is not None
        assert (found.start, found.end) == (start, end)


def test_cgpa_is_not_a_date() -> None:
    assert find_dates("CGPA: 8.1") is None
    assert normalize_date("March 2020") == "2020-03"


def test_links() -> None:
    text = "see https://example.org/x, github.com/[NAME]/repo and www.example.com."
    assert find_links(text) == [
        "https://example.org/x",
        "github.com/[NAME]/repo",
        "www.example.com",
    ]


def test_confidence_and_flagging() -> None:
    high = score("x", "regex", 0.95, threshold=0.6)
    low = score("x", "positional", 0.45, threshold=0.6)
    assert high.confidence == 0.902
    assert not high.flagged
    assert low.flagged
    assert not score("x", "positional", 0.45, threshold=0.2).flagged  # threshold is configurable


def test_threshold_from_config_flags_fields() -> None:
    data = fixture_bytes("FIXTURE_resume.txt")
    strict = parse_document(FileType.TXT, data, ParserConfig(orgs=NoOrgExtractor(), threshold=0.99))
    lenient = parse_document(FileType.TXT, data, ParserConfig(orgs=NoOrgExtractor(), threshold=0.0))
    assert all(i.flagged for i in strict.items)
    assert not any(i.flagged for i in lenient.items)


def test_skill_matcher_stub_returns_nothing() -> None:
    assert StubSkillMatcher().match("Python, SQL", "skills") == []


def test_profile_field_validation() -> None:
    assert validate_field_value("start", "2024-06") is None
    assert validate_field_value("start", "June 2024") is not None
    assert validate_field_value("technologies", ["Python"]) is None
    assert validate_field_value("technologies", "Python") is not None
    assert validate_field_value("title", 5) is not None


def test_degree_tagged_as_org_is_not_an_institution() -> None:
    from ml.parsing.fields import FieldContext, extract_education

    class DegreeAsOrg:
        def orgs(self, text: str) -> list[str]:
            return ["B.Tech"]

    ctx = FieldContext(reliability=0.95, threshold=0.6, orgs=DegreeAsOrg())
    extract_education([Line("B.Tech in Computer Engineering, 2021 - 2025")], ctx)
    assert ctx.fields["degree"].value == "B.Tech"
    assert "institution" not in ctx.fields
