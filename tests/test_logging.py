import io
import json
import logging
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.logging import (
    JsonFormatter,
    PiiScrubFilter,
    RequestIdFilter,
    request_id_var,
    scrub_pii,
)
from app.main import create_app


@pytest.mark.parametrize(
    "text",
    [
        "contact a.b+tag@example.co.in now",
        "call +91 98765 43210",
        "call 9876543210",
        "call (020) 2345-6789",
        "call +1-415-555-0132",
    ],
)
def test_pii_is_scrubbed(text: str) -> None:
    scrubbed = scrub_pii(text)
    assert "@" not in scrubbed
    assert not any(ch.isdigit() for ch in scrubbed.split(" ", 1)[1])


@pytest.mark.parametrize(
    "text",
    [
        "took 12.5 ms",
        "status 200 for 3 items",
        "batch 2026-10-31 imported",
        "id 1b4e28ba-2fa1-11d2-883f-0016d3cca427",
        "port 5432",
    ],
)
def test_non_pii_is_left_alone(text: str) -> None:
    assert scrub_pii(text) == text


@pytest.fixture
def capture() -> Iterator[tuple[logging.Logger, io.StringIO]]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RequestIdFilter())
    handler.addFilter(PiiScrubFilter())
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("test.capture")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)
    yield logger, stream
    logger.handlers = []


def test_log_line_is_json_with_request_id_and_no_pii(
    capture: tuple[logging.Logger, io.StringIO],
) -> None:
    logger, stream = capture
    token = request_id_var.set("req-0001")
    try:
        logger.info("user %s at %s", "x@example.org", "9876543210", extra={"note": "y@z.io"})
    finally:
        request_id_var.reset(token)
    line = json.loads(stream.getvalue())
    assert line["request_id"] == "req-0001"
    assert line["message"] == "user [EMAIL] at [PHONE]"
    assert line["note"] == "[EMAIL]"


def test_exception_text_is_scrubbed(capture: tuple[logging.Logger, io.StringIO]) -> None:
    logger, stream = capture
    try:
        raise ValueError("bad row for someone@example.com")
    except ValueError:
        logger.exception("failed")
    line = json.loads(stream.getvalue())
    assert "someone@example.com" not in line["exc"]
    assert "[EMAIL]" in line["exc"]


def test_access_log_is_json_with_request_id(
    capsys: pytest.CaptureFixture[str], settings: Settings
) -> None:
    # capsys is active before create_app, so the stdout handler writes into it.
    with TestClient(create_app(settings)) as client:
        response = client.get("/healthz?email=x@example.org")
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    access = [line for line in lines if line["logger"] == "app.access"]
    assert access[-1]["request_id"] == response.headers["x-request-id"]
    assert access[-1]["status"] == 200
    assert access[-1]["path"] == "/healthz"
    assert "x@example.org" not in json.dumps(lines)
