"""Antivirus hook. Standard library only.

`ClamdScanner` speaks clamd's INSTREAM protocol over TCP. `DisabledScanner` is for local
development without a clamd service; `scanner_from_env` refuses it when APP_ENV=production.
"""

import os
import socket
import struct
from dataclasses import dataclass
from typing import Protocol

from ml.parsing.validation import FileRejectedError, RejectCode


@dataclass(frozen=True)
class ScanResult:
    clean: bool
    signature: str | None = None
    scanner: str = ""


class Scanner(Protocol):
    def scan(self, data: bytes) -> ScanResult: ...


class DisabledScanner:
    def scan(self, data: bytes) -> ScanResult:
        return ScanResult(clean=True, scanner="disabled")


class ClamdScanner:
    CHUNK = 64 * 1024

    def __init__(self, host: str, port: int = 3310, timeout: float = 30.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout

    def scan(self, data: bytes) -> ScanResult:
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                sock.sendall(b"zINSTREAM\0")
                for start in range(0, len(data), self.CHUNK):
                    chunk = data[start : start + self.CHUNK]
                    sock.sendall(struct.pack("!L", len(chunk)) + chunk)
                sock.sendall(struct.pack("!L", 0))
                reply = b""
                while not reply.endswith(b"\0"):
                    part = sock.recv(4096)
                    if not part:
                        break
                    reply += part
        except OSError as exc:
            raise FileRejectedError(
                RejectCode.SCAN_FAILED, f"antivirus unavailable: {type(exc).__name__}"
            ) from exc
        return parse_clamd_reply(reply.rstrip(b"\0").decode("utf-8", "replace"))


def parse_clamd_reply(text: str) -> ScanResult:
    # Replies look like "stream: OK" or "stream: Eicar-Signature FOUND".
    status = text.split(":", 1)[-1].strip()
    if status == "OK":
        return ScanResult(clean=True, scanner="clamd")
    if status.endswith("FOUND"):
        return ScanResult(
            clean=False, signature=status.removesuffix("FOUND").strip(), scanner="clamd"
        )
    raise FileRejectedError(RejectCode.SCAN_FAILED, "antivirus returned an unexpected reply")


def scanner_from_env() -> Scanner:
    backend = os.environ.get("AV_BACKEND", "disabled").lower()
    if backend == "clamd":
        return ClamdScanner(
            host=os.environ.get("CLAMD_HOST", "clamav"),
            port=int(os.environ.get("CLAMD_PORT", "3310")),
        )
    if backend == "disabled":
        if os.environ.get("APP_ENV") == "production":
            raise RuntimeError("AV_BACKEND=disabled is not allowed in production")
        return DisabledScanner()
    raise RuntimeError(f"unknown AV_BACKEND {backend!r}")


def scan_or_reject(scanner: Scanner, data: bytes) -> ScanResult:
    result = scanner.scan(data)
    if not result.clean:
        raise FileRejectedError(RejectCode.INFECTED, "the file was flagged by the antivirus scan")
    return result
