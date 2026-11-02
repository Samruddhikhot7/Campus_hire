"""Upload safety checks: extension, magic bytes, size cap, password-protected DOCX.

Standard library only: the API imports this module for early rejection, and the API image does
not install the parsing libraries. ml-service runs the same checks again, then rejects PDFs that
need a password (PyMuPDF, in ml/parsing/extract.py) and runs the antivirus hook.
"""

import io
import zipfile
from dataclasses import dataclass
from enum import StrEnum

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
# Upper bound on the uncompressed size of a DOCX, against zip bombs.
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"
# Password-protected Office files are OLE compound documents, not zip archives.
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
# Formats that must never be accepted as text.
_BINARY_MAGICS = (PDF_MAGIC, ZIP_MAGIC, OLE_MAGIC, b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"MZ")


class FileType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class RejectCode(StrEnum):
    EMPTY = "empty_file"
    TOO_LARGE = "file_too_large"
    UNSUPPORTED_TYPE = "unsupported_file_type"
    TYPE_MISMATCH = "content_does_not_match_extension"
    PASSWORD_PROTECTED = "password_protected"  # noqa: S105 - an error code
    CORRUPT = "corrupt_file"
    INFECTED = "malware_detected"
    SCAN_FAILED = "antivirus_scan_failed"
    NO_TEXT = "no_text_found"


class FileRejectedError(ValueError):
    def __init__(self, code: RejectCode, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class ValidatedFile:
    file_type: FileType
    size: int


EXTENSIONS = {".pdf": FileType.PDF, ".docx": FileType.DOCX, ".txt": FileType.TXT}


def file_type_from_name(filename: str) -> FileType:
    dot = filename.rfind(".")
    ext = filename[dot:].lower() if dot >= 0 else ""
    try:
        return EXTENSIONS[ext]
    except KeyError:
        raise FileRejectedError(
            RejectCode.UNSUPPORTED_TYPE, "only .pdf, .docx and .txt files are accepted"
        ) from None


def _check_docx(data: bytes) -> None:
    if data.startswith(OLE_MAGIC):
        raise FileRejectedError(RejectCode.PASSWORD_PROTECTED, "the document is password protected")
    if not data.startswith(ZIP_MAGIC):
        raise FileRejectedError(RejectCode.TYPE_MISMATCH, "the file is not a DOCX document")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            total = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile:
        raise FileRejectedError(RejectCode.CORRUPT, "the DOCX archive is damaged") from None
    if "word/document.xml" not in names:
        raise FileRejectedError(RejectCode.TYPE_MISMATCH, "the file is not a DOCX document")
    if total > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise FileRejectedError(RejectCode.TOO_LARGE, "the DOCX expands beyond the size limit")


def _check_txt(data: bytes) -> None:
    if data.startswith(_BINARY_MAGICS) or b"\x00" in data:
        raise FileRejectedError(RejectCode.TYPE_MISMATCH, "the file is not plain text")
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FileRejectedError(RejectCode.TYPE_MISMATCH, "text must be UTF-8 encoded") from None


def validate_upload(filename: str, data: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> ValidatedFile:
    """Raise FileRejectedError unless the file is a supported, unprotected type within the cap."""
    return validate_content(file_type_from_name(filename), data, max_bytes)


def validate_content(
    file_type: FileType, data: bytes, max_bytes: int = MAX_UPLOAD_BYTES
) -> ValidatedFile:
    size = len(data)
    if size == 0:
        raise FileRejectedError(RejectCode.EMPTY, "the file is empty")
    if size > max_bytes:
        raise FileRejectedError(
            RejectCode.TOO_LARGE, f"the file is larger than {max_bytes // (1024 * 1024)} MB"
        )
    if file_type is FileType.PDF:
        if not data.startswith(PDF_MAGIC):
            raise FileRejectedError(RejectCode.TYPE_MISMATCH, "the file is not a PDF")
    elif file_type is FileType.DOCX:
        _check_docx(data)
    else:
        _check_txt(data)
    return ValidatedFile(file_type=file_type, size=size)
