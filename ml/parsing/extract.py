"""Text extraction: PyMuPDF (pdfplumber fallback) for PDF, python-docx for DOCX, plain TXT.

PDF pages without a text layer are OCRed with Tesseract through PyMuPDF. Two-column pages are
put into reading order from block coordinates (ml/parsing/layout.py).
"""

import io
import logging
import os
import re
import unicodedata
from typing import Any

from ml.parsing.document import ExtractedDocument, Line
from ml.parsing.layout import Block, reading_order
from ml.parsing.validation import FileRejectedError, FileType, RejectCode

logger = logging.getLogger(__name__)

BULLET = "•"
_BULLET_GLYPHS = "•●▪■◦○◆◇➢➤►▸✓✔❖⦿"
_SPACES = re.compile(r"[ \t  -​  　]+")
BOLD_FLAG = 1 << 4  # PyMuPDF span flag
OCR_DPI = 300


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    chars = []
    for ch in text:
        # Icon fonts put bullets in the private-use area.
        if ch in _BULLET_GLYPHS or "" <= ch <= "":
            chars.append(BULLET)
        elif unicodedata.category(ch) == "Cc" and ch not in "\t":
            chars.append(" ")
        else:
            chars.append(ch)
    text = _SPACES.sub(" ", "".join(chars)).strip()
    # Fonts without a bullet glyph render it as a middle dot or hyphen-like sign at line start.
    if text[:1] in "·∙⋅" and text[1:2] == " ":
        text = BULLET + text[1:]
    return text


# ----------------------------------------------------------------------------- PDF


def _pymupdf_page_lines(page: Any, textpage: Any = None) -> tuple[list[Line], bool]:
    data = page.get_text("dict", textpage=textpage, sort=False)
    blocks: list[Block] = []
    payload: list[list[Line]] = []
    for raw in data["blocks"]:
        if raw.get("type") != 0:
            continue
        lines: list[Line] = []
        for raw_line in raw["lines"]:
            spans = [s for s in raw_line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = normalize_text(" ".join(s["text"] for s in spans))
            if not text:
                continue
            lines.append(
                Line(
                    text=text,
                    page=page.number,
                    bbox=tuple(raw_line["bbox"]),
                    font_size=max(s["size"] for s in spans),
                    bold=all(
                        (s["flags"] & BOLD_FLAG) or "bold" in s["font"].lower() for s in spans
                    ),
                    starts_block=not lines,
                )
            )
        if lines:
            blocks.append(Block(bbox=tuple(raw["bbox"]), index=len(payload)))
            payload.append(lines)
    ordered, two_columns = reading_order(blocks, page.rect.width)
    return [line for block in ordered for line in payload[block.index]], two_columns


def _ocr_page(page: Any, language: str) -> list[Line]:
    textpage = page.get_textpage_ocr(language=language, dpi=OCR_DPI, full=True)
    lines, _ = _pymupdf_page_lines(page, textpage=textpage)
    return lines


def extract_pdf_pymupdf(data: bytes, ocr_language: str = "eng") -> ExtractedDocument:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise FileRejectedError(RejectCode.PASSWORD_PROTECTED, "the PDF is password protected")
        result = ExtractedDocument(file_type=FileType.PDF, method="pymupdf", lines=[])
        for page in doc:
            lines, two_columns = _pymupdf_page_lines(page)
            if two_columns:
                result.two_column_pages.append(page.number)
            if not lines:
                try:
                    lines = _ocr_page(page, ocr_language)
                except RuntimeError as exc:  # Tesseract or its language data is missing
                    logger.warning("ocr unavailable", extra={"error": type(exc).__name__})
                    result.warnings.append("ocr_unavailable")
                    lines = []
                if lines:
                    result.ocr_pages.append(page.number)
            result.lines.extend(lines)
    if result.ocr_pages:
        result.method = "pymupdf+ocr"
    return result


def extract_pdf_pdfplumber(data: bytes) -> ExtractedDocument:
    import pdfplumber

    result = ExtractedDocument(file_type=FileType.PDF, method="pdfplumber", lines=[])
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for number, page in enumerate(pdf.pages):
            raw_lines = page.extract_text_lines(return_chars=True)
            blocks = [
                Block(bbox=(r["x0"], r["top"], r["x1"], r["bottom"]), index=i)
                for i, r in enumerate(raw_lines)
            ]
            ordered, two_columns = reading_order(blocks, float(page.width))
            if two_columns:
                result.two_column_pages.append(number)
            for block in ordered:
                raw = raw_lines[block.index]
                text = normalize_text(raw["text"])
                if not text:
                    continue
                chars = raw.get("chars") or []
                result.lines.append(
                    Line(
                        text=text,
                        page=number,
                        bbox=block.bbox,
                        font_size=max((c["size"] for c in chars), default=None),
                        bold=bool(chars) and all("bold" in c["fontname"].lower() for c in chars),
                    )
                )
    return result


def extract_pdf(data: bytes, ocr_language: str = "eng") -> ExtractedDocument:
    try:
        return extract_pdf_pymupdf(data, ocr_language)
    except FileRejectedError:
        raise
    except Exception as exc:  # a damaged file PyMuPDF cannot read; pdfplumber may cope
        logger.warning("pymupdf failed, trying pdfplumber", extra={"error": type(exc).__name__})
    try:
        result = extract_pdf_pdfplumber(data)
    except Exception as exc:
        raise FileRejectedError(RejectCode.CORRUPT, "the PDF could not be read") from exc
    result.warnings.append("pymupdf_failed")
    return result


# ----------------------------------------------------------------------------- DOCX


def _docx_paragraph_line(paragraph: Any, starts_block: bool) -> Line | None:
    text = normalize_text(paragraph.text)
    if not text:
        return None
    style = (paragraph.style.name or "") if paragraph.style is not None else ""
    runs = [r for r in paragraph.runs if r.text.strip()]
    style_bold = bool(paragraph.style is not None and paragraph.style.font.bold)
    bold = bool(runs) and all(r.bold or (r.bold is None and style_bold) for r in runs)
    sizes = [r.font.size.pt for r in runs if r.font.size is not None]
    return Line(
        text=text,
        font_size=max(sizes) if sizes else None,
        bold=bold,
        styled_heading=style.startswith(("Heading", "Title")),
        starts_block=starts_block,
    )


def extract_docx(data: bytes) -> ExtractedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise FileRejectedError(RejectCode.CORRUPT, "the DOCX could not be read") from exc
    result = ExtractedDocument(file_type=FileType.DOCX, method="python-docx", lines=[])
    blank_before = True

    def add(paragraph: Any) -> None:
        nonlocal blank_before
        line = _docx_paragraph_line(paragraph, blank_before)
        blank_before = line is None
        if line is not None:
            result.lines.append(line)

    # Body order, including tables; a layout table is read cell by cell, left to right.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            add(Paragraph(child, document))
        elif tag == "tbl":
            for row in Table(child, document).rows:
                for cell in row.cells:
                    blank_before = True
                    for paragraph in cell.paragraphs:
                        add(paragraph)
    return result


# ----------------------------------------------------------------------------- TXT


def extract_txt(data: bytes) -> ExtractedDocument:
    text = data.decode("utf-8-sig")
    result = ExtractedDocument(file_type=FileType.TXT, method="text", lines=[])
    blank_before = True
    for raw in text.splitlines():
        line = normalize_text(raw)
        if not line:
            blank_before = True
            continue
        result.lines.append(Line(text=line, starts_block=blank_before))
        blank_before = False
    return result


def extract(file_type: FileType, data: bytes) -> ExtractedDocument:
    if file_type is FileType.PDF:
        return extract_pdf(data, os.environ.get("TESSERACT_LANG", "eng"))
    if file_type is FileType.DOCX:
        return extract_docx(data)
    return extract_txt(data)
