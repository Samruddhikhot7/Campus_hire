"""ml-service POST /parse response, as the backend reads it. Mirrors ml/parsing/schemas.py."""

from typing import Any

from pydantic import BaseModel


class ParsedSection(BaseModel):
    section_type: str
    text: str
    span_start: int
    span_end: int
    confidence: float
    method: str
    heading: str | None


class ParsedItem(BaseModel):
    item_type: str
    data: dict[str, Any]
    confidence: float
    flagged: bool


class ParseResultIn(BaseModel):
    parser_version: str
    file_type: str
    extraction_method: str
    ocr_pages: list[int]
    two_column_pages: list[int]
    language: str
    text_raw: str
    text_masked: str
    name_masked: bool
    sections: list[ParsedSection]
    items: list[ParsedItem]
    skills: list[dict[str, Any]]
    skill_matcher: str
    confidence_threshold: float
    warnings: list[str]


class ParseRejectionIn(BaseModel):
    code: str
    detail: str
