"""Wire format of ml-service POST /parse. The backend keeps a matching copy in
backend/app/schemas/parsing.py; PARSER_VERSION changes whenever this format or the parsing
rules change."""

from typing import Any

from pydantic import BaseModel

PARSER_VERSION = "parsing-0.1.0"


class SectionOut(BaseModel):
    section_type: str
    text: str  # masked
    span_start: int  # offsets into text_masked
    span_end: int
    confidence: float
    method: str
    heading: str | None


class ProfileItemOut(BaseModel):
    item_type: str
    data: dict[str, Any]
    confidence: float
    flagged: bool


class SkillOut(BaseModel):
    canonical_name: str
    surface: str
    evidence: str
    match_type: str
    confidence: float


class ParseResult(BaseModel):
    parser_version: str
    file_type: str
    extraction_method: str
    ocr_pages: list[int]
    two_column_pages: list[int]
    language: str
    text_raw: str
    text_masked: str
    name_masked: bool
    sections: list[SectionOut]
    items: list[ProfileItemOut]
    skills: list[SkillOut]
    skill_matcher: str
    confidence_threshold: float
    warnings: list[str]


class ParseRejection(BaseModel):
    code: str
    detail: str
