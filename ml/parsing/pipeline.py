"""Résumé parsing pipeline: validate -> scan -> extract -> mask -> segment -> fields.

Masking happens right after extraction, so segmentation, NER and the skill matcher only ever
see text_masked. text_raw is returned for storage only (it follows the retention rule).
"""

from dataclasses import dataclass, field

from ml.parsing.antivirus import DisabledScanner, Scanner, scan_or_reject
from ml.parsing.confidence import DEFAULT_THRESHOLD
from ml.parsing.document import join_lines
from ml.parsing.extract import extract
from ml.parsing.fields import NoOrgExtractor, OrgExtractor, extract_items
from ml.parsing.pii import build_masker
from ml.parsing.schemas import (
    PARSER_VERSION,
    ParseResult,
    ProfileItemOut,
    SectionOut,
    SkillOut,
)
from ml.parsing.sections import SectionType, segment
from ml.parsing.skills import SkillMatcher, StubSkillMatcher
from ml.parsing.validation import (
    MAX_UPLOAD_BYTES,
    FileRejectedError,
    FileType,
    RejectCode,
    validate_content,
)

SKILL_SECTIONS = frozenset(
    {SectionType.SKILLS, SectionType.PROJECTS, SectionType.EXPERIENCE, SectionType.INTERNSHIPS}
)


@dataclass
class ParserConfig:
    scanner: Scanner = field(default_factory=DisabledScanner)
    orgs: OrgExtractor = field(default_factory=NoOrgExtractor)
    skills: SkillMatcher = field(default_factory=StubSkillMatcher)
    threshold: float = DEFAULT_THRESHOLD
    max_bytes: int = MAX_UPLOAD_BYTES


def guess_language(text: str) -> str:
    """'en' when nearly all letters are ASCII, else 'und' (undetermined). A heuristic only."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "und"
    ascii_share = sum(c.isascii() for c in letters) / len(letters)
    return "en" if ascii_share >= 0.9 else "und"


def _locate(haystack: str, needle: str, cursor: int) -> tuple[int, int]:
    if not needle:
        return cursor, cursor
    start = haystack.find(needle, cursor)
    if start < 0:
        start = haystack.find(needle)
    if start < 0:
        return cursor, cursor
    return start, start + len(needle)


def parse_document(
    file_type: FileType,
    data: bytes,
    config: ParserConfig,
    known_names: list[str] | None = None,
) -> ParseResult:
    """Raise FileRejectedError for files that must not be parsed; otherwise return the result."""
    validate_content(file_type, data, config.max_bytes)
    scan_or_reject(config.scanner, data)
    document = extract(file_type, data)
    if not any(line.text.strip() for line in document.lines):
        raise FileRejectedError(RejectCode.NO_TEXT, "no text could be read from the file")

    raw_lines = document.lines
    masker, name_found = build_masker([ln.text for ln in raw_lines], known_names)
    masked_lines = [ln.with_text(masker.mask(ln.text)) for ln in raw_lines]
    text_raw = join_lines(raw_lines)
    text_masked = join_lines(masked_lines)

    warnings = list(document.warnings)
    if not name_found:
        warnings.append("name_not_detected")

    sections_out: list[SectionOut] = []
    items_out: list[ProfileItemOut] = []
    skills_out: list[SkillOut] = []
    cursor = 0
    for section in segment(masked_lines):
        section_text = join_lines(section.lines)
        start, end = _locate(text_masked, section_text, cursor)
        cursor = end
        sections_out.append(
            SectionOut(
                section_type=section.section_type.value,
                text=section_text,
                span_start=start,
                span_end=end,
                confidence=section.confidence,
                method=section.method,
                heading=section.heading,
            )
        )
        item_cursor = start
        for item in extract_items(section, config.orgs, config.threshold):
            item.span = _locate(text_masked, item.text, item_cursor)
            item_cursor = item.span[1]
            items_out.append(
                ProfileItemOut(
                    item_type=item.item_type,
                    data=item.data(),
                    confidence=item.confidence,
                    flagged=item.flagged,
                )
            )
        if section.section_type in SKILL_SECTIONS:
            skills_out.extend(
                SkillOut(**vars(m)) for m in config.skills.match(section_text, section.section_type)
            )

    return ParseResult(
        parser_version=PARSER_VERSION,
        file_type=file_type.value,
        extraction_method=document.method,
        ocr_pages=document.ocr_pages,
        two_column_pages=document.two_column_pages,
        language=guess_language(text_masked),
        text_raw=text_raw,
        text_masked=text_masked,
        name_masked=name_found,
        sections=sections_out,
        items=items_out,
        skills=skills_out,
        skill_matcher=getattr(config.skills, "version", type(config.skills).__name__),
        confidence_threshold=config.threshold,
        warnings=warnings,
    )
