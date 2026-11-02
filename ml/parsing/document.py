"""Extraction output: lines in reading order, with the layout cues segmentation uses."""

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Line:
    text: str
    page: int = 0
    # Bounding box in PDF points; None for DOCX and TXT.
    bbox: tuple[float, float, float, float] | None = None
    font_size: float | None = None
    bold: bool = False
    # A heading style in DOCX ("Heading 1", "Title").
    styled_heading: bool = False
    # A blank line preceded this one (TXT and DOCX) or a block boundary (PDF).
    starts_block: bool = False

    def with_text(self, text: str) -> "Line":
        return replace(self, text=text)


@dataclass
class ExtractedDocument:
    file_type: str
    method: str
    lines: list[Line]
    ocr_pages: list[int] = field(default_factory=list)
    two_column_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return join_lines(self.lines)


def join_lines(lines: list[Line]) -> str:
    return "\n".join(line.text for line in lines)
