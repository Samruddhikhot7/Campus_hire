"""Regenerate the hand-written FIXTURE files in this folder: python tests/fixtures/make_fixtures.py

Every file is tiny, names an obviously invented person ("Ada Fixturova"), and carries the word
FIXTURE. They exist only to exercise code paths; no number from them is ever reported. The
oversized-file fixture is produced at test time (tests/conftest.py) so no 5 MB file is
committed.
"""

import io
from pathlib import Path

import docx
import pymupdf

HERE = Path(__file__).resolve().parent

HEADER = [
    "Ada Fixturova",
    "ada.fixturova@example.com | +91 90000 00001 | linkedin.com/in/ada-fixturova",
]
SECTIONS: list[tuple[str, list[str]]] = [
    (
        "EDUCATION",
        [
            "B.Tech in Computer Engineering, Fixture Institute of Technology, 2021 - 2025",
            "CGPA: 8.1",
        ],
    ),
    ("SKILLS", ["Python, SQL, React"]),
    (
        "PROJECTS",
        [
            "Fixture Tracker | Python, Flask",
            "• Built a FIXTURE demo tracker. github.com/adafixturova/tracker",
        ],
    ),
    (
        "INTERNSHIPS",
        [
            "Software Intern, Fixture Labs Pvt Ltd, Jun 2024 - Aug 2024",
            "• Wrote FIXTURE unit tests.",
        ],
    ),
    ("CERTIFICATIONS", ["FIXTURE Cloud Basics - Coursera, 2023"]),
    ("ACHIEVEMENTS", ["Finalist, FIXTURE Hackathon 2024"]),
]
FOOTER = "FIXTURE: hand-written test file, not a real person."


def write_lines(page: pymupdf.Page, x: float, y: float, entries: list[tuple[str, bool]]) -> float:
    for text, bold in entries:
        page.insert_text(
            (x, y), text, fontname="hebo" if bold else "helv", fontsize=11 if bold else 9
        )
        y += 16 if bold else 13
    return y


def single_column_entries() -> list[tuple[str, bool]]:
    entries = [(HEADER[0], True), (HEADER[1], False)]
    for heading, lines in SECTIONS:
        entries.append((heading, True))
        entries.extend((line, False) for line in lines)
    entries.append((FOOTER, False))
    return entries


def text_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    write_lines(page, 50, 60, single_column_entries())
    return doc.tobytes(garbage=4, deflate=True)


def two_column_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()  # 595 x 842
    write_lines(page, 50, 50, [(HEADER[0], True), (HEADER[1], False)])
    left = dict(SECTIONS[1:2] + SECTIONS[4:5])  # SKILLS, CERTIFICATIONS
    right = dict(SECTIONS[0:1] + SECTIONS[2:4])  # EDUCATION, PROJECTS, INTERNSHIPS
    y = 100.0
    for heading, lines in left.items():
        y = write_lines(page, 40, y, [(heading, True), *((ln[:28], False) for ln in lines)]) + 10
    y = 100.0
    for heading, lines in right.items():
        # Shortened lines keep the right column clear of the gutter.
        y = write_lines(page, 330, y, [(heading, True), *((ln[:40], False) for ln in lines)]) + 10
    write_lines(page, 50, 800, [(FOOTER, False)])
    return doc.tobytes(garbage=4, deflate=True)


def scanned_pdf() -> bytes:
    """A page that is only an image of text: no text layer, so it must be OCRed."""
    source = pymupdf.open()
    page = source.new_page(width=420, height=300)
    write_lines(
        page,
        30,
        40,
        [
            ("Ada Fixturova", True),
            ("EDUCATION", True),
            ("B.Tech in Computer Engineering", False),
            ("SKILLS", True),
            ("Python, SQL", False),
            ("FIXTURE scanned test page", False),
        ],
    )
    pixmap = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
    out = pymupdf.open()
    target = out.new_page(width=420, height=300)
    target.insert_image(target.rect, stream=pixmap.tobytes("png"))
    return out.tobytes(garbage=4, deflate=True)


def encrypted_pdf() -> bytes:
    doc = pymupdf.open(stream=text_pdf(), filetype="pdf")
    aes_256: int = getattr(pymupdf, "PDF_ENCRYPT_AES_256")  # noqa: B009 - not in the stubs
    return doc.tobytes(encryption=aes_256, user_pw="fixture", owner_pw="fixture-owner")


def docx_file() -> bytes:
    document = docx.Document()
    for line in HEADER:
        document.add_paragraph(line)
    for heading, lines in SECTIONS:
        document.add_heading(heading.title(), level=1)
        for line in lines:
            document.add_paragraph(line)
    document.add_paragraph(FOOTER)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def txt_file() -> bytes:
    out = [*HEADER, ""]
    for heading, lines in SECTIONS:
        out += [heading, *lines, ""]
    out.append(FOOTER)
    return ("\n".join(out) + "\n").encode()


def no_headings_txt() -> bytes:
    """Same facts with every heading removed: exercises the line-classifier fallback."""
    out = [*HEADER, ""]
    for _, lines in SECTIONS:
        out += [*lines, ""]
    out.append(FOOTER)
    return ("\n".join(out) + "\n").encode()


# A PNG signature and header: an image renamed to .pdf.
WRONG_TYPE = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"FIXTURE not a pdf\n"


FILES = {
    "FIXTURE_resume_text.pdf": text_pdf,
    "FIXTURE_resume_two_column.pdf": two_column_pdf,
    "FIXTURE_resume_scanned.pdf": scanned_pdf,
    "FIXTURE_resume_encrypted.pdf": encrypted_pdf,
    "FIXTURE_resume.docx": docx_file,
    "FIXTURE_resume.txt": txt_file,
    "FIXTURE_resume_no_headings.txt": no_headings_txt,
    "FIXTURE_wrong_type.pdf": lambda: WRONG_TYPE,
}


def main() -> None:
    for name, build in FILES.items():
        data = build()
        (HERE / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes")


if __name__ == "__main__":
    main()
