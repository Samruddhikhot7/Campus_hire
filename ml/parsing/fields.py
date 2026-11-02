"""Field extraction from masked section text.

Dates and links by regular expression, organisations by spaCy NER (with keyword rules first
where they are more precise), project blocks as title + technologies. Academic values (CGPA with
its scale, 10th and 12th percentages, entrance percentile, branch, graduation year) are read from
education entries as stated on the résumé (unverified), see ml/parsing/academics.py; the student
can edit them. They are never read from any other source.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

from ml.parsing import academics
from ml.parsing.confidence import Field, score
from ml.parsing.document import Line
from ml.parsing.sections import Section, SectionType

# ----------------------------------------------------------------------------- dates, links

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_YEAR = r"(?:19|20)\d{2}"
_DATE = rf"(?:{_MONTH}\.?\s*['’]?\s*,?\s*{_YEAR}|(?:0?[1-9]|1[0-2])\s*[/.-]\s*{_YEAR}|{_YEAR})"
_PRESENT = r"(?:present|current|now|ongoing|till date|to date)"
DATE_RANGE_RE = re.compile(
    rf"(?P<start>{_DATE})\s*(?:-|–|—|to|till|until)\s*(?P<end>{_DATE}|{_PRESENT})", re.IGNORECASE
)
DATE_RE = re.compile(rf"(?<![\d.]){_DATE}(?![\d.])", re.IGNORECASE)
LINK_RE = re.compile(
    r"(?:https?://|www\.)[^\s,;)>]+"
    r"|\b(?:github\.com|gitlab\.com|bitbucket\.org|linkedin\.com|kaggle\.com|leetcode\.com|"
    r"behance\.net|medium\.com)/[^\s,;)>]*",
    re.IGNORECASE,
)


def normalize_date(text: str) -> str:
    text = text.strip().lower()
    if re.fullmatch(_PRESENT, text):
        return "present"
    year = re.search(_YEAR, text)
    if year is None:
        return text
    month_name = re.match(r"[a-z]{3}", text)
    if month_name and month_name.group(0) in _MONTHS:
        return f"{year.group(0)}-{_MONTHS[month_name.group(0)]:02d}"
    numeric = re.match(r"(0?[1-9]|1[0-2])\s*[/.-]", text)
    if numeric:
        return f"{year.group(0)}-{int(numeric.group(1)):02d}"
    return year.group(0)


@dataclass(frozen=True)
class DateSpan:
    start: str | None
    end: str | None
    raw: str


def find_dates(text: str) -> DateSpan | None:
    match = DATE_RANGE_RE.search(text)
    if match:
        return DateSpan(normalize_date(match["start"]), normalize_date(match["end"]), match[0])
    single = DATE_RE.search(text)
    if single:
        return DateSpan(None, normalize_date(single[0]), single[0])
    return None


def find_links(text: str) -> list[str]:
    return [m.rstrip(".") for m in LINK_RE.findall(text)]


# ----------------------------------------------------------------------------- organisations


class OrgExtractor(Protocol):
    def orgs(self, text: str) -> list[str]: ...


class SpacyOrgExtractor:
    """spaCy NER, run locally on masked text only."""

    def __init__(self, model: str = "en_core_web_sm") -> None:
        self.model = model

    def orgs(self, text: str) -> list[str]:
        nlp = _load_spacy(self.model)
        return [ent.text.strip() for ent in nlp(text).ents if ent.label_ == "ORG"]


@lru_cache(maxsize=2)
def _load_spacy(model: str) -> Any:
    import spacy

    return spacy.load(model, disable=["parser", "lemmatizer", "textcat"])


class NoOrgExtractor:
    def orgs(self, text: str) -> list[str]:
        return []


_INSTITUTION_RE = re.compile(
    r"\b(university|institute|college|school|vidyalaya|academy|polytechnic|iit|nit|iiit)\b",
    re.IGNORECASE,
)
# Legal-form suffixes identify a company name; the weaker words only when no role word is
# in the same segment ("Software Intern" is a role, "Fixture Software" a company).
_COMPANY_RE = re.compile(
    r"\b(pvt|private limited|ltd|limited|inc|llp|llc|corp|corporation|gmbh|plc)\b\.?",
    re.IGNORECASE,
)
_COMPANY_WEAK_RE = re.compile(
    r"\b(technologies|solutions|labs|systems|software|services|consultancy|infotech|bank|"
    r"analytics|digital|networks)\b",
    re.IGNORECASE,
)
_ROLE_RE = re.compile(
    r"\b(intern|engineer|developer|analyst|trainee|associate|consultant|designer|scientist|"
    r"lead|manager|programmer|researcher|assistant)\b",
    re.IGNORECASE,
)
PROVIDERS = (
    "Coursera",
    "Udemy",
    "NPTEL",
    "edX",
    "Google",
    "Microsoft",
    "AWS",
    "Amazon Web Services",
    "IBM",
    "Oracle",
    "Cisco",
    "Meta",
    "HackerRank",
    "LinkedIn Learning",
    "Infosys Springboard",
    "Simplilearn",
    "Great Learning",
    "Red Hat",
    "Salesforce",
    "freeCodeCamp",
    "Kaggle",
    "MongoDB",
    "NVIDIA",
    "Databricks",
    "Postman",
    "Udacity",
    "DataCamp",
    "Cisco Networking Academy",
)
_PROVIDER_RE = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in sorted(PROVIDERS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
DEGREE_RE = re.compile(
    r"\b(B\.?\s?Tech|M\.?\s?Tech|B\.?\s?E\.?(?=\s|$|,)|M\.?\s?E\.?(?=\s|$|,)|B\.?\s?Sc|M\.?\s?Sc|"
    r"BCA|MCA|MBA|B\.?\s?Com|Ph\.?\s?D|Bachelor(?:'s)?(?:\s+of\s+[A-Z][a-z]+)?|"
    r"Master(?:'s)?(?:\s+of\s+[A-Z][a-z]+)?|Diploma|HSC|SSC|Higher Secondary(?: Certificate)?|"
    r"Senior Secondary|Secondary School(?: Certificate)?|Class\s+(?:XII|X|12|10)|12th|10th)",
)
_FIELD_OF_STUDY_RE = re.compile(
    r"^\s*(?:in|of|-|–)?\s*\(?\s*([A-Z][A-Za-z&]+(?:\s+(?:and|&|of)?\s*[A-Z][A-Za-z&]+){0,5})"
)
_TECH_LABEL_RE = re.compile(
    r"^\s*(?:tech(?:nology|nologies)?\s*stack|technologies(?:\s+used)?|tools(?:\s+used)?|"
    r"built\s+with|stack|tech)\s*[:\-–]\s*(.+)$",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(r"^\s*(?:[•*\-–]|\d{1,2}[.)])\s*")
_SEPARATORS = re.compile(r"\s*(?:\||,|•|;|\s[-–—]\s)\s*")


def strip_bullet(text: str) -> str:
    return _BULLET_RE.sub("", text, count=1).strip()


def is_bullet(text: str) -> bool:
    return bool(_BULLET_RE.match(text))


def _remove(text: str, *parts: str | None) -> str:
    for part in parts:
        if part:
            text = text.replace(part, " ")
    return _SEPARATORS.sub(" | ", " ".join(text.split())).strip(" |,-–")


def _split_list(text: str) -> list[str]:
    return [p.strip(" .") for p in re.split(r"\s*[,/;|]\s*", text) if p.strip(" .")]


# ----------------------------------------------------------------------------- entries


def split_entries(lines: list[Line]) -> list[list[Line]]:
    """Split a section into entries: a non-bullet line after bullets, or after a block break,
    or a second dated header line, starts a new entry."""
    entries: list[list[Line]] = []
    for line in lines:
        bullet = is_bullet(line.text)
        if not entries:
            entries.append([line])
            continue
        current = entries[-1]
        has_bullets = any(is_bullet(ln.text) for ln in current)
        has_date = any(find_dates(ln.text) for ln in current if not is_bullet(ln.text))
        if not bullet and (
            has_bullets
            or (line.starts_block and len(current) > 0 and line.bbox is None)
            or (has_date and find_dates(line.text) is not None)
        ):
            entries.append([line])
        else:
            current.append(line)
    return entries


def split_list_entries(lines: list[Line]) -> list[list[Line]]:
    """For certifications and achievements: one entry per line; a line starting in lower case
    continues the previous one."""
    entries: list[list[Line]] = []
    for line in lines:
        text = strip_bullet(line.text)
        if entries and text[:1].islower() and not is_bullet(line.text):
            entries[-1].append(line)
        else:
            entries.append([line])
    return entries


@dataclass
class ProfileItem:
    item_type: str
    fields: dict[str, Field]
    source_section: str
    text: str  # masked entry text, used to locate the span
    kind: str | None = None
    span: tuple[int, int] | None = None

    @property
    def confidence(self) -> float:
        return min((f.confidence for f in self.fields.values()), default=0.0)

    @property
    def flagged(self) -> bool:
        return any(f.flagged for f in self.fields.values())

    def data(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "fields": {k: f.to_dict() for k, f in self.fields.items()},
            "source_section": self.source_section,
            "span": list(self.span) if self.span else None,
        }
        if self.kind:
            out["kind"] = self.kind
        return out


@dataclass
class FieldContext:
    reliability: float
    threshold: float
    orgs: OrgExtractor
    fields: dict[str, Field] = field(default_factory=dict)

    def put(self, name: str, value: Any, match_type: str) -> None:
        if value in (None, "", []):
            return
        self.fields[name] = score(value, match_type, self.reliability, self.threshold)

    def put_stated(self, name: str, stated: academics.Stated) -> None:
        """An academic value as stated on the résumé, with its original text."""
        confidence = round(stated.confidence * self.reliability, 3)
        self.fields[name] = Field(stated.value, "stated", confidence, confidence < self.threshold)
        if stated.original:
            self.fields[f"{name}_original"] = Field(
                stated.original, "stated", confidence, confidence < self.threshold
            )


def _put_dates(ctx: FieldContext, text: str) -> str | None:
    dates = find_dates(text)
    if dates is None:
        return None
    ctx.put("start", dates.start, "regex")
    ctx.put("end", dates.end, "regex")
    return dates.raw


def _header_and_bullets(entry: list[Line]) -> tuple[list[str], list[str]]:
    header = [ln.text for ln in entry if not is_bullet(ln.text)]
    bullets = [strip_bullet(ln.text) for ln in entry if is_bullet(ln.text)]
    return header, bullets


def _segment_matching(text: str, pattern: re.Pattern[str]) -> str | None:
    for segment in _SEPARATORS.split(text):
        if pattern.search(segment):
            return segment.strip(" ,")
    return None


def extract_education(entry: list[Line], ctx: FieldContext) -> None:
    header, _ = _header_and_bullets(entry)
    text = " | ".join(header) if header else " ".join(ln.text for ln in entry)
    date_raw = _put_dates(ctx, text)
    degree = DEGREE_RE.search(text)
    if degree:
        ctx.put("degree", " ".join(degree.group(0).split()), "dictionary")
        field_of_study = _FIELD_OF_STUDY_RE.match(text[degree.end() :])
        if field_of_study:
            ctx.put("field_of_study", field_of_study.group(1).strip(), "dictionary")
    institution = _segment_matching(_remove(text, date_raw), _INSTITUTION_RE)
    if institution and degree and degree.group(0) in institution:
        institution = institution.split(degree.group(0))[-1].strip(" ,in")
    if institution and _INSTITUTION_RE.search(institution):
        ctx.put("institution", institution, "dictionary")
    else:
        # spaCy sometimes tags a degree ("B.Tech") as an organisation.
        found = [o for o in ctx.orgs.orgs(text) if not DEGREE_RE.fullmatch(o.strip())]
        if found:
            ctx.put("institution", found[0], "ner")
    for name, stated in academics.from_education_text(" ".join(ln.text for ln in entry)).items():
        ctx.put_stated(name, stated)


def extract_project(entry: list[Line], ctx: FieldContext) -> None:
    header, bullets = _header_and_bullets(entry)
    all_text = "\n".join(ln.text for ln in entry)
    links = find_links(all_text)
    ctx.put("links", links, "regex")
    date_raw = _put_dates(ctx, " ".join(header) if header else all_text)

    technologies: list[str] = []
    remaining_bullets = []
    for text in [*header[1:], *bullets]:
        label = _TECH_LABEL_RE.match(text)
        if label:
            technologies.extend(_split_list(label.group(1)))
        else:
            remaining_bullets.append(text)
    if technologies:
        ctx.put("technologies", technologies, "labelled")

    first = strip_bullet(header[0] if header else entry[0].text)
    first = _remove(first, date_raw, *links)
    parenthetical = re.search(r"\(([^)]+)\)", first)
    title_part, _, tail = first.partition(" | ")
    if not technologies:
        tail_items = _split_list(tail) if tail else []
        if parenthetical and "," in parenthetical.group(1):
            tail_items = _split_list(parenthetical.group(1))
        if tail_items:
            ctx.put("technologies", tail_items, "layout")
    if parenthetical:
        title_part = title_part.replace(parenthetical.group(0), "")
    ctx.put("title", title_part.strip(" :-–|"), "layout")
    ctx.put("description", " ".join(remaining_bullets), "positional")


def extract_internship(entry: list[Line], ctx: FieldContext) -> None:
    header, bullets = _header_and_bullets(entry)
    text = " | ".join(header) if header else entry[0].text
    links = find_links("\n".join(ln.text for ln in entry))
    ctx.put("links", links, "regex")
    date_raw = _put_dates(ctx, text)
    rest = _remove(text, date_raw, *links)

    organisation = _segment_matching(rest, _COMPANY_RE) or next(
        (
            seg.strip(" ,")
            for seg in _SEPARATORS.split(rest)
            if _COMPANY_WEAK_RE.search(seg) and not _ROLE_RE.search(seg)
        ),
        None,
    )
    if organisation:
        ctx.put("organisation", organisation, "dictionary")
    else:
        found = ctx.orgs.orgs(rest)
        if found:
            organisation = found[0]
            ctx.put("organisation", organisation, "ner")
    role = _segment_matching(_remove(rest, organisation), _ROLE_RE)
    if role:
        ctx.put("role", role, "dictionary")
    else:
        leftover = _remove(rest, organisation).split(" | ")[0]
        ctx.put("role", leftover, "positional")
    ctx.put("description", " ".join(bullets), "positional")


def extract_certification(entry: list[Line], ctx: FieldContext) -> None:
    text = " ".join(strip_bullet(ln.text) for ln in entry)
    links = find_links(text)
    ctx.put("links", links, "regex")
    date_raw = _put_dates(ctx, text)
    provider = _PROVIDER_RE.search(text)
    issuer = provider.group(0) if provider else None
    if issuer:
        ctx.put("issuer", issuer, "dictionary")
    else:
        found = ctx.orgs.orgs(text)
        if found:
            issuer = found[0]
            ctx.put("issuer", issuer, "ner")
    title = _remove(text, date_raw, *links)
    if issuer:
        title = re.sub(rf"(\s*(\||by|from|-|–)\s*)?{re.escape(issuer)}", "", title).strip(" |,-–")
    ctx.put("title", title, "layout")


def extract_achievement(entry: list[Line], ctx: FieldContext) -> None:
    text = " ".join(strip_bullet(ln.text) for ln in entry)
    ctx.put("links", find_links(text), "regex")
    dates = find_dates(text)
    if dates:
        ctx.put("date", dates.end, "regex")
    ctx.put("description", text, "layout")


Extractor = Callable[[list[Line], FieldContext], None]

# section type -> (item_type, kind, splitter, extractor)
SECTION_EXTRACTORS: dict[SectionType, tuple[str, str | None, Any, Extractor]] = {
    SectionType.EDUCATION: ("education", None, split_entries, extract_education),
    SectionType.PROJECTS: ("project", None, split_entries, extract_project),
    SectionType.INTERNSHIPS: ("internship", None, split_entries, extract_internship),
    # The approved item types have no "experience"; experience entries are kept as
    # internships with kind="experience" (see docs/parsing.md).
    SectionType.EXPERIENCE: ("internship", "experience", split_entries, extract_internship),
    SectionType.CERTIFICATIONS: ("certification", None, split_list_entries, extract_certification),
    SectionType.ACHIEVEMENTS: ("achievement", None, split_list_entries, extract_achievement),
}


def extract_items(section: Section, orgs: OrgExtractor, threshold: float) -> list[ProfileItem]:
    spec = SECTION_EXTRACTORS.get(section.section_type)
    if spec is None:
        return []
    item_type, kind, splitter, extractor = spec
    items = []
    for entry in splitter(section.lines):
        ctx = FieldContext(section.confidence, threshold, orgs)
        extractor(entry, ctx)
        if ctx.fields:
            items.append(
                ProfileItem(
                    item_type=item_type,
                    fields=ctx.fields,
                    source_section=section.section_type.value,
                    text="\n".join(ln.text for ln in entry),
                    kind=kind,
                )
            )
    return items
