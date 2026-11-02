"""Register and curate the college résumé export (`make college-import`).

    python -m ml.curation.college_import register --source FILE --dest DIR --consent TEXT
    python -m ml.curation.college_import curate --raw DIR --out DIR --report DIR

The college export is one JSON file, {"dataset_metadata": ..., "resumes": [...]}, merged from
three source files that use different field names. Its `resume_text` is a typed-up
transcription of each résumé, not the original document, and its structured fields were
produced by a language model. Both are treated as unverified.

`register` copies the export into a dataset directory and writes its manifest (synthetic
false, SHA-256, consent basis, label definition). `curate` reads it only through
ml.datasets.open_dataset and writes:

  <out>/records.jsonl + dataset.json   one normalised, PII-masked record per résumé
  <report>/quality_report.json + .md    per-record flags, group sizes, data-gate status
  <report>/skill_counts.csv             skills by number of résumés mentioning them

Masking (CLAUDE.md rule 7, plus fields the architecture treats as sensitive or identifying):
name (the parser's Masker, seeded with every name the record gives), e-mail, phone, URLs and
profile handles, date of birth, address and location lines, roll numbers. Kept per record:
masked text, branch, years, self-reported CGPA (not verified college records), skills,
project names and technologies, counts, the UBS label and quality flags. Contact fields,
online profiles and structured descriptions are dropped.

Quality checks:
  * unsupported claims: an achievement, certification, organisation or project name whose
    content words are mostly absent from the record's own text. If the same claim is well
    supported by another record's text, it is reported as copied from that record.
  * target-employer mentions (architecture issue 12: text can leak the outcome).
  * template leftovers such as "[add ...]" or "paragraph text".
Team projects: records sharing a distinctive project name get the same `group_id`, for
StratifiedGroupKFold. Over-merging only costs folds; under-merging leaks, so the rule is loose.
"""

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.datasets import (
    MANIFEST_NAME,
    DatasetRefusedError,
    RegisteredDataset,
    load_json,
    open_dataset,
    sha256_file,
)
from ml.parsing.pii import NAME_MASK, Masker, detect_names
from ml.parsing.sections import lookup_heading

IMPORTER_VERSION = "college-import-0.1.0"
TARGET_EMPLOYER = "UBS"
LABEL_FIELD = "ubs_placed"
RAW_LABEL_DEFINITION = (
    "ubs_placed = 1: the college records the student as placed at UBS. "
    "ubs_placed = 0: not recorded as placed at UBS. This is unknown, not a confirmed "
    "negative: whether the student applied, or reached any round, is not in the data."
)

# CLAUDE.md rule 6. Reported here so the import shows at once whether prediction is possible.
GATE_MIN_POSITIVES = 150
GATE_MIN_HOLDOUT_POSITIVES = 30
GATE_MIN_POSITIVES_PER_PREDICTOR = 10

SUPPORT_MIN = 0.5  # share of a claim's content words found in its own record's text
MAX_COPY_CANDIDATES = 3  # more records holding the missing words make the source ambiguous
MIN_CLAIM_WORDS = 2
MIN_WORD_LENGTH = 3
MAX_CGPA = 10.0

DOB_MASK = "[DOB]"
LOCATION_MASK = "[LOCATION]"
HANDLE_MASK = "[HANDLE]"
URL_MASK = "[URL]"
ID_MASK = "[ID]"
HEADER_LINES = 10

URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b(?:linkedin|github|leetcode|codechef|codeforces|"
    r"geeksforgeeks|hackerrank|medium)\.com/\S*",
    re.IGNORECASE,
)
DOB_RE = re.compile(r"(?:date\s+of\s+birth|\bdob\b)\s*[:\-]?\s*[^\n]*", re.IGNORECASE)
ROLL_RE = re.compile(r"(roll\s*no\.?|enrol?lment\s*no\.?|prn)\s*[:\-]?\s*\w+", re.IGNORECASE)
LOCATION_LINE_RE = re.compile(
    r"^\s*(?:address|location|city|place)\b[^:\n]*:[^\n]*$", re.IGNORECASE | re.MULTILINE
)
HANDLE_LINE_RE = re.compile(
    r"^(\s*(?:linkedin|github|git-hub|leetcode|codechef|coadchef|codeforces|geeksforgeeks|gfg|"
    r"hackerrank|code\s*360|codestudio|coding\s+ninjas[^:]*|medium|portfolio|profile[^:\n]*|"
    r"username[^:\n]*|online\s+profile|other\s+profile[^:\n]*|additional\s+handle|"
    r"[^:\n]*\bhandle[^:\n]*|name\s+on\s+profile)\s*[:\-]\s*)(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
NAME_HANDLE_RE = re.compile(re.escape(NAME_MASK) + r"[\w.-]*\d[\w.-]*")
PIN_RE = re.compile(r"\b\d{3}\s?\d{3}\b")
PLACE_WORDS = re.compile(
    r"\b(?:maharashtra|india|karnataka|goa|jammu|kashmir|dist\.?|tal\.?|taluka|district)\b",
    re.IGNORECASE,
)
SINGLE_TOKEN_RE = re.compile(r"^[A-Za-z][\w.-]{2,39}$")
TEMPLATE_RE = re.compile(r"\[add [^\]]*\]|paragraph text", re.IGNORECASE)
WORD_RE = re.compile(r"[a-z0-9+#]+")
CGPA_RE = re.compile(r"\d+(?:\.\d+)?")

# Words that carry no evidence of who wrote a claim, including summary words the
# transcriber added around real facts ("LeetCode Problem Solving").
_STOPWORD_TEXT = """
the and for with from into using used use was were are this that winner runner first
second third rank among teams team event conducted organized organised held level
national state college engineering walchand sangli wce competition participated secured
achieved finalist round top selected certificate certification course LeetCode Problem
Solving problem solving solved coding competitive programming practice profile listed
rating star earned reported multiple specific stated provided mentioned not reaching
finals demonstrating successfully completed student chapter club developer group
association society member more than over against competing across main written resume
source noted verification report finishe percentile score
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())
# Spellings of the same thing in résumé text and in the structured fields.
SYNONYMS = {"gfg": "geeksforgeeks", "coadchef": "codechef", "exam": "examination"}
# A word in more than this share of all texts says nothing about who wrote a claim.
COMMON_WORD_SHARE = 0.25
MIN_COMMON_RECORDS = 3  # so that in a small batch a word in one or two texts stays distinctive
# Project names too common to identify a team.
GENERIC_PROJECT_KEYS = frozenset(
    {
        "portfolio",
        "portfoliowebsite",
        "personalportfolio",
        "personalwebsite",
        "expensetracker",
        "expensetrackerwebapp",
        "personalexpensetracker",
        "chatapplication",
        "chatapp",
        "passwordgenerator",
        "todolist",
        "todolistwebapp",
        "ecommerce",
        "ecommercewebsite",
        "blogwebsite",
        "amazonclone",
        "spotifyclone",
        "weatherapp",
        "jobportal",
        "urlshortener",
        "realestatewebsite",
        "smartcartsystem",
        "irrigationsystem",
        "digitalthermometer",
        "realestate",
        "personalfinance",
        "personalexpense",
        "smartcart",
        "onlineshopping",
        "hotelmanagement",
        "studentmanagement",
        "mobileapplication",
        "androidapplication",
        "webapplication",
        "webbased",
        "aipowered",
        "aibased",
        "fullstack",
        "smartindia",
        "multithreaded",
        "doctorappointment",
        "homeautomation",
        "mernstack",
        "react",
        "redux",
        "flask",
        "android",
        "java",
        "python",
        "javascript",
        "nodejs",
        "mongodb",
        "mysql",
        "crud",
        "jwtbased",
        "realtime",
        "websitefor",
        "lpc2138",
        "arduino",
        "esp32",
        "raspberrypi",
    }
)
MIN_PROJECT_KEY_LENGTH = 5
MAX_PROJECT_KEY_RECORDS = 6
BRANCHES = (
    ("computer", "CSE"),
    ("cse", "CSE"),
    ("information", "IT"),
    ("electronic", "Electronics"),
)


# ------------------------------------------------------------------ helpers


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _first(item: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if item.get(key) not in (None, ""):
            return item[key]
    return None


def _year(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    match = re.search(r"(19|20)\d{2}", str(value or ""))
    return int(match.group(0)) if match else None


def _stem(word: str) -> str:
    word = SYNONYMS.get(word, word)
    return word[:-1] if len(word) > MIN_WORD_LENGTH + 1 and word.endswith("s") else word


def _words(text: str) -> set[str]:
    return {
        _stem(w.rstrip("+"))
        for w in WORD_RE.findall(text.lower())
        if len(w.rstrip("+")) >= MIN_WORD_LENGTH and w.rstrip("+") not in STOPWORDS
    }


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


CODED_TOKEN_RE = re.compile(r"\(([^)]+)\)|\b([A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*|\w+-\w+)\b")


def project_keys(name: str) -> set[str]:
    """Keys under which teammates' differently worded names for one project can meet.

    The head before a subtitle ("CrowdSync – Smart Bus..."), coined tokens in the name
    ("W-SAFE", "(Gestura)", "HIRE.me" style CamelCase or capitals) and the first two words
    ("Women Safety App" / "Women safety application").
    """
    head = re.split(r"[:–—|(]| - ", name, maxsplit=1)[0]
    keys = {_key(head)}
    for match in CODED_TOKEN_RE.finditer(name):
        keys.add(_key(match.group(1) or match.group(2)))
    words = head.split()
    if len(words) >= 3:
        keys.add(_key(" ".join(words[:2])))
    return {k for k in keys if len(k) >= MIN_PROJECT_KEY_LENGTH and k not in GENERIC_PROJECT_KEYS}


def _claim_texts(record: dict[str, Any]) -> list[tuple[str, str]]:
    """(kind, text) for the structured claims checked against the record's own text."""
    claims: list[tuple[str, str]] = []
    for item in record.get("achievements") or []:
        text = item if isinstance(item, str) else _text(_first(item, "title", "description"))
        if text:
            claims.append(("achievement", text))
    for item in record.get("certifications") or []:
        text = (
            item
            if isinstance(item, str)
            else _text(_first(item, "name", "certification_name", "title"))
        )
        if text:
            claims.append(("certification", text))
    for key in ("experience", "internships"):
        for item in record.get(key) or []:
            if isinstance(item, dict):
                org = _text(_first(item, "organization", "company", "organisation"))
                if org:
                    claims.append((key, org))
    for item in record.get("projects") or []:
        if isinstance(item, dict):
            name = _text(_first(item, "project_name", "name", "title"))
            if name:
                claims.append(("project", name))
    return claims


# ------------------------------------------------------------------ masking


def record_names(record: dict[str, Any], text: str) -> list[str]:
    names: list[str] = []
    for section in ("contact", "profile"):
        value = record.get(section)
        if isinstance(value, dict) and _text(value.get("full_name")):
            names.append(_text(value["full_name"]))
    names.extend(detect_names(text.splitlines()))
    # "Name: ..." lines in declarations often carry the full name with a middle name.
    names.extend(
        m.group(1).strip()
        for m in re.finditer(r"(?im)^\s*(?:name(?:\s+in\s+declaration)?)\s*:\s*([^\n]+)$", text)
    )
    return [n.strip("()., ") for n in names if n.strip("()., ")]


def _mask_header(text: str) -> str:
    """Location and bare handle lines appear in the contact block above the first heading."""
    lines = text.splitlines()
    for i, line in enumerate(lines[:HEADER_LINES]):
        stripped = line.strip()
        if lookup_heading(stripped):
            break
        if not stripped or stripped.startswith("["):
            continue
        if PIN_RE.search(stripped) or PLACE_WORDS.search(stripped):
            lines[i] = LOCATION_MASK
        elif i > 0 and SINGLE_TOKEN_RE.match(stripped) and not stripped.isupper():
            lines[i] = HANDLE_MASK
    return "\n".join(lines)


def mask_text(text: str, names: list[str]) -> str:
    text = URL_RE.sub(URL_MASK, text)
    text = DOB_RE.sub(DOB_MASK, text)
    text = ROLL_RE.sub(lambda m: f"{m.group(1)}: {ID_MASK}", text)
    text = HANDLE_LINE_RE.sub(lambda m: m.group(1) + HANDLE_MASK, text)
    text = LOCATION_LINE_RE.sub(LOCATION_MASK, text)
    text = Masker(names=names).mask(text)
    # A handle built from the name keeps its suffix ("[NAME]-581277251"): mask it whole.
    text = NAME_HANDLE_RE.sub(HANDLE_MASK, text)
    return _mask_header(text)


# ------------------------------------------------------------------ normalisation


@dataclass
class Normalised:
    record: dict[str, Any]
    flags: list[str] = field(default_factory=list)


def _degree(record: dict[str, Any]) -> dict[str, Any]:
    for item in record.get("education") or []:
        if not isinstance(item, dict):
            continue
        qual = str(_first(item, "qualification", "degree") or "").lower()
        if "tech" in qual or "bachelor" in qual:
            return item
    return {}


def _branch(field_of_study: str) -> str:
    low = field_of_study.lower()
    for needle, branch in BRANCHES:
        if needle in low:
            return branch
    return "unknown"


def _cgpa(item: dict[str, Any]) -> float | None:
    raw = _first(item, "grade_value", "grade", "cgpa_or_percentage")
    if raw is None:
        return None
    match = CGPA_RE.search(str(raw))
    if not match:
        return None
    value = float(match.group(0))
    return value if 0 < value <= MAX_CGPA else None


def _skills(record: dict[str, Any]) -> list[str]:
    skills = record.get("skills")
    raw = skills.get("all_skills") if isinstance(skills, dict) else None
    seen: dict[str, None] = {}
    for skill in raw or []:
        if isinstance(skill, str) and skill.strip():
            seen.setdefault(normalise_skill(skill), None)
    return sorted(seen)


def normalise_skill(skill: str) -> str:
    """Spelling-level normalisation only. Aliases and canonical names are the taxonomy's job."""
    skill = skill.strip().lower()
    skill = re.sub(r"\s*\((?:basic|basics|novice|beginner|intermediate|advanced)\)", "", skill)
    return re.sub(r"\s+", " ", skill.strip())


def _projects(record: dict[str, Any], masker: Masker) -> list[dict[str, Any]]:
    out = []
    for item in record.get("projects") or []:
        if not isinstance(item, dict):
            continue
        name = _text(_first(item, "project_name", "name", "title"))
        tech = item.get("technologies") or []
        out.append(
            {
                "name": masker.mask(name),
                "technologies": sorted({normalise_skill(t) for t in tech if isinstance(t, str)}),
            }
        )
    return out


def _internship_count(record: dict[str, Any]) -> int:
    orgs: set[str] = set()
    for item in record.get("internships") or []:
        if isinstance(item, dict):
            orgs.add(_text(_first(item, "organization", "company")).lower() or str(len(orgs)))
    for item in record.get("experience") or []:
        if isinstance(item, dict) and "intern" in str(item.get("experience_type", "")).lower():
            orgs.add(_text(_first(item, "organization", "company")).lower() or str(len(orgs)))
    return len(orgs)


def normalise(record: dict[str, Any]) -> Normalised:
    text = _text(record.get("resume_text"))
    names = record_names(record, text)
    masker = Masker(names=names)
    flags: list[str] = []
    if not names:
        flags.append("name_not_found")
    if DOB_RE.search(text):
        flags.append("dob_present_masked")
    if TEMPLATE_RE.search(json.dumps(record)):
        flags.append("template_leftover")
    if re.search(rf"\b{TARGET_EMPLOYER}\b", text):
        flags.append("mentions_target_employer")
    degree = _degree(record)
    field_of_study = _text(degree.get("field_of_study"))
    label = record.get(LABEL_FIELD)
    out = {
        "resume_id": record["resume_id"],
        "text_masked": mask_text(text, names),
        "branch": _branch(field_of_study),
        "field_of_study": field_of_study,
        "start_year": _year(_first(degree, "start_year", "start_date")),
        "end_year": _year(_first(degree, "end_year", "end_date")),
        "cgpa_self_reported": _cgpa(degree),
        "skills": _skills(record),
        "projects": _projects(record, masker),
        "n_projects": len(record.get("projects") or []),
        "n_internships": _internship_count(record),
        "n_certifications": len(record.get("certifications") or []),
        "n_achievements": len(record.get("achievements") or []),
        LABEL_FIELD: label if label in (0, 1) else None,
    }
    if out[LABEL_FIELD] is None:
        flags.append("label_missing")
    if out["branch"] == "unknown":
        flags.append("branch_unknown")
    return Normalised(record=out, flags=flags)


# ------------------------------------------------------------------ checks


def check_claims(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Unsupported structured claims per record id, with the record they seem copied from."""
    vocab = {r["resume_id"]: _words(_text(r.get("resume_text"))) for r in records}
    doc_freq = Counter(w for words in vocab.values() for w in words)
    floor = max(COMMON_WORD_SHARE * len(records), MIN_COMMON_RECORDS)
    common = {w for w, n in doc_freq.items() if n >= floor}
    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        rid = record["resume_id"]
        for kind, claim in _claim_texts(record):
            words = _words(claim) - common
            if len(words) < MIN_CLAIM_WORDS:
                continue
            support = len(words & vocab[rid]) / len(words)
            if support >= SUPPORT_MIN:
                continue
            missing = words - vocab[rid]
            candidates = sorted(
                other
                for other, other_vocab in vocab.items()
                if other != rid and len(missing) >= MIN_CLAIM_WORDS and missing <= other_vocab
            )
            copied = 0 < len(candidates) <= MAX_COPY_CANDIDATES
            found[rid].append(
                {
                    "kind": kind,
                    "missing_words": sorted(missing),
                    "own_support": round(support, 2),
                    "copied_from": candidates if copied else [],
                    "source_ambiguous": len(candidates) > MAX_COPY_CANDIDATES,
                }
            )
    return dict(found)


def project_groups(normalised: list[dict[str, Any]]) -> dict[str, str]:
    """Union records that share a distinctive project name; returns resume_id -> group_id."""
    parent = {r["resume_id"]: r["resume_id"] for r in normalised}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_key: dict[str, list[str]] = defaultdict(list)
    for r in normalised:
        for p in r["projects"]:
            for key in project_keys(p["name"]):
                by_key[key].append(r["resume_id"])
    for ids in by_key.values():
        if len(set(ids)) > MAX_PROJECT_KEY_RECORDS:
            continue  # a common phrase ("Smart India", "AI Powered"), not one team's project
        for other in ids[1:]:
            parent[find(other)] = find(ids[0])
    roots = sorted({find(x) for x in parent})
    group_of_root = {root: f"G{i + 1:03d}" for i, root in enumerate(roots)}
    return {rid: group_of_root[find(rid)] for rid in sorted(parent)}


def gate_status(positives: int) -> dict[str, Any]:
    reasons = []
    if positives < GATE_MIN_POSITIVES:
        reasons.append(f"{positives} positives overall, gate needs {GATE_MIN_POSITIVES}")
    if positives < GATE_MIN_HOLDOUT_POSITIVES:
        reasons.append(
            f"a hold-out cannot hold {GATE_MIN_HOLDOUT_POSITIVES} positives out of {positives}"
        )
    return {
        "passed": not reasons,
        "positives": positives,
        "max_predictors_at_10_per_positive": positives // GATE_MIN_POSITIVES_PER_PREDICTOR,
        "reasons": reasons,
    }


# ------------------------------------------------------------------ commands


def write_manifest(directory: Path, data_file: str, **fields: Any) -> None:
    manifest = {
        "synthetic": False,
        "data_file": data_file,
        "sha256": sha256_file(directory / data_file),
        **fields,
    }
    (directory / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def register(source: Path, dest: Path, consent_basis: str, name: str) -> RegisteredDataset:
    if not consent_basis.strip():
        raise DatasetRefusedError("a consent basis is required to register real data")
    dest.mkdir(parents=True, exist_ok=True)
    data_file = source.name
    shutil.copyfile(source, dest / data_file)
    (dest / data_file).chmod(0o600)
    write_manifest(
        dest,
        data_file,
        name=name,
        consent_basis=consent_basis,
        label_definition=RAW_LABEL_DEFINITION,
        description=(
            "College export; resume_text is a transcription and structured fields were made by "
            "a language model. Unmasked: contains names, contacts and dates of birth."
        ),
        registered_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return open_dataset(dest)


def curate(raw_dir: Path, out_dir: Path, report_dir: Path) -> dict[str, Any]:
    raw = open_dataset(raw_dir)
    payload = load_json(raw)
    records = payload.get("resumes") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise DatasetRefusedError("expected {'resumes': [...]} with at least one record")
    ids = [r.get("resume_id") for r in records]
    if len(set(ids)) != len(ids) or None in ids:
        raise DatasetRefusedError("resume_id values must be present and unique")

    normalised = [normalise(r) for r in records]
    claims = check_claims(records)
    groups = project_groups([n.record for n in normalised])
    for n in normalised:
        rid = n.record["resume_id"]
        n.record["group_id"] = groups[rid]
        bad = claims.get(rid, [])
        n.record["unsupported_claims"] = bad
        if any(c["copied_from"] for c in bad):
            n.flags.append("claims_copied_from_other_record")
        elif bad:
            n.flags.append("unsupported_claims")
        n.record["quality_flags"] = sorted(set(n.flags))

    out_dir.mkdir(parents=True, exist_ok=True)
    data_file = "records.jsonl"
    with (out_dir / data_file).open("w", encoding="utf-8") as fh:
        for n in sorted(normalised, key=lambda x: x.record["resume_id"]):
            fh.write(json.dumps(n.record, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / data_file).chmod(0o600)
    write_manifest(
        out_dir,
        data_file,
        name=f"{raw.manifest.name}_curated",
        consent_basis=raw.manifest.consent_basis,
        label_definition=raw.manifest.label_definition,
        derived_from={"name": raw.manifest.name, "sha256": raw.manifest.sha256},
        importer_version=IMPORTER_VERSION,
        description=(
            "PII-masked, normalised records. cgpa_self_reported comes from the résumé, not from "
            "verified college records. group_id keeps team projects together for splitting."
        ),
    )

    report = build_report(raw, normalised, groups)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (report_dir / "quality_report.md").write_text(report_markdown(report), encoding="utf-8")
    write_skill_counts(report_dir / "skill_counts.csv", [n.record for n in normalised])
    return report


def build_report(
    raw: RegisteredDataset, normalised: list[Normalised], groups: dict[str, str]
) -> dict[str, Any]:
    recs = [n.record for n in normalised]
    positives = sum(r[LABEL_FIELD] == 1 for r in recs)
    flag_counts = Counter(f for r in recs for f in r["quality_flags"])
    group_sizes = Counter(groups.values())
    multi = {g: sorted(r for r, gg in groups.items() if gg == g) for g, s in group_sizes.items()}
    multi = {g: ids for g, ids in multi.items() if len(ids) > 1}
    return {
        "dataset": raw.manifest.name,
        "source_sha256": raw.manifest.sha256,
        "importer_version": IMPORTER_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_records": len(recs),
        "label": {
            "field": LABEL_FIELD,
            "positives": positives,
            "positive_ids": sorted(r["resume_id"] for r in recs if r[LABEL_FIELD] == 1),
            "definition": raw.manifest.label_definition,
        },
        "data_gate": gate_status(positives),
        "branches": dict(sorted(Counter(r["branch"] for r in recs).items())),
        "end_years": dict(sorted(Counter(str(r["end_year"]) for r in recs).items())),
        "cgpa_missing": sum(r["cgpa_self_reported"] is None for r in recs),
        "flag_counts": dict(sorted(flag_counts.items())),
        "flagged_records": {
            r["resume_id"]: {
                "flags": r["quality_flags"],
                "unsupported_claims": r["unsupported_claims"],
            }
            for r in recs
            if r["quality_flags"]
        },
        "groups": {
            "n_groups": len(group_sizes),
            "n_records_in_shared_groups": sum(len(v) for v in multi.values()),
            "shared_groups": multi,
        },
    }


def report_markdown(report: dict[str, Any]) -> str:
    gate = report["data_gate"]
    lines = [
        f"# Import report: {report['dataset']}",
        "",
        f"Source SHA-256 `{report['source_sha256']}`, {report['importer_version']}, "
        f"{report['generated_at']}.",
        "",
        f"- Records: {report['n_records']}",
        f"- Positives ({report['label']['field']}): {report['label']['positives']} "
        f"({', '.join(report['label']['positive_ids'])})",
        f"- Data gate: {'PASSED' if gate['passed'] else 'FAILED'}"
        + (": " + "; ".join(gate["reasons"]) if gate["reasons"] else ""),
        f"- Branches: {report['branches']}",
        f"- Graduation years: {report['end_years']}",
        f"- CGPA missing: {report['cgpa_missing']}",
        f"- Team-project groups: {report['groups']['n_groups']} groups; "
        f"{report['groups']['n_records_in_shared_groups']} records share a group",
        "",
        "## Flags",
        "",
        "| Flag | Records |",
        "| --- | --- |",
    ]
    lines += [f"| {flag} | {n} |" for flag, n in report["flag_counts"].items()]
    lines += [
        "",
        "## Claims copied from another record",
        "",
        "Words of the claim missing from the record's own text, found together in at most "
        f"{MAX_COPY_CANDIDATES} other records (listed). Kept in the record; review by hand.",
        "",
        "| Record | Kind | Candidate sources |",
    ]
    lines += ["| --- | --- | --- |"]
    for rid, info in report["flagged_records"].items():
        for claim in info["unsupported_claims"]:
            if claim["copied_from"]:
                lines.append(f"| {rid} | {claim['kind']} | {', '.join(claim['copied_from'])} |")
    lines += ["", "## Shared team-project groups", ""]
    lines += [f"- {g}: {', '.join(ids)}" for g, ids in report["groups"]["shared_groups"].items()]
    return "\n".join(lines) + "\n"


def write_skill_counts(path: Path, records: list[dict[str, Any]]) -> None:
    counts = Counter(s for r in records for s in r["skills"])
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["skill", "n_resumes"])
        for skill, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            writer.writerow([skill, n])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register", help="copy an export into a dataset directory")
    reg.add_argument("--source", type=Path, required=True)
    reg.add_argument("--dest", type=Path, required=True)
    reg.add_argument("--consent", required=True, help="who consented, to what, when")
    reg.add_argument("--name", default="college_2026_resumes")
    cur = sub.add_parser("curate", help="normalise, mask and check a registered export")
    cur.add_argument("--raw", type=Path, required=True)
    cur.add_argument("--out", type=Path, required=True)
    cur.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "register":
            dataset = register(args.source, args.dest, args.consent, args.name)
            print(f"registered {dataset.manifest.name} sha256={dataset.manifest.sha256}")
        else:
            report = curate(args.raw, args.out, args.report)
            print(report_markdown(report))
    except DatasetRefusedError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
