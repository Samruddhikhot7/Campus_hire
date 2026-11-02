"""Parser evaluation on hand-annotated real résumés: `make parse-eval`.

    python -m ml.parsing.evaluate [--dataset data/datasets/parsing_eval]

The dataset directory is registered like any other (ml/datasets.py): a `dataset.json` manifest
whose data_file is the annotation file (docs/annotation_schema.json), plus the résumé files it
lists. The harness never creates or edits annotations. If they are missing it prints what is
needed and exits with status 2.

Metrics (per section, i.e. per item type, and per field):
  * field-level precision, recall and F1. Within one document and item type, the gold and the
    predicted (field, value) pairs are matched one to one: dates and links exactly after
    normalisation, text fields with a RapidFuzz ratio >= TEXT_MATCH_CUTOFF. List fields count
    each element. Values are compared after PII masking, as the parser stores them.
  * section detection precision, recall and F1 per section type.
  * 95% percentile bootstrap intervals, resampling documents (B = BOOTSTRAP_SAMPLES, fixed seed).
  * a count of failure types, with example document ids.
Results go to data/results/parse_eval/<timestamp>.json with the dataset fingerprint, the parser
version and the seed.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from ml.datasets import DatasetRefusedError, open_dataset, sha256_file
from ml.parsing.fields import SpacyOrgExtractor
from ml.parsing.pii import build_masker
from ml.parsing.pipeline import ParserConfig, parse_document
from ml.parsing.profile_fields import ALLOWED_FIELDS, DATE_FIELDS, ITEM_TYPES, LIST_FIELDS
from ml.parsing.schemas import PARSER_VERSION, ParseResult
from ml.parsing.validation import FileRejectedError, file_type_from_name

DEFAULT_DATASET = Path("data/datasets/parsing_eval")
RESULTS_DIR = Path("data/results/parse_eval")
SEED = 20261031
BOOTSTRAP_SAMPLES = 2000
TEXT_MATCH_CUTOFF = 90
EVAL_SECTIONS = (
    "summary",
    "education",
    "skills",
    "projects",
    "experience",
    "internships",
    "certifications",
    "achievements",
)
# Free-text descriptions of projects and internships are not annotated.
EVALUATED_FIELDS = {
    t: sorted(
        f
        for f in ALLOWED_FIELDS[t] - ({"description"} if t != "achievement" else set())
        if not f.endswith("_original")  # provenance text, not a field to score
    )
    for t in ITEM_TYPES
}

NEEDED = f"""\
No parsing annotations found, so nothing was evaluated. Nothing has been created.

What is needed (docs/parsing.md, "Evaluating the parser"):
  1. Real résumés, collected with consent, copied into {DEFAULT_DATASET}/files/
     (data/ is gitignored and never committed).
  2. {DEFAULT_DATASET}/annotations.json written by human annotators, valid against
     docs/annotation_schema.json, with "synthetic": false. The architecture plans 50
     annotated résumés.
  3. {DEFAULT_DATASET}/dataset.json registering it:
       {{"name": "parsing_eval", "synthetic": false, "data_file": "annotations.json",
         "sha256": "<sha256 of annotations.json>", "consent_basis": "<consent record>",
         "label_definition": "fields as defined in docs/annotation_schema.json"}}
Then run: make parse-eval
"""


class AnnotationError(ValueError):
    pass


# ----------------------------------------------------------------------------- loading


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise AnnotationError(message)


def check_annotations(raw: Any) -> dict[str, Any]:
    """The checks from docs/annotation_schema.json that the harness relies on."""
    _require(isinstance(raw, dict), "annotation file must be a JSON object")
    _require(raw.get("schema_version") == "1.0", "schema_version must be '1.0'")
    _require(raw.get("synthetic") is False, "annotations must declare synthetic: false")
    docs = raw.get("documents")
    _require(isinstance(docs, list) and len(docs) > 0, "documents must be a non-empty list")
    for doc in docs:
        for key in ("document_id", "file", "sha256", "annotator_id", "sections", "items"):
            _require(key in doc, f"document missing {key!r}")
        _require(not Path(doc["file"]).is_absolute(), "file must be relative")
        for section in doc["sections"]:
            _require(section in EVAL_SECTIONS, f"unknown section type {section!r}")
        for item in doc["items"]:
            item_type = item.get("item_type")
            _require(item_type in ALLOWED_FIELDS, f"unknown item_type {item_type!r}")
            unknown = set(item.get("fields", {})) - ALLOWED_FIELDS[item_type]
            _require(not unknown, f"{item_type} has fields not in the schema: {sorted(unknown)}")
    return raw


# ----------------------------------------------------------------------------- matching


def normalise(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s/.:+#-]", " ", value.lower()).split()).strip(" .,-")


def _pairs(fields: dict[str, Any], item_type: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name in EVALUATED_FIELDS[item_type]:
        value = fields.get(name)
        if value is None:
            continue
        values = value if name in LIST_FIELDS else [value]
        out.extend((name, normalise(str(v))) for v in values if str(v).strip())
    return out


def _matches(name: str, gold: str, pred: str) -> bool:
    if name in DATE_FIELDS or name == "links":
        return gold == pred
    return fuzz.ratio(gold, pred) >= TEXT_MATCH_CUTOFF


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


def match_fields(
    gold: list[tuple[str, str]], pred: list[tuple[str, str]]
) -> tuple[dict[str, Counts], list[tuple[str, str]], list[tuple[str, str]]]:
    """One-to-one matching per field name. Returns counts per field, unmatched gold, unmatched
    predictions."""
    counts: dict[str, Counts] = defaultdict(Counts)
    remaining = list(pred)
    missed = []
    for name, value in gold:
        hit = next(
            (i for i, (n, v) in enumerate(remaining) if n == name and _matches(name, value, v)),
            None,
        )
        if hit is None:
            counts[name].fn += 1
            missed.append((name, value))
        else:
            counts[name].tp += 1
            remaining.pop(hit)
    for name, _ in remaining:
        counts[name].fp += 1
    return counts, missed, remaining


# ----------------------------------------------------------------------------- per document


@dataclass
class DocumentScore:
    document_id: str
    fields: dict[str, Counts] = field(default_factory=dict)  # "item_type.field" -> counts
    sections: dict[str, Counts] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def score_document(
    doc: dict[str, Any], result: ParseResult | None, reject: str | None
) -> DocumentScore:
    score = DocumentScore(doc["document_id"])
    masker = build_masker(result.text_raw.splitlines())[0] if result else None
    gold_sections = set(doc["sections"])
    pred_sections = (
        {s.section_type for s in result.sections} & set(EVAL_SECTIONS) if result else set()
    )
    for section in EVAL_SECTIONS:
        c = Counts(
            tp=int(section in gold_sections and section in pred_sections),
            fp=int(section not in gold_sections and section in pred_sections),
            fn=int(section in gold_sections and section not in pred_sections),
        )
        score.sections[section] = c
        if c.fn:
            score.failures.append(f"section_missed:{section}")
        if c.fp:
            score.failures.append(f"section_spurious:{section}")
    if reject:
        score.failures.append(f"document_rejected:{reject}")

    for item_type in ITEM_TYPES:
        gold: list[tuple[str, str]] = []
        for item in doc["items"]:
            if item["item_type"] == item_type:
                fields = {
                    k: ([masker.mask(x) for x in v] if isinstance(v, list) else masker.mask(v))
                    if masker
                    else v
                    for k, v in item["fields"].items()
                }
                gold += _pairs(fields, item_type)
        pred: list[tuple[str, str]] = []
        if result:
            for p in result.items:
                if p.item_type == item_type:
                    values = {k: f["value"] for k, f in p.data["fields"].items()}
                    pred += _pairs(values, item_type)
        counts, missed, spurious = match_fields(gold, pred)
        pred_names = {n for n, _ in pred}
        for name, _ in missed:
            kind = "field_wrong" if name in pred_names else "field_missed"
            score.failures.append(f"{kind}:{item_type}.{name}")
        for name, _ in spurious:
            score.failures.append(f"field_spurious:{item_type}.{name}")
        for name in EVALUATED_FIELDS[item_type]:
            score.fields[f"{item_type}.{name}"] = counts.get(name, Counts())
    if result and result.ocr_pages:
        score.failures.append("info:ocr_used")
    return score


# ----------------------------------------------------------------------------- statistics


def prf(c: Counts) -> dict[str, float | None]:
    precision = c.tp / (c.tp + c.fp) if c.tp + c.fp else None
    recall = c.tp / (c.tp + c.fn) if c.tp + c.fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision is not None and recall is not None else None)
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def _total(docs: list[DocumentScore], key: str, attr: str) -> Counts:
    out = Counts()
    for d in docs:
        out.add(getattr(d, attr).get(key, Counts()))
    return out


def _section_total(docs: list[DocumentScore], item_type: str) -> Counts:
    out = Counts()
    for d in docs:
        for k, c in d.fields.items():
            if k.startswith(f"{item_type}."):
                out.add(c)
    return out


def bootstrap(
    docs: list[DocumentScore], total: Any, samples: int, seed: int
) -> dict[str, list[float] | None]:
    rng = random.Random(seed)  # noqa: S311 - reproducible resampling, not security
    draws: dict[str, list[float]] = {"precision": [], "recall": [], "f1": []}
    for _ in range(samples):
        resample = [docs[rng.randrange(len(docs))] for _ in docs]
        for metric, value in prf(total(resample)).items():
            if value is not None:
                draws[metric].append(value)
    out: dict[str, list[float] | None] = {}
    for metric, values in draws.items():
        if len(values) < samples * 0.5:
            out[metric] = None  # undefined in too many resamples to give an interval
            continue
        values.sort()
        out[metric] = [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]
    return out


def summarise(
    docs: list[DocumentScore], samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED
) -> dict[str, Any]:
    def entry(total: Any) -> dict[str, Any]:
        c = total(docs)
        return {
            **prf(c),
            "ci95": bootstrap(docs, total, samples, seed),
            "support": c.tp + c.fn,
            "predicted": c.tp + c.fp,
        }

    sections = {
        item_type: {
            "overall": entry(lambda ds, t=item_type: _section_total(ds, t)),
            "fields": {
                f: entry(lambda ds, k=f"{item_type}.{f}": _total(ds, k, "fields"))
                for f in EVALUATED_FIELDS[item_type]
            },
        }
        for item_type in ITEM_TYPES
    }
    detection = {s: entry(lambda ds, k=s: _total(ds, k, "sections")) for s in EVAL_SECTIONS}
    failures: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for d in docs:
        for failure in d.failures:
            failures[failure] += 1
            if len(examples[failure]) < 3 and d.document_id not in examples[failure]:
                examples[failure].append(d.document_id)
    return {
        "n_documents": len(docs),
        "fields_by_section": sections,
        "section_detection": detection,
        "failure_types": [
            {"type": t, "count": n, "examples": examples[t]} for t, n in failures.most_common()
        ],
    }


# ----------------------------------------------------------------------------- CLI


def _fmt(metrics: dict[str, Any], key: str) -> str:
    value = metrics[key]
    ci = metrics["ci95"][key]
    if value is None:
        return "   n/a          "
    return f"{value:5.2f} [{ci[0]:.2f}-{ci[1]:.2f}]" if ci else f"{value:5.2f} [n/a]    "


def print_report(report: dict[str, Any]) -> None:
    print(f"Parser {report['parser_version']} on {report['n_documents']} documents")
    print(f"dataset fingerprint {report['dataset_sha256']}, seed {report['seed']}")
    print("\nField-level, per section   precision         recall            F1     support")
    for item_type, data in report["fields_by_section"].items():
        rows = [("(all fields)", data["overall"]), *data["fields"].items()]
        for name, m in rows:
            label = f"{item_type:13} {name:15}"
            print(
                f"{label} {_fmt(m, 'precision')} {_fmt(m, 'recall')} {_fmt(m, 'f1')}"
                f" {m['support']:5d}"
            )
    print("\nSection detection          precision         recall            F1     support")
    for name, m in report["section_detection"].items():
        print(
            f"{name:29} {_fmt(m, 'precision')} {_fmt(m, 'recall')} {_fmt(m, 'f1')}"
            f" {m['support']:5d}"
        )
    print("\nFailure types")
    for f in report["failure_types"]:
        print(f"  {f['count']:4d}  {f['type']}  (e.g. {', '.join(f['examples'])})")


def run(dataset_dir: Path, results_dir: Path = RESULTS_DIR) -> int:
    if not (dataset_dir / "dataset.json").is_file():
        print(NEEDED)
        return 2
    try:
        dataset = open_dataset(dataset_dir)
        annotations = check_annotations(json.loads(dataset.path.read_text(encoding="utf-8")))
    except (DatasetRefusedError, AnnotationError, json.JSONDecodeError) as exc:
        print(f"Refusing to evaluate: {exc}", file=sys.stderr)
        return 2

    config = ParserConfig(orgs=SpacyOrgExtractor())
    scores = []
    for doc in annotations["documents"]:
        path = (dataset_dir / doc["file"]).resolve()
        if not path.is_relative_to(dataset_dir.resolve()) or not path.is_file():
            print(f"Refusing to evaluate: {doc['document_id']}: file not found", file=sys.stderr)
            return 2
        if sha256_file(path) != doc["sha256"]:
            print(f"Refusing to evaluate: {doc['document_id']}: sha256 mismatch", file=sys.stderr)
            return 2
        result, reject = None, None
        try:
            result = parse_document(file_type_from_name(path.name), path.read_bytes(), config)
        except FileRejectedError as exc:
            reject = exc.code.value
        scores.append(score_document(doc, result, reject))

    report = {
        "parser_version": PARSER_VERSION,
        "dataset": dataset.manifest.name,
        "dataset_sha256": dataset.manifest.sha256,
        "seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "text_match_cutoff": TEXT_MATCH_CUTOFF,
        "run_at": datetime.now(UTC).isoformat(),
        **summarise(scores),
    }
    print_report(report)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args(argv)
    return run(args.dataset)


if __name__ == "__main__":
    sys.exit(main())
