"""Lexical signal: TF-IDF cosine between résumé and posting, vocabulary fitted on résumés only.

Fitting is offline (`make similarity-fit-tfidf`, CLAUDE.md rule 3: serving has no .fit()):
the vectoriser is fitted on the masked text of a registered résumé dataset, never on postings,
optionally excluding résumés kept for evaluation (`--exclude-ids`), and saved with its
metadata. Serving loads it read-only from SIMILARITY_TFIDF_DIR. With L2-normalised vectors the
cosine is their dot product.

    python -m ml.similarity.lexical fit --dataset DIR --out DIR [--exclude-ids FILE]
"""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from ml.datasets import load_jsonl, open_dataset, sha256_file

ARTIFACT = "vectorizer.joblib"
METADATA = "metadata.json"
DEFAULT_DIR = "/srv/models/similarity/tfidf"
MASK_TOKEN = re.compile(r"\[[A-Z]+\]")  # [NAME], [EMAIL], ...: never vocabulary
VECTORIZER_PARAMS: dict[str, Any] = {
    "lowercase": True,
    "strip_accents": "unicode",
    "sublinear_tf": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.9,
    "max_features": 50_000,
    "token_pattern": r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.\-]*[a-zA-Z0-9+#]|\b[a-zA-Z]\b",
}


def clean(text: str) -> str:
    return MASK_TOKEN.sub(" ", text)


@dataclass
class TfidfLexical:
    pipeline: Pipeline
    version: str

    def cosine(self, resume_text: str, posting_text: str) -> float:
        a, b = self.pipeline.transform([clean(resume_text), clean(posting_text)])
        return float(a.multiply(b).sum())


def load_lexical(directory: str | Path) -> TfidfLexical | None:
    path = Path(directory)
    if not (path / ARTIFACT).is_file():
        return None
    meta = json.loads((path / METADATA).read_text(encoding="utf-8"))
    if sha256_file(path / ARTIFACT) != meta["artifact_sha256"]:
        raise RuntimeError(f"{path / ARTIFACT}: fingerprint does not match its metadata")
    return TfidfLexical(pipeline=joblib.load(path / ARTIFACT), version=meta["version"])


def lexical_from_env() -> TfidfLexical | None:
    return load_lexical(os.environ.get("SIMILARITY_TFIDF_DIR", DEFAULT_DIR))


def fit(dataset_dir: Path, out_dir: Path, exclude_ids: set[str]) -> dict[str, Any]:
    dataset = open_dataset(dataset_dir)  # real résumés only: refuses a synthetic dataset
    records = [r for r in load_jsonl(dataset) if r["resume_id"] not in exclude_ids]
    texts = [clean(r["text_masked"]) for r in records]
    if not texts:
        raise ValueError("no résumé texts left to fit on")
    pipeline = Pipeline([("tfidf", TfidfVectorizer(**VECTORIZER_PARAMS))])
    pipeline.fit(texts)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / ARTIFACT)
    digest = sha256_file(out_dir / ARTIFACT)
    meta = {
        "version": f"tfidf-{digest[:12]}",
        "artifact_sha256": digest,
        "fitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fitted_on": {
            "dataset": dataset.manifest.name,
            "sha256": dataset.manifest.sha256,
            "n_resumes": len(texts),
            "excluded_ids": sorted(exclude_ids),
            "resume_ids_sha256": hashlib.sha256(
                "\n".join(sorted(r["resume_id"] for r in records)).encode()
            ).hexdigest(),
        },
        "params": {k: list(v) if isinstance(v, tuple) else v for k, v in VECTORIZER_PARAMS.items()},
        "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
    }
    (out_dir / METADATA).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit the TF-IDF vectoriser on résumés only")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("fit")
    cmd.add_argument("--dataset", type=Path, default=Path("data/datasets/college_2026_curated"))
    cmd.add_argument("--out", type=Path, default=Path("data/models/similarity/tfidf"))
    cmd.add_argument("--exclude-ids", type=Path, help="file with one résumé id per line")
    args = parser.parse_args(argv)
    exclude = (
        {ln.strip() for ln in args.exclude_ids.read_text().splitlines() if ln.strip()}
        if args.exclude_ids
        else set()
    )
    meta = fit(args.dataset, args.out, exclude)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
