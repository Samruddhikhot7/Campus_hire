"""Load curated, masked dataset résumés into the database so they can be annotated and matched.

    python -m app.services.college_resumes load --dataset-name NAME < records.jsonl

`make college-resumes-load` streams data/datasets/college_2026_curated/records.jsonl into the
api container. Each record's text_masked (already masked by the college importer) is parsed by
ml-service as a .txt file, exactly like an upload, so the résumé gets sections, profile items
and taxonomy skills. Only masked text is stored: text_raw holds the masked text too, because
the unmasked original never enters the database.

The résumé's student_id is a stable uuid5 of "<dataset name>:<record id>" (there is no student
account behind a dataset record) and external_ref keeps "<dataset name>:<record id>". Loading
again skips records already present.
"""

import argparse
import hashlib
import json
import sys
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Resume
from app.db.session import get_sessionmaker
from app.services import parsing_job
from app.services.ml_client import ParseClient
from app.services.taxonomy import db_taxonomy

NAMESPACE = uuid.UUID("6f1d6c2e-3d4b-5a8e-9c0f-c011e9e2026a")


class LoadRefusedError(RuntimeError):
    pass


def student_id_for(external_ref: str) -> uuid.UUID:
    return uuid.uuid5(NAMESPACE, external_ref)


def load(
    session: Session, records: list[dict[str, Any]], dataset_name: str, client: ParseClient
) -> dict[str, int]:
    taxonomy = db_taxonomy(session)
    if taxonomy is None:
        raise LoadRefusedError("no skill taxonomy in the database: run make taxonomy-import first")
    known = set(
        session.scalars(select(Resume.external_ref).where(Resume.external_ref.is_not(None)))
    )
    counts = {"loaded": 0, "skipped_existing": 0, "rejected": 0}
    for record in records:
        ref = f"{dataset_name}:{record['resume_id']}"
        if ref in known:
            counts["skipped_existing"] += 1
            continue
        data = str(record["text_masked"]).encode("utf-8")
        outcome = client.parse("txt", data, taxonomy)
        resume = Resume(
            id=uuid.uuid4(),
            student_id=student_id_for(ref),
            file_uri=None,
            file_type="txt",
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            external_ref=ref,
        )
        session.add(resume)
        if outcome.result is None:
            resume.parse_status = "rejected"
            resume.parse_error = outcome.rejection.code if outcome.rejection else "unknown"
            counts["rejected"] += 1
        else:
            session.flush()
            parsing_job._store_result(session, resume, outcome.result)
            counts["loaded"] += 1
        session.commit()
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load curated dataset résumés from stdin")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("load")
    cmd.add_argument("--dataset-name", required=True)
    args = parser.parse_args(argv)
    records = [json.loads(line) for line in sys.stdin if line.strip()]
    try:
        with get_sessionmaker()() as session:
            counts = load(session, records, args.dataset_name, parsing_job.get_parse_client())
    except LoadRefusedError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
