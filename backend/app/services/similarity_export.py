"""Export similarity scores for validation: `make similarity-export`.

    python -m app.services.similarity_export [--out FILE]   (default: stdout)

One JSON line per (resume, posting version): the latest succeeded result, with the three signal
scores, the combined score and the model version. ids only, no text. The validation harness
(ml/similarity/validate.py) joins these with human ratings, whose posting_id is the posting
version id.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import SimilarityResult
from app.db.session import get_sessionmaker


def rows(session: Session) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], SimilarityResult] = {}
    query = (
        select(SimilarityResult)
        .where(SimilarityResult.status == "succeeded")
        .order_by(SimilarityResult.finished_at)
    )
    for r in session.scalars(query):
        latest[(str(r.resume_id), str(r.posting_version_id))] = r
    out = []
    for (resume_id, posting_version_id), r in sorted(latest.items()):
        signals = (r.subscores or {}).get("signals", {})
        out.append(
            {
                "resume_id": resume_id,
                "posting_id": posting_version_id,
                "coverage": signals.get("coverage", {}).get("score"),
                "lexical": signals.get("lexical", {}).get("score"),
                "semantic": signals.get("semantic", {}).get("score"),
                "combined": r.score,
                "model_version": r.model_version,
                "weights_validated": r.weights_validated,
            }
        )
    return out


def write(session: Session, fh: TextIO) -> int:
    data = rows(session)
    for row in data:
        fh.write(json.dumps(row) + "\n")
    return len(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    with get_sessionmaker()() as session:
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as fh:
                n = write(session, fh)
        else:
            n = write(session, sys.stdout)
    print(f"exported {n} scored pairs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
