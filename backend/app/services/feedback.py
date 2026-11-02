"""Feedback analytics (admin only): import a consented feedback CSV, return heat-map counts.

Import (ml/feedback/importer.py): only drive_or_company, text, date and consent are read; rows
without consent are dropped; the text is masked; each text gets one sentiment per aspect it
mentions from the lexicon baseline (ml/feedback/lexicon.py, configs/feedback.json).
Analytics: aspect x sentiment counts per drive or company. No student identifier is ever
returned; admin editors also get a few consented sample comments per group (masked text,
CLAUDE.md rule 7). Admin viewers get counts only.
"""

import hashlib
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import FeedbackEntry, FeedbackImport
from ml.feedback import importer, lexicon

EMPTY = "no feedback imported"
SAMPLES_PER_GROUP = 3


def _model() -> lexicon.LexiconModel:
    return lexicon.LexiconModel(lexicon.load_config())


def import_csv(db: Session, data: bytes, by: uuid.UUID) -> dict[str, Any]:
    parsed = importer.parse(data)
    model = _model()
    batch = FeedbackImport(
        id=uuid.uuid4(),
        file_sha256=hashlib.sha256(data).hexdigest(),
        rows_total=parsed["rows_total"],
        rows_imported=len(parsed["rows"]),
        rows_dropped_no_consent=parsed["rows_dropped_no_consent"],
        rows_dropped_invalid=parsed["rows_dropped_invalid"],
        method_version=model.version,
        imported_by=by,
    )
    db.add(batch)
    db.flush()
    for r in parsed["rows"]:
        db.add(
            FeedbackEntry(
                import_id=batch.id,
                drive_or_company=r["drive_or_company"],
                feedback_date=r["date"],
                text_masked=r["text_masked"],
                aspects=lexicon.analyse(r["text_masked"], model),
                method_version=model.version,
            )
        )
    db.commit()
    return {
        "import_id": str(batch.id),
        "rows_total": batch.rows_total,
        "rows_imported": batch.rows_imported,
        "rows_dropped_no_consent": batch.rows_dropped_no_consent,
        "rows_dropped_invalid": batch.rows_dropped_invalid,
        "method": model.version,
        "data_provenance": "real",
    }


def analytics(db: Session, samples: bool = False) -> dict[str, Any]:
    rows = db.execute(select(FeedbackEntry.drive_or_company, FeedbackEntry.aspects)).all()
    if not rows:
        return {"status": "empty", "message": EMPTY, "groups": [], "data_provenance": "real"}
    cfg = lexicon.load_config()
    groups: dict[str, list[list[dict[str, str]]]] = {}
    for group, aspects in rows:
        groups.setdefault(str(group), []).append(list(aspects))
    return {
        "status": "ready",
        "data_provenance": "real",
        "method": cfg["version"],
        "method_note": "lexicon-and-rule baseline; its accuracy is unknown until make "
        "feedback-eval runs on labelled rows",
        "aspects": list(cfg["aspects"]),
        "sentiments": cfg["sentiments"],
        "n_feedback": len(rows),
        "groups": lexicon.heatmap(groups, cfg),
        "model_confidence": {
            "per_text": None,
            "note": "the lexicon baseline gives a label, not a probability; its accuracy (macro-F1 "
            "with a 95% interval) comes from make feedback-eval on labelled rows",
        },
        "samples": _samples(db) if samples else None,
    }


def _samples(db: Session) -> dict[str, list[dict[str, Any]]]:
    """A few consented comments per group, newest first: masked text and its aspects only."""
    out: dict[str, list[dict[str, Any]]] = {}
    for e in db.scalars(
        select(FeedbackEntry).order_by(FeedbackEntry.feedback_date.desc().nulls_last())
    ):
        group = out.setdefault(e.drive_or_company, [])
        if len(group) < SAMPLES_PER_GROUP:
            group.append({"text_masked": e.text_masked, "aspects": e.aspects})
    return out
