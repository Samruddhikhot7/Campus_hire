"""Feedback analytics (admin only): import a consented feedback CSV, return heat-map counts.

Import (ml/feedback/importer.py): only drive_or_company, text, date and consent are read; rows
without consent are dropped; the text is masked; each text gets one sentiment per aspect it
mentions from the lexicon baseline (ml/feedback/lexicon.py, configs/feedback.json).
Analytics: aspect x sentiment counts per drive or company, as nested cells and as flat rows.
Counts only, for every admin role: no feedback text and no student identifier is ever returned.
Aspects: the ten defaults of configs/feedback.json until an admin editor saves a configuration
(ml/feedback/aspects.py); saving one re-analyses every stored text with it.
"""

import hashlib
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Company, FeedbackAspectConfig, FeedbackEntry, FeedbackImport
from ml.feedback import aspects as aspect_config
from ml.feedback import importer, lexicon

EMPTY = "no feedback imported"
METHOD_NOTE = (
    "lexicon-and-rule baseline; its accuracy is unknown until make feedback-eval runs on "
    "faculty-labelled rows"
)


def _saved(db: Session) -> FeedbackAspectConfig | None:
    return db.scalar(
        select(FeedbackAspectConfig).order_by(FeedbackAspectConfig.version.desc()).limit(1)
    )


def active_config(db: Session) -> dict[str, Any]:
    saved = _saved(db)
    return aspect_config.apply(
        lexicon.load_config(),
        {
            "aspects": {a["aspect"]: list(a["keywords"]) for a in saved.aspects},
            "fallback_aspect": saved.fallback_aspect,
        }
        if saved
        else None,
        saved.version if saved else None,
    )


def _model(db: Session) -> lexicon.LexiconModel:
    return lexicon.LexiconModel(active_config(db))


def aspects(db: Session) -> dict[str, Any]:
    saved = _saved(db)
    cfg = active_config(db)
    return {
        "aspects": cfg["aspects"],
        "fallback_aspect": cfg["fallback_aspect"],
        "sentiments": cfg["sentiments"],
        "method": cfg["version"],
        "source": f"saved configuration {saved.version}" if saved else "configs/feedback.json",
        "max_aspects": aspect_config.MAX_ASPECTS,
    }


def save_aspects(
    db: Session, new: dict[str, list[str]], fallback: str, by: uuid.UUID
) -> dict[str, Any]:
    """Validate and save a new aspect configuration, then re-analyse every stored text with it
    (the lexicon is cheap; the masked text is already stored). Raises AspectConfigError."""
    cleaned = aspect_config.validate(new, fallback)
    saved = _saved(db)
    row = FeedbackAspectConfig(
        version=(saved.version if saved else 0) + 1,
        aspects=[{"aspect": name, "keywords": words} for name, words in cleaned.items()],
        fallback_aspect=fallback,
        created_by=by,
    )
    db.add(row)
    db.flush()
    model = _model(db)
    n = 0
    for entry in db.scalars(select(FeedbackEntry)):
        entry.aspects = lexicon.analyse(entry.text_masked, model)
        entry.method_version = model.version
        n += 1
    db.flush()
    return {**aspects(db), "version": row.version, "reanalysed": n}


def _company_names(db: Session) -> list[str]:
    return list(db.scalars(select(Company.name)))


def import_csv(db: Session, data: bytes, by: uuid.UUID) -> dict[str, Any]:
    parsed = importer.parse(data, _company_names(db))
    model = _model(db)
    batch = FeedbackImport(
        id=uuid.uuid4(),
        file_sha256=hashlib.sha256(data).hexdigest(),
        rows_total=parsed["rows_total"],
        rows_imported=len(parsed["rows"]),
        rows_dropped_no_consent=parsed["rows_dropped_no_consent"],
        # Unknown names are invalid rows in the stored counts (no schema change); the answer
        # below reports them apart.
        rows_dropped_invalid=parsed["rows_dropped_invalid"]
        + parsed["rows_dropped_unknown_company"],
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
        "rows_dropped_invalid": parsed["rows_dropped_invalid"],
        "rows_dropped_unknown_company": parsed["rows_dropped_unknown_company"],
        "method": model.version,
        "data_provenance": "real",
    }


def analytics(db: Session) -> dict[str, Any]:
    rows = db.execute(select(FeedbackEntry.drive_or_company, FeedbackEntry.aspects)).all()
    if not rows:
        return {"status": "empty", "message": EMPTY, "groups": [], "data_provenance": "real"}
    cfg = active_config(db)
    # Only groups that are stored companies are named; anything else (an entry imported before
    # names were checked, or a company renamed since) is counted without its name.
    known = {importer.normalise(n): n for n in _company_names(db)}
    groups: dict[str, list[list[dict[str, str]]]] = {}
    unmatched = 0
    for group, analysed in rows:
        name = known.get(importer.normalise(str(group)))
        if name is None:
            unmatched += 1
            continue
        groups.setdefault(name, []).append(list(analysed))
    heat = lexicon.heatmap(groups, cfg)
    return {
        "status": "ready",
        "data_provenance": "real",
        "method": cfg["version"],
        "method_note": METHOD_NOTE,
        "aspects": list(cfg["aspects"]),
        "sentiments": cfg["sentiments"],
        "n_feedback": len(rows),
        "n_feedback_unmatched_company": unmatched,
        "groups": heat,
        "rows": lexicon.heatmap_rows(heat),
        "model_confidence": {
            "per_text": None,
            "note": "the lexicon baseline gives a label, not a probability; its accuracy (macro-F1 "
            "with a 95% interval) comes from make feedback-eval on labelled rows",
        },
    }
