"""The real-data check (admin only): the serving model scores the real college dataset, as a
DEMONSTRATION. It never trains on it and never writes to its folder (mounted read-only).

POST /admin/real-data-check/run queues a job on the `realcheck` queue. The job:
  1. reads the dataset folder (settings.real_dataset_dir) through ml/curation/college_adapter.py;
  2. refuses unless the dataset is registered with provenance "real", its consent_basis is not
     empty, and the data file's SHA-256 equals the registered fingerprint;
  3. builds each record as for a student's résumé (ml/placement_study/real_record.py masks name,
     e-mail, phone, institutions, city and state in the model text);
  4. has ml-service compute each embedding once (cached by text hash) and score it, and measure
     the vocabulary coverage;
  5. stores one row per résumé in real_data_check_results with the dataset fingerprint.
GET /admin/real-data-check summarises the latest run.
"""

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from rq import Queue
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.problems import ProblemError
from app.core.redis import redis_from_settings
from app.db.models import Dataset, Job, ModelRecord, RealDataCheckResult, RealDataCheckRun
from app.db.session import get_sessionmaker
from app.services import model_registry
from app.services.ml_client import HttpMlClient, MlClient
from app.services.taxonomy import db_taxonomy
from ml.curation import college_adapter as adapter
from ml.placement_study import real_record

logger = logging.getLogger(__name__)

JOB_FUNCTION = "app.services.realcheck.run_realcheck_job"
HISTOGRAM_BINS = 10
BANNER = (
    "DEMONSTRATION on real résumés: the model was trained on simulated data and this dataset "
    "has only {n} placed résumés; this is not a measured accuracy"
)


class RealCheckQueue(Protocol):
    def enqueue_realcheck(self, job_id: uuid.UUID) -> None: ...


class RqRealCheckQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_realcheck(self, job_id: uuid.UUID) -> None:
        queue = Queue(
            self.settings.rq_realcheck_queue, connection=redis_from_settings(self.settings)
        )
        queue.enqueue(JOB_FUNCTION, str(job_id), job_id=f"realcheck-{job_id}", job_timeout=3600)


def get_ml_client() -> MlClient:
    return HttpMlClient(get_settings())


def _now() -> datetime:
    return datetime.now(UTC)


class RealCheckRefusedError(ValueError):
    pass


def check_dataset(db: Session, dataset_dir: Path) -> tuple[dict[str, Any], str]:
    """The registration manifest and the data file's fingerprint, or RealCheckRefusedError."""
    try:
        meta = adapter.registration(dataset_dir)
        sha = adapter.fingerprint(adapter.data_path(dataset_dir, meta))
    except adapter.AdapterError as exc:
        raise RealCheckRefusedError(str(exc)) from None
    if not str(meta.get("consent_basis") or "").strip():
        raise RealCheckRefusedError("the dataset states no consent_basis")
    row = db.scalar(select(Dataset).where(Dataset.name == meta.get("name")))
    if row is None or row.provenance != "real":
        raise RealCheckRefusedError(
            "the dataset is not registered with provenance real (make real-dataset-register)"
        )
    if not (row.consent_basis or "").strip():
        raise RealCheckRefusedError("the registered dataset has no consent_basis")
    if row.fingerprint != sha:
        raise RealCheckRefusedError("the data file does not match the registered fingerprint")
    return meta, sha


def start(
    db: Session, by: uuid.UUID, purpose: str, settings: Settings, queue: RealCheckQueue
) -> RealDataCheckRun:
    model = model_registry.production(db)
    if model is None or not model_registry.is_serving_cell(model):
        raise ProblemError(409, "no_serving_model", "The serving model is not in production")
    try:
        meta, sha = check_dataset(db, Path(settings.real_dataset_dir))
    except RealCheckRefusedError as exc:
        raise ProblemError(
            409, "real_data_check_refused", "Real-data check refused", str(exc)
        ) from None
    job = Job(
        id=uuid.uuid4(), type="realcheck", entity="real_data_check", owner_id=by, status="queued"
    )
    run = RealDataCheckRun(
        id=uuid.uuid4(),
        dataset_name=str(meta["name"]),
        dataset_sha256=sha,
        model_version=str(model.version),
        status="queued",
        job_id=job.id,
        requested_by=by,
        purpose=purpose,
    )
    job.entity_id = run.id
    db.add(job)
    db.flush()
    db.add(run)
    db.commit()
    queue.enqueue_realcheck(job.id)
    return run


def run_realcheck_job(job_id: str) -> None:
    settings = get_settings()
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        run = session.get(RealDataCheckRun, job.entity_id) if job and job.entity_id else None
        if job is None or run is None:
            return
        job.status, run.status = "running", "running"
        job.attempts += 1
        job.started_at = _now()
        session.commit()
        try:
            dataset_dir = Path(settings.real_dataset_dir)
            _, sha = check_dataset(session, dataset_dir)
            if sha != run.dataset_sha256:
                raise RealCheckRefusedError("the data file changed since the run was requested")
            model = model_registry.production(session)
            taxonomy = db_taxonomy(session)
            if model is None or str(model.version) != run.model_version or taxonomy is None:
                raise RealCheckRefusedError("the serving model or the taxonomy changed")
            uri, model_sha = str(model.artifact_uri), str(model.metrics["artifact_sha256"])
            lookup = adapter.skill_lookup(taxonomy)
            ml = get_ml_client()
            threshold = float(model.metrics["threshold"])
            rows = []
            for raw in adapter.records(dataset_dir):
                text, items, skills, ok = adapter.to_inputs(raw, lookup)
                record = real_record.build(text, items, skills, adapter.SNAPSHOT)
                probability = None
                if ok:
                    ml.placement_embedding(uri, model_sha, record, compute=True)  # cached by hash
                    probability = float(
                        ml.predict_placement(uri, model_sha, record=record)["probability"]
                    )
                rows.append((raw, record, ok, probability))
            coverage = ml.vocabulary_coverage(uri, model_sha, [r[1]["model_text"] for r in rows])
            for (raw, record, ok, probability), cov in zip(rows, coverage, strict=True):
                session.add(
                    RealDataCheckResult(
                        run_id=run.id,
                        dataset_sha256=sha,
                        record_ref=str(raw.get("resume_id") or "")[:64],
                        parse_ok=ok,
                        text_masked=str(record["model_text"]),
                        probability=probability,
                        flagged=None if probability is None else probability >= threshold,
                        labelled_placed=adapter.labelled_placed(raw),
                        vocabulary_coverage=cov,
                    )
                )
            run.summary = {"threshold": threshold, "label_field": "ubs_placed"}
            run.status, run.finished_at = "ready", _now()
            job.status, job.finished_at = "succeeded", _now()
            session.commit()
        except RealCheckRefusedError as exc:
            session.rollback()
            _fail(session, job_id, run.id, "refused", str(exc))
        except Exception as exc:
            session.rollback()
            _fail(session, job_id, run.id, f"error_{type(exc).__name__}", None)
            raise


def _fail(session: Any, job_id: str, run_id: uuid.UUID, code: str, detail: str | None) -> None:
    job = session.get(Job, uuid.UUID(job_id))
    run = session.get(RealDataCheckRun, run_id)
    if job is not None:
        job.status, job.error, job.finished_at = "failed", code[:64], _now()
    if run is not None:
        run.status, run.error, run.finished_at = "failed", code[:64], _now()
        run.summary = {**(run.summary or {}), "detail": detail}
    session.commit()


def summary(db: Session) -> dict[str, Any]:
    run = db.scalar(select(RealDataCheckRun).order_by(RealDataCheckRun.created_at.desc()).limit(1))
    if run is None:
        return {
            "status": "empty",
            "message": "no real-data check has been run",
            "data_provenance": "real",
        }
    out: dict[str, Any] = {
        "run_id": str(run.id),
        "status": run.status,
        "error": run.error,
        "detail": (run.summary or {}).get("detail"),
        "dataset": run.dataset_name,
        "dataset_sha256": run.dataset_sha256,
        "model_version": run.model_version,
        "data_provenance": "real",
        "model_data_provenance": "synthetic",
        "created_at": run.created_at.isoformat(),
    }
    if run.status != "ready":
        return out
    results = list(
        db.scalars(select(RealDataCheckResult).where(RealDataCheckResult.run_id == run.id))
    )
    scored = sorted(
        (r for r in results if r.probability is not None), key=lambda r: -float(r.probability or 0)
    )
    placed = [r for r in results if r.labelled_placed]
    model = db.scalar(select(ModelRecord).where(ModelRecord.version == run.model_version))
    reference = ((model.metrics or {}).get("vocabulary_reference") if model else None) or {}
    coverages = [r.vocabulary_coverage for r in results if r.vocabulary_coverage is not None]
    counts = [0] * HISTOGRAM_BINS
    for r in scored:
        counts[min(int(float(r.probability or 0) * HISTOGRAM_BINS), HISTOGRAM_BINS - 1)] += 1
    rank = {r.id: i + 1 for i, r in enumerate(scored)}
    n = len(scored)
    out.update(
        {
            "banner": BANNER.format(n=len(placed)),
            "n_resumes": len(results),
            "n_parse_failures": sum(not r.parse_ok for r in results),
            "vocabulary_coverage": {
                "real_mean": sum(coverages) / len(coverages) if coverages else None,
                "training_reference": reference or None,
                "note": "share of each résumé's TF-IDF terms the model saw in training; lower "
                "than the reference means a domain shift",
            },
            "score_histogram": [
                {"from": i / HISTOGRAM_BINS, "to": (i + 1) / HISTOGRAM_BINS, "count": c}
                for i, c in enumerate(counts)
            ],
            "threshold": (run.summary or {}).get("threshold"),
            "n_flagged_at_threshold": sum(bool(r.flagged) for r in results),
            "labelled_placed": [
                {
                    "record_ref": r.record_ref,
                    "rank": rank.get(r.id),
                    "of": n,
                    "percentile": None
                    if r.id not in rank
                    else 100.0 * (n - rank[r.id]) / max(n - 1, 1),
                    "probability": r.probability,
                }
                for r in placed
            ],
        }
    )
    return out


def resume_view(db: Session, record_ref: str) -> dict[str, Any]:
    run = db.scalar(
        select(RealDataCheckRun)
        .where(RealDataCheckRun.status == "ready")
        .order_by(RealDataCheckRun.created_at.desc())
        .limit(1)
    )
    row = (
        db.scalar(
            select(RealDataCheckResult).where(
                RealDataCheckResult.run_id == run.id, RealDataCheckResult.record_ref == record_ref
            )
        )
        if run
        else None
    )
    if row is None:
        raise ProblemError(404, "record_not_found", "No such résumé in the latest run")
    return {
        "record_ref": row.record_ref,
        "text_masked": row.text_masked,
        "probability": row.probability,
        "flagged": row.flagged,
        "vocabulary_coverage": row.vocabulary_coverage,
        "dataset_sha256": row.dataset_sha256,
        "model_version": run.model_version if run else None,
        "data_provenance": "real",
        "banner": "DEMONSTRATION: a score from a model trained on simulated data",
    }


def main(argv: list[str] | None = None) -> int:
    """python -m app.services.realcheck register: register the real dataset (adapter manifest)."""
    import argparse
    import sys

    from app.services.datasets import RegistrationError, register

    parser = argparse.ArgumentParser(description="Register the real college dataset")
    parser.add_argument("command", choices=["register"])
    parser.parse_args(argv)
    try:
        manifest = adapter.registration(Path(get_settings().real_dataset_dir))
        with get_sessionmaker()() as session:
            row = register(session, manifest, "real_data_check")
            print({"name": row.name, "provenance": row.provenance, "n_rows": row.n_rows})
    except (adapter.AdapterError, RegistrationError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
