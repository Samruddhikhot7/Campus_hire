"""POST /admin/placement-study/run: the study as a job on the `study` queue.

The study needs the training dependencies (scikit-learn, BERT, Word2Vec) that the api and worker
images do not have, so this queue is served by a worker on the host, in the project's .venv
(make study-worker). The job runs the same command as make placement-study, always with
--provenance synthetic, and records the outcome in the job status table.
"""

import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from rq import Queue

from app.core.config import Settings
from app.core.redis import redis_from_settings
from app.db.models import Job
from app.db.session import get_sessionmaker

JOB_FUNCTION = "app.services.study_job.run_study_job"
REPO = Path(__file__).resolve().parents[3]
COMMAND = [
    "-m",
    "ml.placement_study.run",
    "--provenance",
    "synthetic",
    "--config",
    "configs/placement_study.yaml",
]
STUDY_TIMEOUT = 24 * 3600


class StudyQueue(Protocol):
    def enqueue_study(self, job_id: uuid.UUID) -> None: ...


class RqStudyQueue:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def enqueue_study(self, job_id: uuid.UUID) -> None:
        queue = Queue(self.settings.rq_study_queue, connection=redis_from_settings(self.settings))
        queue.enqueue(
            JOB_FUNCTION, str(job_id), job_id=f"study-{job_id}", job_timeout=STUDY_TIMEOUT
        )


def run_study_job(job_id: str) -> None:
    with get_sessionmaker()() as session:
        job = session.get(Job, uuid.UUID(job_id))
        if job is None:
            return
        job.status, job.started_at, job.attempts = "running", datetime.now(UTC), job.attempts + 1
        session.commit()
        result = subprocess.run(  # noqa: S603 - fixed command, no input
            [sys.executable, *COMMAND], cwd=REPO, check=False, capture_output=True
        )
        job.status = "succeeded" if result.returncode == 0 else "failed"
        job.error = None if result.returncode == 0 else f"exit_{result.returncode}"
        job.finished_at = datetime.now(UTC)
        session.commit()
