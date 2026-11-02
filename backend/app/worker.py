"""RQ worker entrypoint.

python -m app.worker                     run a worker on the parse queue (parsing, matching)
python -m app.worker --queue parse,predict   several queues in one worker
python -m app.worker --queue embeddings  run a worker on the embeddings queue (BERT, slow)
python -m app.worker --queue explain     run a worker on the explain queue (section SHAP, slow)
python -m app.worker --queue recommend   run a worker on the recommend queue (what-if, BERT, slow)
python -m app.worker --check             exit 0 if this container's worker is registered in Redis
"""

import argparse
import socket
import sys
from typing import Any

from rq import Queue, Worker

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.redis import redis_from_settings


def worker_name() -> str:
    return f"worker-{socket.gethostname()}"


def check() -> int:
    names = {w.name for w in Worker.all(connection=redis_from_settings(get_settings()))}
    return 0 if worker_name() in names else 1


QUEUES = ("parse", "embeddings", "predict", "explain", "recommend", "realcheck", "study")


def queue_names(settings: Any, requested: str) -> list[str]:
    names = {
        "parse": settings.rq_queue,
        "default": settings.rq_queue,  # the parse queue's former name
        "embeddings": settings.rq_embeddings_queue,
        "predict": settings.rq_predict_queue,
        "explain": settings.rq_explain_queue,
        "recommend": settings.rq_recommend_queue,
        "realcheck": settings.rq_realcheck_queue,
        "study": settings.rq_study_queue,
    }
    out = []
    for part in requested.split(","):
        if part.strip() not in names:
            raise SystemExit(f"unknown queue {part!r}; choose from {', '.join(QUEUES)}")
        out.append(names[part.strip()])
    return out


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="RQ worker")
    parser.add_argument("--queue", default="parse", help=f"comma-separated: {', '.join(QUEUES)}")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        sys.exit(check())
    configure_logging(settings.log_level)
    connection = redis_from_settings(settings)
    queues = [Queue(name, connection=connection) for name in queue_names(settings, args.queue)]
    # The scheduler moves retries with an interval back onto the queue. A job that fails its
    # last retry stays in RQ's FailedJobRegistry: the dead-letter list
    # (GET /admin/jobs/dead-letter).
    Worker(queues, connection=connection, name=worker_name()).work(with_scheduler=True)


if __name__ == "__main__":
    main()
