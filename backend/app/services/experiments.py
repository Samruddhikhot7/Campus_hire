"""Import a study's results into experiment_runs / experiments.

    python -m app.services.experiments import < results/role_study/results.json

`make role-study` runs the study on the host, then streams results.json into the api container.
Every outer-fold score becomes a 'fold' row and every cell summary (mean, sd, bootstrap
interval) a 'summary' row. Importing the same run id again replaces it. A run tagged synthetic
is refused: the role study never runs on synthetic data (CLAUDE.md rule 1).
"""

import argparse
import json
import sys
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import Experiment, ExperimentRun
from app.db.session import get_sessionmaker


class ImportRefusedError(ValueError):
    pass


def import_results(session: Session, bundle: dict[str, Any]) -> dict[str, Any]:
    run = bundle["run"]
    if run.get("synthetic") is not False:
        raise ImportRefusedError("results from a dataset not tagged synthetic: false are refused")
    run_id = uuid.UUID(run["run_id"])
    existing = session.get(ExperimentRun, run_id)
    if existing is not None:
        session.delete(existing)
        session.flush()
    row = ExperimentRun(
        id=run_id,
        study=run["study"],
        dataset_name=run["dataset"]["name"],
        dataset_sha256=run["dataset"]["sha256"],
        n_samples=run["n_samples"],
        synthetic=False,
        config=run["config"],
        summary=bundle["summary"],
        started_at=datetime.fromisoformat(run["started_at"]),
        finished_at=datetime.fromisoformat(run["finished_at"]),
    )
    scheme = run["fold_scheme"]
    for f in bundle["folds"]:
        row.rows.append(
            Experiment(
                kind="fold",
                task=f["task"],
                representation=f["representation"],
                algorithm=f["algorithm"],
                arm=f["arm"],
                fold_scheme=scheme,
                metric=f["metric"],
                repeat=f["repeat"],
                fold=f["fold"],
                value=f["value"],
                n=f.get("n_test"),
            )
        )
    for c in bundle["cells"]:
        row.rows.append(
            Experiment(
                kind="summary",
                task=c["task"],
                representation=c["representation"],
                algorithm=c["algorithm"],
                arm=c["arm"],
                fold_scheme=scheme,
                metric=c["metric"],
                value=c["mean"],
                sd=c["sd"],
                ci_low=c["ci_low"],
                ci_high=c["ci_high"],
                n=c.get("n_folds"),
            )
        )
    session.add(row)
    session.commit()
    return {"run_id": str(run_id), "fold_rows": len(bundle["folds"]), "cells": len(bundle["cells"])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import study results (JSON on stdin)")
    parser.add_argument("command", choices=["import"])
    parser.parse_args(argv)
    bundle = json.load(sys.stdin)
    try:
        with get_sessionmaker()() as session:
            print(import_results(session, bundle))
    except ImportRefusedError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
