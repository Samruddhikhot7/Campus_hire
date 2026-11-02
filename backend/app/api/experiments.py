"""Models and experiments: the 12-combination role-study results with their intervals."""

import uuid

from fastapi import APIRouter
from sqlalchemy import select

from app.api.deps import AdminDep, DbDep
from app.core.problems import ProblemError
from app.db.models import Experiment, ExperimentRun
from app.schemas.annotations import ExperimentCell, ExperimentRunOut

router = APIRouter(prefix="/admin/experiments", tags=["experiments"])


def _run_out(db: DbDep, run: ExperimentRun) -> ExperimentRunOut:
    rows = db.scalars(
        select(Experiment)
        .where(Experiment.run_id == run.id, Experiment.kind == "summary")
        .order_by(Experiment.task, Experiment.arm, Experiment.representation, Experiment.algorithm)
    )
    cells = [
        ExperimentCell(
            task=r.task,
            representation=r.representation,
            algorithm=r.algorithm,
            arm=r.arm,
            metric=r.metric,
            mean=r.value,
            sd=r.sd,
            ci_low=r.ci_low,
            ci_high=r.ci_high,
            n_folds=r.n,
        )
        for r in rows
    ]
    return ExperimentRunOut(
        run_id=run.id,
        study=run.study,
        dataset_name=run.dataset_name,
        dataset_sha256=run.dataset_sha256,
        n_samples=run.n_samples,
        fold_scheme=db.scalar(
            select(Experiment.fold_scheme).where(Experiment.run_id == run.id).limit(1)
        ),
        started_at=run.started_at,
        finished_at=run.finished_at,
        summary=run.summary,
        cells=cells,
    )


@router.get("")
def list_runs(db: DbDep, _: AdminDep) -> list[ExperimentRunOut]:
    runs = db.scalars(select(ExperimentRun).order_by(ExperimentRun.finished_at.desc()).limit(20))
    return [_run_out(db, r) for r in runs]


@router.get("/{run_id}")
def get_run(run_id: uuid.UUID, db: DbDep, _: AdminDep) -> ExperimentRunOut:
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise ProblemError(404, "run_not_found", "Experiment run not found")
    return _run_out(db, run)
