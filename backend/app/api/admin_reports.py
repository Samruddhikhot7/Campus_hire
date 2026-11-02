"""Admin dashboard reports: GET /admin/placement-study (SIMULATION) and GET /admin/college-check
(real). Admins only; read from files written offline (app/services/admin_reports.py)."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.api.deps import AdminDep, DbDep, EditorDep, SettingsDep, StudyQueueDep
from app.core.problems import ProblemError
from app.db.models import Job
from app.services import admin_reports as svc
from app.services import audit

router = APIRouter(prefix="/admin", tags=["admin reports"])


@router.get("/placement-study")
def placement_study(_: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.study(settings.placement_study_results_dir)


@router.get("/college-check")
def college_check(_: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.college_check(settings.college_report_dir)


@router.get("/similarity-validation")
def similarity_validation(_: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.similarity_validation(settings.similarity_validation_dir)


@router.get("/placement-study/cells/{cell}")
def placement_study_cell(cell: str, _: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.cell(settings.placement_study_results_dir, cell)


@router.get("/placement-study/compare")
def placement_study_compare(
    a: Annotated[str, Query()], b: Annotated[str, Query()], _: AdminDep, settings: SettingsDep
) -> dict[str, Any]:
    return svc.compare(settings.placement_study_results_dir, a, b)


@router.get("/placement-study/compare-matrix")
def placement_study_matrix(_: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.compare_matrix(settings.placement_study_results_dir)


@router.get("/placement-study/learning-curves")
def placement_study_learning_curves(_: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.learning_curves(settings.placement_study_results_dir)


@router.get("/placement-study/report")
def placement_study_report(_: AdminDep, settings: SettingsDep) -> dict[str, Any]:
    return svc.report(settings.placement_study_results_dir)


class StudyRunIn(BaseModel):
    provenance: str | None = None


@router.post("/placement-study/run", status_code=202)
def placement_study_run(
    body: StudyRunIn, db: DbDep, editor: EditorDep, queue: StudyQueueDep
) -> dict[str, Any]:
    """Queue the study on the `study` queue (a host worker with the training dependencies:
    make study-worker). Refused without provenance; only synthetic runs exist."""
    if body.provenance != "synthetic":
        raise ProblemError(
            422,
            "provenance_required",
            "provenance must be given",
            'send {"provenance": "synthetic"}; the study has no real-data runner '
            "(CLAUDE.md rule 1)",
        )
    job = Job(
        id=uuid.uuid4(), type="placement_study", entity="study", owner_id=editor.id, status="queued"
    )
    db.add(job)
    audit.record(db, editor, "study.run", "study", job.id, detail={"provenance": body.provenance})
    db.commit()
    queue.enqueue_study(job.id)
    return {"job_id": str(job.id), "status": "queued", "data_provenance": "synthetic"}
