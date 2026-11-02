"""Liveness (/healthz) and readiness (/readyz) endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse, ReadinessResponse
from app.services.readiness import Probe, default_probes, run_probes

router = APIRouter(tags=["health"])


def get_probes(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, Probe]:
    return default_probes(settings)


@router.get("/healthz")
async def healthz() -> HealthResponse:
    """The process is up. Does not touch dependencies."""
    return HealthResponse(status="ok")


@router.get("/readyz", responses={503: {"model": ReadinessResponse}})
async def readyz(
    response: Response,
    probes: Annotated[dict[str, Probe], Depends(get_probes)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReadinessResponse:
    """Every dependency answers. Returns 503 with per-check status otherwise."""
    checks = await run_probes(probes, settings.readiness_timeout)
    ready = all(result == "ok" for result in checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(status="ready" if ready else "not_ready", checks=checks)
