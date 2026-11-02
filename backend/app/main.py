"""FastAPI application factory. Run with: uvicorn app.main:create_app --factory"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.admin import router as admin_router
from app.api.admin_applicants import router as admin_applicants_router
from app.api.admin_reports import router as admin_reports_router
from app.api.analyses import router as analyses_router
from app.api.annotations import router as annotations_router
from app.api.applications import router as applications_router
from app.api.companies import router as companies_router
from app.api.experiments import router as experiments_router
from app.api.feedback import router as feedback_router
from app.api.health import router as health_router
from app.api.jobs import router as jobs_router
from app.api.matches import router as matches_router
from app.api.me import router as me_router
from app.api.models import router as models_router
from app.api.postings import router as postings_router
from app.api.predictions import router as predictions_router
from app.api.realcheck import router as realcheck_router
from app.api.recommendations import router as recommendations_router
from app.api.resumes import router as resumes_router
from app.api.roles import router as roles_router
from app.api.skills import router as skills_router
from app.core.config import Settings, get_settings
from app.core.guards import ProvenanceGuard, RateLimit
from app.core.logging import configure_logging
from app.core.problems import install_problem_handlers
from app.core.redis import redis_from_settings
from app.core.request_id import RequestIdMiddleware

API_PREFIX = "/api/v1"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        docs_url=None if settings.app_env == "production" else "/docs",
        redoc_url=None,
    )
    if settings.provenance_guard:
        app.add_middleware(ProvenanceGuard, forbidden=settings.guard_forbidden_keys)
    app.add_middleware(
        RateLimit,
        limit=settings.rate_limit_per_minute,
        redis_factory=lambda: redis_from_settings(settings),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["*"],
        expose_headers=["Location", "X-Request-Id", "X-Total-Count", "Retry-After"],
    )
    app.add_middleware(RequestIdMiddleware)
    install_problem_handlers(app)
    app.include_router(health_router)
    app.include_router(resumes_router, prefix=API_PREFIX)
    app.include_router(jobs_router, prefix=API_PREFIX)
    app.include_router(skills_router, prefix=API_PREFIX)
    app.include_router(postings_router, prefix=API_PREFIX)
    app.include_router(matches_router, prefix=API_PREFIX)
    app.include_router(annotations_router, prefix=API_PREFIX)
    app.include_router(experiments_router, prefix=API_PREFIX)
    app.include_router(predictions_router, prefix=API_PREFIX)
    app.include_router(models_router, prefix=API_PREFIX)
    app.include_router(recommendations_router, prefix=API_PREFIX)
    app.include_router(applications_router, prefix=API_PREFIX)
    app.include_router(admin_applicants_router, prefix=API_PREFIX)
    app.include_router(admin_reports_router, prefix=API_PREFIX)
    app.include_router(feedback_router, prefix=API_PREFIX)
    app.include_router(companies_router, prefix=API_PREFIX)
    app.include_router(me_router, prefix=API_PREFIX)
    app.include_router(analyses_router, prefix=API_PREFIX)
    app.include_router(admin_router, prefix=API_PREFIX)
    app.include_router(realcheck_router, prefix=API_PREFIX)
    app.include_router(roles_router, prefix=API_PREFIX)
    return app
