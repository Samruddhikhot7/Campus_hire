"""Application settings, read from the environment and an optional .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "campus-placement-api"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Same variable names as the postgres image so one .env serves both.
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "campus"
    postgres_user: str = "campus"
    postgres_password: SecretStr = SecretStr("")

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: SecretStr = SecretStr("")
    rq_queue: str = "parse"  # parsing and matching
    rq_predict_queue: str = "predict"  # analyses
    rq_realcheck_queue: str = "realcheck"  # the real-data check
    rq_study_queue: str = "study"  # the placement study (a host worker with ml-train)
    # BERT embeddings for placement predictions: slow on a CPU, so a queue (and worker) of its own.
    rq_embeddings_queue: str = "embeddings"
    embedding_job_timeout: int = 300
    # Explanations (ml/explain): many BERT encodings per résumé, so a queue of their own and a
    # longer ml-service timeout for that call.
    rq_explain_queue: str = "explain"
    # The recommendation what-if (serving pipeline per candidate skill, BERT, slow).
    rq_recommend_queue: str = "recommend"
    recommend_job_timeout: int = 1800
    explain_job_timeout: int = 1800
    ml_service_explain_timeout: float = 1200.0

    s3_endpoint: str = "http://localhost:9000"
    s3_bucket: str = "campus-files"

    ml_service_url: str = "http://localhost:8001"
    # Shared secret for api -> ml-service (header X-Service-Key); set in .env.
    ml_service_api_key: str = ""
    ml_service_timeout: float = 90.0

    # Résumé uploads. Files live in a volume shared by api and worker (see docs/parsing.md).
    upload_dir: str = "/srv/uploads"
    max_upload_bytes: int = 5 * 1024 * 1024
    parse_max_retries: int = 2
    parse_retry_intervals: list[int] = [10, 60]
    parse_job_timeout: int = 300

    # Interim identity until authentication exists: the X-Dev-Student-Id header names the
    # student. Refused in production.
    dev_auth_enabled: bool = False

    # Annotation tool (docs/annotation.md). Role families annotators may choose from; set as a
    # JSON list, e.g. ANNOTATION_ROLE_FAMILIES='["backend", "web"]'. Changing the list after
    # annotation has started makes earlier labels incomparable: export before changing it.
    annotation_role_families: list[str] = [
        "backend",
        "web_frontend",
        "data_ml",
        "cloud_devops",
        "embedded_iot",
        "mobile",
    ]
    annotation_guidelines_version: str = "draft-1"

    # Admin dashboard, read only: the 12-cell placement study's summary.json (SIMULATION) and
    # the real college export's import quality report (make college-import).
    placement_study_results_dir: str = "/srv/results/placement_study"
    college_report_dir: str = "/srv/results/college_2026_import"
    similarity_validation_dir: str = "/srv/results/similarity_validation"

    # Consent policy students accept before an analysis (POST /me/consents).
    # draft-2 (2026-11-02) adds sharing with the placement office when a student applies.
    consent_policy_version: str = "draft-2"
    # The plain-language purposes shown on the consent screen (GET /me). DRAFT wording: the
    # placement office replaces it, with a new consent_policy_version, before real use.
    consent_purposes: list[str] = [
        "Read your résumé into a profile you check and confirm.",
        "Compare your confirmed profile with job descriptions the placement cell publishes.",
        "Estimate a placement outlook when a validated model is available, and explain it.",
        "Suggest skills to work on for a posting you choose.",
        "When you apply to a posting, share your résumé, your confirmed profile and the analysis "
        "for that posting with the placement office.",
    ]
    # The similarity threshold is not a setting: it is fixed (app/core/threshold.py, rule 11).
    # Compute the explanation automatically once the prediction is ready (else on demand).
    explain_auto: bool = False
    # Front-end origins allowed by CORS (JSON list).
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    # Per-user request limit per minute (Redis fixed window); 0 disables it.
    rate_limit_per_minute: int = 120
    # The real college dataset (read only) for the real-data check.
    real_dataset_dir: str = "/srv/datasets/college_2026_curated"
    # Reject any response that has model_version but no data_provenance (tests set it).
    provenance_guard: bool = False
    # Keys no response may contain (tests pass the names of sensitive attributes).
    guard_forbidden_keys: list[str] = []

    # Timeout (seconds) for each dependency probe in /readyz.
    readiness_timeout: float = 2.0

    @model_validator(mode="after")
    def _no_dev_auth_in_production(self) -> "Settings":
        if self.app_env == "production" and self.dev_auth_enabled:
            raise ValueError("DEV_AUTH_ENABLED must be false in production")
        return self

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value() or None,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
