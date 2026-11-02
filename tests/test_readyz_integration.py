"""Readiness probes against live postgres and redis (CI services or `make up`).

Enabled with RUN_INTEGRATION=1; uses the POSTGRES_* and REDIS_* environment variables.
"""

import os

import pytest

from app.core.config import Settings
from app.db.session import get_engine
from app.services.readiness import default_probes, run_probes

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="RUN_INTEGRATION!=1"),
]


@pytest.mark.anyio
async def test_database_and_redis_probes_pass() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    get_engine().dispose()
    get_engine.cache_clear()
    probes = default_probes(settings)
    checks = await run_probes(
        {name: probes[name] for name in ("database", "redis")}, settings.readiness_timeout
    )
    assert checks == {"database": "ok", "redis": "ok"}
