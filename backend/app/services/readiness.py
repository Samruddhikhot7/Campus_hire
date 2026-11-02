"""Dependency probes used by GET /readyz."""

import asyncio
import urllib.request
from collections.abc import Callable, Mapping

from redis import Redis
from sqlalchemy import text

from app.core.config import Settings
from app.db.session import get_engine

Probe = Callable[[], None]


def _http_ok(url: str, timeout: float) -> None:
    if not url.startswith(("http://", "https://")):
        raise ValueError("probe URL must be http(s)")
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - scheme checked
        if response.status != 200:
            raise RuntimeError(f"status {response.status}")


def default_probes(settings: Settings) -> dict[str, Probe]:
    timeout = settings.readiness_timeout

    def database() -> None:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))

    def redis() -> None:
        client = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password.get_secret_value() or None,
            socket_timeout=timeout,
            socket_connect_timeout=timeout,
        )
        try:
            client.ping()
        finally:
            client.close()

    def file_store() -> None:
        _http_ok(f"{settings.s3_endpoint.rstrip('/')}/minio/health/ready", timeout)

    def ml_service() -> None:
        _http_ok(f"{settings.ml_service_url.rstrip('/')}/healthz", timeout)

    return {
        "database": database,
        "redis": redis,
        "file_store": file_store,
        "ml_service": ml_service,
    }


async def run_probes(probes: Mapping[str, Probe], timeout: float) -> dict[str, str]:
    async def run(probe: Probe) -> str:
        try:
            await asyncio.wait_for(asyncio.to_thread(probe), timeout=timeout + 1)
        except Exception as exc:  # report the failure type only; messages may carry secrets
            return f"error: {type(exc).__name__}"
        return "ok"

    results = await asyncio.gather(*(run(p) for p in probes.values()))
    return dict(zip(probes.keys(), results, strict=True))
