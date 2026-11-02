from redis import Redis

from app.core.config import Settings


def redis_from_settings(settings: Settings) -> Redis:
    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_password.get_secret_value() or None,
        socket_connect_timeout=settings.readiness_timeout,
    )
