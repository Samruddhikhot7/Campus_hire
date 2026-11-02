"""Response guards and request limits.

ProvenanceGuard (settings.provenance_guard; on in tests): a JSON response becomes a 500 problem
when a response object (the body, an item of a list body, or a stage "payload") has
model_version but no data_provenance, or when any key is one of settings.guard_forbidden_keys.
No sensitive attribute is collected (PROJECT STATE); the tests pass the names to look for.

RateLimit (settings.rate_limit_per_minute; 0 disables): a fixed one-minute window per user in
Redis (the X-Dev-* identity, else the client address). Over the limit: 429 with Retry-After.
If Redis cannot be reached the request is let through and the failure logged.
"""

import json
import logging
import time
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.problems import problem_response

logger = logging.getLogger(__name__)


def violations(
    payload: Any, forbidden: frozenset[str] = frozenset(), path: str = "$", model: bool = True
) -> list[str]:
    """`model`: whether this object is a response model (checked for provenance)."""
    found: list[str] = []
    if isinstance(payload, dict):
        if model and "model_version" in payload and "data_provenance" not in payload:
            found.append(f"{path}: model_version without data_provenance")
        found += [f"{path}.{k}: forbidden key" for k in payload if str(k).casefold() in forbidden]
        for k, v in payload.items():
            found += violations(v, forbidden, f"{path}.{k}", model=k == "payload")
    elif isinstance(payload, list):
        for i, v in enumerate(payload):
            found += violations(v, forbidden, f"{path}[{i}]", model=path == "$")
    return found


class ProvenanceGuard(BaseHTTPMiddleware):
    def __init__(self, app: Any, forbidden: list[str] | None = None) -> None:
        super().__init__(app)
        self.forbidden = frozenset(k.casefold() for k in forbidden or [])

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        if not response.headers.get("content-type", "").startswith("application/json"):
            return response
        body = b"".join([chunk async for chunk in response.body_iterator])  # type: ignore[attr-defined]
        try:
            problems = violations(json.loads(body), self.forbidden) if body else []
        except ValueError:
            problems = []
        if problems:
            return problem_response(
                500,
                "response_guard",
                "Response failed the provenance guard",
                "; ".join(problems[:5]),
            )
        return Response(
            content=body,
            status_code=response.status_code,
            headers={k: v for k, v in response.headers.items() if k.lower() != "content-length"},
            media_type=response.media_type,
        )


class RateLimit(BaseHTTPMiddleware):
    def __init__(self, app: Any, limit: int, redis_factory: Any) -> None:
        super().__init__(app)
        self.limit = limit
        self.redis_factory = redis_factory

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if self.limit <= 0 or request.url.path in ("/healthz", "/readyz"):
            return await call_next(request)
        who = (
            request.headers.get("x-dev-student-id")
            or request.headers.get("x-dev-admin-id")
            or (request.client.host if request.client else "unknown")
        )
        window = int(time.time() // 60)
        key = f"ratelimit:{who}:{window}"
        try:
            redis = self.redis_factory()
            count = int(redis.incr(key))
            if count == 1:
                redis.expire(key, 120)
        except Exception as exc:
            logger.warning("rate limit unavailable", extra={"error": type(exc).__name__})
            return await call_next(request)
        if count > self.limit:
            response = problem_response(
                429, "rate_limited", "Too many requests", f"limit {self.limit} per minute"
            )
            response.headers["Retry-After"] = str(60 - int(time.time()) % 60)
            return response
        return await call_next(request)
