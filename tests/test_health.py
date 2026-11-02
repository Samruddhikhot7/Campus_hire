from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.health import get_probes
from app.services.readiness import Probe


def override_probes(app: FastAPI, probes: dict[str, Probe]) -> None:
    app.dependency_overrides[get_probes] = lambda: probes


def test_healthz_returns_200(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_response_carries_generated_request_id(client: TestClient) -> None:
    response = client.get("/healthz")
    assert len(response.headers["x-request-id"]) == 32


def test_valid_incoming_request_id_is_kept(client: TestClient) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": "abc-123-def-456"})
    assert response.headers["x-request-id"] == "abc-123-def-456"


def test_unsafe_incoming_request_id_is_replaced(client: TestClient) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": "bad id\nINJECTED"})
    assert response.headers["x-request-id"] != "bad id\nINJECTED"
    assert len(response.headers["x-request-id"]) == 32


def test_readyz_ok_when_all_probes_pass(app: FastAPI, client: TestClient) -> None:
    override_probes(app, {"database": lambda: None, "redis": lambda: None})
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"database": "ok", "redis": "ok"}}


def test_readyz_503_when_a_probe_fails(app: FastAPI, client: TestClient) -> None:
    def broken() -> None:
        raise ConnectionError("password=hunter2 refused")

    override_probes(app, {"database": lambda: None, "redis": broken})
    response = client.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["redis"] == "error: ConnectionError"
    assert "hunter2" not in response.text
