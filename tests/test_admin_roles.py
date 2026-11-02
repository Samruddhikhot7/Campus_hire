"""The admin role matrix for every route of the admin dashboard, read from the OpenAPI document
so a new route is covered without editing this file.

Without services: no identity is 401, a student is 403 on every admin route, and an admin
viewer is 403 on every write (the role checks run before any database access).
With services (make test-integration): an admin viewer reads every admin GET route, and an admin
editor passes the role check on every write.
"""

import re
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from tests.conftest import requires_services

STUDENT = {"X-Dev-Student-Id": str(uuid.UUID(int=0xD1))}
VIEWER = {"X-Dev-Admin-Id": str(uuid.UUID(int=0xD2)), "X-Dev-Role": "admin_viewer"}
EDITOR = {"X-Dev-Admin-Id": str(uuid.UUID(int=0xD3)), "X-Dev-Role": "admin_editor"}
PARAMS = {"cell": "majority", "record_ref": "FIXTURE-0001"}
# Writes outside /admin that only admin editors may make.
EDITOR_WRITES = {
    ("post", "/api/v1/postings"),
    ("put", "/api/v1/postings/{posting_id}"),
    ("delete", "/api/v1/postings/{posting_id}"),
    ("post", "/api/v1/postings/{posting_id}/extract-skills"),
    ("post", "/api/v1/postings/{posting_id}/publish"),
    ("post", "/api/v1/postings/{posting_id}/unpublish"),
    ("post", "/api/v1/companies"),
    ("put", "/api/v1/companies/{company_id}"),
}
# Admin reads outside /admin.
ADMIN_READS = {("get", "/api/v1/postings/{posting_id}/versions")}
# Admin reads that only admin editors may make: the original résumé file.
EDITOR_READS = {
    ("get", "/api/v1/admin/postings/{posting_id}/applicants/{application_id}/resume/file"),
}


@pytest.fixture
def dev_client() -> Iterator[TestClient]:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, app_env="test", dev_auth_enabled=True, rate_limit_per_minute=0
    )
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        yield client


def routes(client: TestClient) -> list[tuple[str, str]]:
    spec = client.app.openapi()  # type: ignore[attr-defined]
    out = []
    for path, ops in spec["paths"].items():
        for method in ops:
            key = (method, path)
            if path.startswith("/api/v1/admin") or key in EDITOR_WRITES or key in ADMIN_READS:
                out.append(key)
    return sorted(out)


def url(path: str) -> str:
    return re.sub(r"\{([a-z_]+)\}", lambda m: PARAMS.get(m.group(1), str(uuid.uuid4())), path)


def send(client: TestClient, method: str, path: str, headers: dict[str, str]) -> int:
    body: dict[str, object] | None = None if method in ("get", "delete") else {}
    response = client.request(
        method.upper(), url(path), headers={**headers, "X-Purpose": "FIXTURE"}, json=body
    )
    return response.status_code


def test_the_matrix_covers_the_dashboard_routes(dev_client: TestClient) -> None:
    found = routes(dev_client)
    paths = {p for _, p in found}
    for expected in (
        "/api/v1/admin/overview",
        "/api/v1/admin/operations",
        "/api/v1/admin/similarity-validation",
        "/api/v1/admin/placement-study",
        "/api/v1/admin/real-data-check/run",
        "/api/v1/admin/students/{student_id}",
        "/api/v1/admin/shortlist/overrides",
        "/api/v1/admin/postings/{posting_id}/applicants",
        "/api/v1/admin/postings/{posting_id}/applicants/{application_id}/resume/file",
    ):
        assert expected in paths
    assert len(found) >= 40


def test_no_identity_is_401_and_a_student_is_403(dev_client: TestClient) -> None:
    for method, path in routes(dev_client):
        assert send(dev_client, method, path, {}) == 401, (method, path)
        assert send(dev_client, method, path, STUDENT) == 403, (method, path)


def test_an_admin_viewer_cannot_write(dev_client: TestClient) -> None:
    writes = [(m, p) for m, p in routes(dev_client) if m != "get"]
    assert len(writes) >= 14
    for method, path in writes:
        assert send(dev_client, method, path, VIEWER) == 403, (method, path)


def test_an_admin_viewer_cannot_read_original_resumes(dev_client: TestClient) -> None:
    assert set(routes(dev_client)) >= EDITOR_READS
    for method, path in EDITOR_READS:
        assert send(dev_client, method, path, VIEWER) == 403, (method, path)


@pytest.mark.integration
@requires_services
def test_an_admin_viewer_reads_every_admin_route(clean_db: None, dev_client: TestClient) -> None:
    for method, path in routes(dev_client):
        if method == "get" and (method, path) not in EDITOR_READS:
            assert send(dev_client, method, path, VIEWER) not in (401, 403, 500), path


@pytest.mark.integration
@requires_services
def test_an_admin_editor_passes_every_role_check(clean_db: None, dev_client: TestClient) -> None:
    for method, path in routes(dev_client):
        if method != "get" and not path.endswith(("/run", "/import")):  # these enqueue or upload
            assert send(dev_client, method, path, EDITOR) not in (401, 403), (method, path)
