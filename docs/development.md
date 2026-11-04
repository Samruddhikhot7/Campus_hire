# Development

## First run

```bash
make install      # .venv with dev deps, pre-commit hooks, frontend npm ci
make up           # creates .env from .env.example if missing, builds, waits for all healthy
make migrate      # alembic upgrade head inside the api container
make check        # ruff + mypy + pytest
make down
```

Skills and similarity (docs/similarity.md):

```bash
make taxonomy-import         # loads data/taxonomy/draft_taxonomy_2026.csv (TAXONOMY=... for another)
make similarity-fit-tfidf    # fits the TF-IDF vocabulary on the curated résumés, then:
docker compose restart ml-service
```

Annotation and the role study (docs/annotation.md, docs/role_study.md):

```bash
make college-resumes-load    # the 144 curated résumés into the database (needs the taxonomy)
# annotate in the web app (Admin), then:
make annotation-agreement    # kappa / alpha / disagreements
make role-labels-export      # registers data/datasets/role_labels
make role-study              # the 12-combination study -> results/role_study/report.md
```

Placement (docs/placement.md):

```bash
make students-import FILE=... && make applications-import FILE=...
make placement-dataset && make placement-train   # gated: below the gate nothing is trained
```

- Web: http://127.0.0.1:5173 (proxies `/api/*` to the api)
- API: http://127.0.0.1:8000/healthz, /readyz, /docs

## Services (docker-compose.yml)

| Service    | Image                                   | User   | Networks                 | Host port |
|------------|-----------------------------------------|--------|--------------------------|-----------|
| web        | node:22-alpine (Vite dev server)        | 1000   | edge                     | 5173      |
| api        | python:3.11-slim (FastAPI)              | 10001  | edge, data, ml_internal  | 8000      |
| worker     | same image as api (RQ, `default` queue) | 10001  | data, ml_internal        | none      |
| embedding-worker | same image as api (RQ, `embeddings` queue) | 10001 | data, ml_internal | none |
| explain-worker | same image as api (RQ, `explain` queue) | 10001 | data, ml_internal | none |
| ml-service | python:3.11-slim (FastAPI)              | 10001  | ml_internal              | none      |
| postgres   | postgres:16-alpine                      | 70     | data                     | none      |
| redis      | redis:7.4-alpine (password required)    | 999    | data                     | none      |
| minio      | cgr.dev/chainguard/minio (by digest)    | 65532  | data                     | none      |

`data` and `ml_internal` are `internal: true` networks with no outbound traffic. ml-service sits
only on `ml_internal`, so only the api and the workers can reach it. Published ports bind to
127.0.0.1. Every container runs with `cap_drop: ALL` and `no-new-privileges`.

The `backend/` and `ml/` folders are mounted read-only into their containers. The api and
ml-service reload on code changes. `frontend/node_modules` lives in the `web_node_modules`
volume: after changing `package-lock.json`, run `docker compose down -v` (this also wipes the
database) or `docker volume rm campus_web_node_modules`. A quicker refresh is
`docker compose exec web npm ci && docker compose restart web`.

## Clean-stack acceptance (`make acceptance`)

`infra/scripts/acceptance.sh` starts a separate Compose project (`campus_accept`, API on
127.0.0.1:18000, web on 127.0.0.1:15173) with empty volumes, migrates it, imports the FIXTURE
taxonomy, registers the SIMULATION serving cell from `results/placement_study/` when it exists
(approved by a second editor, then promoted), runs the Playwright journeys in
`frontend/tests/e2e/` and removes the project with its volumes. Your development stack is not
touched. Needs `DEV_AUTH_ENABLED=true` in `.env`. The student journey applies to one posting
above and one below the fixed 0.25 and checks both branches.

## Health

- `GET /healthz`: liveness. Does not touch dependencies. Used by the container healthcheck.
- `GET /readyz`: probes postgres, redis, minio and ml-service. Returns 503 with per-check status
  when one fails. Error detail is only the exception type, so secrets cannot leak.

## Logging

All backend logs are one JSON object per line on stdout, carrying `request_id`. The id comes
from `X-Request-ID` when it is 8 to 64 characters of `[A-Za-z0-9-]`. Otherwise a new one is
generated, and either way it is echoed back in the response. `PiiScrubFilter` replaces e-mail
addresses with `[EMAIL]` and 10 to 15 digit phone numbers with `[PHONE]`. It covers the message,
string `extra` fields and tracebacks. Access logs record the path without the query string.

## Data guards

- `ml/datasets.py::open_dataset` is the only way ml/ code may obtain a dataset. It refuses a
  manifest (`dataset.json`) that is tagged synthetic, has no tag, has a fingerprint mismatch or
  sits under tests/fixtures/.
- `tests/test_no_synthetic_in_ml.py` fails if ml/ imports `tests`, `sklearn.datasets`, `faker`
  and similar packages, if it references fixture paths, or if it calls a raw loader
  (`read_csv`, `load_dataset`, ...) anywhere other than ml/datasets.py.
- The pre-commit hook `no-student-data` blocks anything under data/, and any .pdf, .docx or .csv
  outside tests/fixtures/. gitleaks scans for secrets.

## Dependency notes

- Docker Hub and quay.io no longer serve `minio/minio`. The Chainguard image publishes only
  `:latest` for free, so it is pinned by digest. To update it: `docker pull
  cgr.dev/chainguard/minio:latest`, then put the new digest in docker-compose.yml.
- torch is the CPU build, installed first from https://download.pytorch.org/whl/cpu (make
  install, ml.Dockerfile, CI), so pip never pulls the multi-GB CUDA build.
- The images run Python 3.11, so numpy is pinned to 2.4 and scipy to 1.17 (2.5 and 1.18 need
  3.12). The ml-service image is about 2.4 GB because it contains torch and bert-base-uncased.
- xgboost 3.3+ needs Python 3.12, so the pin is `>=3.2.0,<3.5` (3.2.0 on the 3.11 images).
- shap 0.52+ needs Python 3.12, so the pin is `>=0.51.0,<0.55` (0.51.0 on the 3.11 images, which
  makes SHAP explanations work in the ml-service image). Explainers are built at request time from
  stored arrays (`ml/explain/serve.py`), never unpickled, so the version difference is safe.
- The admin web screens use the interim X-Dev-Admin-Id/X-Dev-Role identity (DEV_AUTH_ENABLED).
  The student dashboard ([student_dashboard.md](student_dashboard.md)) uses X-Dev-Student-Id
  through `VITE_DEV_AUTH`, which compose sets from DEV_AUTH_ENABLED, until /auth/* (M9) exists.
- The frontend needs Node 22 (vite 8, vitest 5, jsdom 30). On a host with an older Node, run the
  tests in a container: `docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v "$PWD/frontend":/app -w /app node:22-slim npm test`.
- Starlette 1.x's TestClient needs `httpx2`, not `httpx`.
- pytest runs with `filterwarnings = error`, so deprecation warnings fail the suite.
