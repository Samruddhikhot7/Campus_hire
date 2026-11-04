COMPOSE ?= docker compose
VENV    ?= .venv
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu
PYTHON  := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)

.DEFAULT_GOAL := help
.PHONY: help install up down migrate test test-services test-services-down test-integration lint typecheck check parse-eval college-import placement-sim fixtures datasets-register placement-study-embed placement-study placement-study-select placement-study-latency placement-study-explain placement-study-register placement-study-lift recommend-catalogues-import recommend-eval feedback-eval placement-study-vocabulary real-dataset-register study-worker client web-test web-e2e acceptance

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install:  ## Create .venv, install dev dependencies and git hooks
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install --index-url $(TORCH_CPU_INDEX) "torch~=2.15.0"
	$(VENV)/bin/pip install -e ".[dev,ml-service,ml-train]"
	$(VENV)/bin/pre-commit install
	cd frontend && npm ci

.env:
	cp .env.example .env
	@echo "Created .env from .env.example. Replace the change-me values."

up: .env  ## Build and start every service, wait until all are healthy
	@mkdir -p results/placement results/placement_study data/models/similarity data/results/college_2026_import data/results/similarity_validation  # bind mounts, owned by you
	$(COMPOSE) up -d --build --wait

down:  ## Stop every service (volumes are kept)
	$(COMPOSE) down

migrate:  ## Apply Alembic migrations inside the api container
	$(COMPOSE) exec api alembic upgrade head

test:  ## Run pytest (integration tests skip unless RUN_INTEGRATION=1)
	$(PYTHON) -m pytest

# Throwaway postgres and redis on loopback ports for integration tests.
TEST_PG_PORT    ?= 55432
TEST_REDIS_PORT ?= 56379
TEST_ENV = RUN_INTEGRATION=1 RUN_SIMULATION_DATA=1 POSTGRES_HOST=127.0.0.1 POSTGRES_PORT=$(TEST_PG_PORT) \
	POSTGRES_DB=campus_test POSTGRES_USER=campus POSTGRES_PASSWORD=test-only-password \
	REDIS_HOST=127.0.0.1 REDIS_PORT=$(TEST_REDIS_PORT) REDIS_PASSWORD=

test-services:  ## Start throwaway postgres and redis for integration tests
	docker run -d --rm --name campus-test-pg -p 127.0.0.1:$(TEST_PG_PORT):5432 \
		-e POSTGRES_DB=campus_test -e POSTGRES_USER=campus -e POSTGRES_PASSWORD=test-only-password \
		postgres:16-alpine
	docker run -d --rm --name campus-test-redis -p 127.0.0.1:$(TEST_REDIS_PORT):6379 redis:7.4-alpine
	until docker exec campus-test-pg pg_isready -U campus -d campus_test >/dev/null 2>&1; do sleep 1; done

test-services-down:  ## Stop the integration test services
	docker stop campus-test-pg campus-test-redis

test-integration:  ## Run all tests against the throwaway services (make test-services first)
	$(TEST_ENV) $(PYTHON) -m pytest

lint:  ## ruff lint and format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck:  ## mypy (strict on backend/app)
	$(PYTHON) -m mypy

check: lint typecheck test  ## lint + typecheck + test

parse-eval:  ## Evaluate the parser on annotated real résumés (data/datasets/parsing_eval)
	$(PYTHON) -m ml.parsing.evaluate --dataset data/datasets/parsing_eval

COLLEGE_RAW ?= data/datasets/college_2026_raw
college-import:  ## Curate the registered college export (mask PII, normalise, quality report)
	$(PYTHON) -m ml.curation.college_import curate --raw $(COLLEGE_RAW) \
		--out data/datasets/college_2026_curated --report data/results/college_2026_import

placement-sim:  ## Train/evaluate the placement model on the SIMULATED UBS datasets (results labelled SIMULATED)
	$(PYTHON) -m ml.placement.train_simulated

TAXONOMY ?= data/taxonomy/draft_taxonomy_2026.csv
taxonomy-import:  ## Import a skill taxonomy CSV/JSON into the running stack (TAXONOMY=file)
	$(COMPOSE) exec -T api python -m app.services.taxonomy import - \
		--format $(patsubst .%,%,$(suffix $(TAXONOMY))) < $(TAXONOMY)

similarity-fit-tfidf:  ## Fit the TF-IDF vocabulary on the curated real résumés (offline)
	$(PYTHON) -m ml.similarity.lexical fit --dataset data/datasets/college_2026_curated \
		--out data/models/similarity/tfidf

similarity-export:  ## Export stored similarity scores (ids only) for validation
	@mkdir -p data/results
	$(COMPOSE) exec -T api python -m app.services.similarity_export > data/results/similarity_scores.jsonl

similarity-validate:  ## Agreement, rank metrics and (with enough ratings) NNLS weights
	$(PYTHON) -m ml.similarity.validate || [ $$? -eq 2 ]  # 2: no usable ratings yet (not an error)

COLLEGE_CURATED ?= data/datasets/college_2026_curated
college-resumes-load:  ## Load the curated college résumés into the database for annotation
	$(COMPOSE) exec -T api python -m app.services.college_resumes load \
		--dataset-name college_2026 < $(COLLEGE_CURATED)/records.jsonl

annotation-agreement:  ## Print the annotation agreement report (kappa, alpha, disagreements)
	$(COMPOSE) exec -T api python -m app.services.annotations agreement

role-labels-export:  ## Export consensus role labels and register data/datasets/role_labels
	@mkdir -p data/exports
	$(COMPOSE) exec -T api python -m app.services.annotations export-roles > data/exports/role_labels.json
	$(PYTHON) -m ml.role_study.register role_labels --out data/datasets/role_labels \
		--consent-from $(COLLEGE_CURATED) < data/exports/role_labels.json

fit-ratings-export:  ## Export fit ratings and register data/datasets/fit_ratings
	@mkdir -p data/exports
	$(COMPOSE) exec -T api python -m app.services.annotations export-ratings > data/exports/fit_ratings.json
	$(PYTHON) -m ml.role_study.register fit_ratings --out data/datasets/fit_ratings \
		--consent-from $(COLLEGE_CURATED) < data/exports/fit_ratings.json

ROLE_STUDY_CONFIG ?= configs/role_study.yaml
role-study:  ## The 12-combination study; writes results/role_study/ and imports into experiments
	$(PYTHON) -m ml.role_study.run --config $(ROLE_STUDY_CONFIG)
	$(COMPOSE) exec -T api python -m app.services.experiments import < results/role_study/results.json

PLACEMENT_CONFIG ?= configs/placement.yaml
students-import:  ## Import verified academic records (FILE=students.jsonl)
	$(COMPOSE) exec -T api python -m app.services.ground_truth students < $(FILE)

applications-import:  ## Import application outcomes (FILE=applications.jsonl)
	$(COMPOSE) exec -T api python -m app.services.ground_truth applications < $(FILE)

placement-dataset:  ## Export applications and register data/datasets/placement_applications
	@mkdir -p data/exports
	$(COMPOSE) exec -T api python -m app.services.placement_dataset export > data/exports/placement.json
	$(PYTHON) -m ml.placement.register --out data/datasets/placement_applications \
		--consent-from $(COLLEGE_CURATED) < data/exports/placement.json

placement-audit:  ## Leakage audit of the placement dataset
	$(PYTHON) -m ml.placement.leakage --config $(PLACEMENT_CONFIG)

placement-train:  ## Gated training; records the run (or the gate failure) in model_registry
	@status=0; $(PYTHON) -m ml.placement.train --config $(PLACEMENT_CONFIG) || status=$$?; \
	latest=$$(ls -1d results/placement/*/ 2>/dev/null | tail -1); \
	if [ -n "$$latest" ] && [ -f "$$latest/registry.json" ]; then \
		$(COMPOSE) exec -T api python -m app.services.model_registry import < "$$latest/registry.json"; fi; \
	exit $$status

STUDY_CONFIG ?= configs/placement_study.yaml
STUDY_ENV = HF_HUB_OFFLINE=1

datasets-register:  ## Register the SIMULATED UBS datasets in the datasets table
	for d in data/datasets/ubs_simulation_train data/datasets/ubs_simulation_test; do \
		$(COMPOSE) exec -T api python -m app.services.datasets register --task placement_selection \
			< $$d/dataset.json || exit 1; done

placement-study-embed:  ## SIMULATION: precompute the frozen BERT embeddings (resumable)
	$(STUDY_ENV) $(PYTHON) -m ml.placement_study.embed --provenance synthetic

placement-study:  ## SIMULATION: run the placement study (CELLS=a,b for a subset)
	$(STUDY_ENV) $(PYTHON) -m ml.placement_study.run --provenance synthetic --config $(STUDY_CONFIG) \
		$(if $(CELLS),--cells $(CELLS),)

placement-study-select:  ## SIMULATION: register the serving cell (the rule's outcome goes to report.md only)
	$(STUDY_ENV) $(PYTHON) -m ml.placement_study.select --provenance synthetic --config $(STUDY_CONFIG)

placement-study-latency:  ## SIMULATION: time BERT encoding of new résumés (CPU; DEVICE=cuda for a GPU)
	$(STUDY_ENV) $(PYTHON) -m ml.placement_study.latency --provenance synthetic --config $(STUDY_CONFIG) \
		--device $(or $(DEVICE),cpu)
	$(STUDY_ENV) $(PYTHON) -m ml.placement_study.run --provenance synthetic --config $(STUDY_CONFIG) \
		--aggregate-only

placement-study-explain:  ## SIMULATION: build the serving cell's explainer (section SHAP, companion)
	$(STUDY_ENV) $(PYTHON) -m ml.explain.build --provenance synthetic --config $(STUDY_CONFIG) \
		$(if $(GLOBAL_N),--global-n $(GLOBAL_N),)

placement-study-register:  ## Import the serving cell's record into model_registry (never promoted automatically)
	$(COMPOSE) exec -T api python -m app.services.model_registry import \
		< results/placement_study/models/registry_serving_choice.json

placement-study-lift:  ## SIMULATION: skill lift on the training split, stored in the serving cell's record
	$(STUDY_ENV) $(PYTHON) -m ml.recommend.lift --provenance synthetic --config $(STUDY_CONFIG)

# No default: data/taxonomy/prerequisites.csv and resources.csv are inactive, unreviewed drafts
# and are never loaded (docs/recommend.md). Each file needs a verification manifest bound to its
# SHA-256 (docs/catalogue_verification_schema.json).
recommend-catalogues-import:  ## Load a verified catalogue (PREREQUISITES=f PREREQUISITES_VERIFICATION=m.json, RESOURCES=f RESOURCES_VERIFICATION=m.json)
	@if [ -n "$(PREREQUISITES)" ]; then \
		if [ ! -f "$(PREREQUISITES_VERIFICATION)" ]; then echo "refused: PREREQUISITES_VERIFICATION=<manifest.json> is required (docs/catalogue_verification_schema.json)"; exit 2; fi; \
		$(COMPOSE) exec -T api python -m app.services.catalogues prerequisites \
			--verification-b64 "$$(base64 -w0 < "$(PREREQUISITES_VERIFICATION)")" < "$(PREREQUISITES)" || exit $$?; \
	else echo "no prerequisites file given: recommendations are ordered by priority only"; fi
	@if [ -n "$(RESOURCES)" ]; then \
		if [ ! -f "$(RESOURCES_VERIFICATION)" ]; then echo "refused: RESOURCES_VERIFICATION=<manifest.json> is required (docs/catalogue_verification_schema.json)"; exit 2; fi; \
		$(COMPOSE) exec -T api python -m app.services.catalogues resources \
			--verification-b64 "$$(base64 -w0 < "$(RESOURCES_VERIFICATION)")" < "$(RESOURCES)" || exit $$?; \
	else echo "no resources file given: every skill shows \"no curated resource yet\""; fi

RECOMMEND_RATINGS ?= data/annotations/recommendation_ratings.json
recommend-eval:  ## Precision at 5 from faculty ratings (PROVENANCE=real|synthetic, required); never creates ratings
	$(PYTHON) -m ml.recommend.evaluate $(if $(PROVENANCE),--provenance $(PROVENANCE),) --ratings $(RECOMMEND_RATINGS)

FEEDBACK_LABELS ?= data/annotations/feedback_labels.jsonl
feedback-eval:  ## Feedback aspect sentiment: stratified CV, bootstrap intervals (PROVENANCE required; FINETUNE=1 for BERT)
	$(PYTHON) -m ml.feedback.evaluate $(if $(PROVENANCE),--provenance $(PROVENANCE),) --labels $(FEEDBACK_LABELS) \
		$(if $(FINETUNE),--finetune,)

placement-study-vocabulary:  ## SIMULATION: vocabulary-coverage reference for the real-data check
	$(STUDY_ENV) $(PYTHON) -m ml.placement_study.vocabulary --provenance synthetic --config $(STUDY_CONFIG)

real-dataset-register:  ## Register the real college dataset (provenance real) via its loader adapter
	$(COMPOSE) exec -T realcheck-worker python -m app.services.realcheck register

study-worker:  ## Run the `study` queue on the host (.venv has the training dependencies)
	PYTHONPATH=backend:. REDIS_HOST=127.0.0.1 $(PYTHON) -m app.worker --queue study

web-test:  ## Vitest component tests of the student and admin dashboards (Node 22)
	cd frontend && npm test

web-e2e:  ## Playwright end-to-end test against the running stack (make up; DEV_AUTH_ENABLED=true)
	cd frontend && npm run test:e2e

acceptance:  ## Clean-stack acceptance: throwaway compose project, FIXTURE data, Playwright, torn down
	infra/scripts/acceptance.sh

client:  ## Export docs/openapi.json and generate the TypeScript client into frontend/src/api
	$(PYTHON) infra/scripts/gen_client.py

fixtures:  ## Regenerate the hand-written FIXTURE files in tests/fixtures
	$(PYTHON) tests/fixtures/make_fixtures.py
	$(PYTHON) tests/fixtures/make_role_study_fixture.py
	$(PYTHON) tests/fixtures/make_placement_fixture.py
	$(PYTHON) tests/fixtures/make_study_results_fixture.py
