"""ml-service: internal-only FastAPI app (reachable only from api and worker).

Run with: uvicorn ml.service:create_app --factory

Endpoints
  GET  /healthz                 liveness, with the loaded taxonomy and model versions
  PUT  /taxonomy                load the skill taxonomy the API holds (its version is a content
                                hash; the API pushes it when a request answers 409)
  GET  /taxonomy                the version held, or null
  POST /parse                   raw file bytes; ?taxonomy_version= enables skill matching
  POST /extract-skills          skill proposals for a posting's text
  POST /match                   similarity of masked résumé sections to a posting
  POST /placement/predict       score one application with a promoted model
  POST /placement/embedding     a study model's BERT embedding of a record: status only, or
                                (compute=true, the embeddings worker) computed and cached
  POST /placement/explain       explain a study model's prediction (ml/explain; the explain
                                worker calls it: section SHAP needs many BERT encodings)
  POST /placement/whatif        change in calibrated probability per added skill
                                (ml/recommend/whatif.py; the recommend worker calls it)

Canonical names (the same handlers): POST /embed, /match, /predict, /explain, /recommend.

Internal only: no published port (docker-compose.yml) and, when ML_SERVICE_API_KEY is set (always
in compose), every route but /healthz needs the header X-Service-Key with that key. The serving
model is pinned by SERVING_MODEL_URI and SERVING_MODEL_SHA256: loaded at start-up (warm start),
and a request for any other artifact is refused (409 model_not_pinned).

Similarity resources (embedding model, TF-IDF artifact, weights) are read from the environment
(ml/similarity/*_from_env) and loaded once: at start-up when SIMILARITY_PRELOAD=true, else on
the first /match. Everything is local: no network call at request time.
"""

import hmac
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ml.parsing.antivirus import scanner_from_env
from ml.parsing.confidence import threshold_from_env
from ml.parsing.fields import SpacyOrgExtractor, _load_spacy
from ml.parsing.pipeline import ParserConfig, parse_document
from ml.parsing.schemas import ParseRejection, ParseResult
from ml.parsing.validation import FileRejectedError, FileType
from ml.skills.taxonomy import TaxonomyError, parse_taxonomy

TAXONOMY_OUT_OF_DATE = "taxonomy_out_of_date"


def config_from_env() -> ParserConfig:
    return ParserConfig(
        scanner=scanner_from_env(),
        orgs=SpacyOrgExtractor(os.environ.get("SPACY_MODEL", "en_core_web_sm")),
        threshold=threshold_from_env(),
    )


@dataclass
class SimilarityResources:
    embedder: Any
    lexical: Any
    weights: Any


def similarity_from_env() -> SimilarityResources:
    from ml.similarity.combine import weights_from_env
    from ml.similarity.embedding import embedding_from_env
    from ml.similarity.lexical import lexical_from_env

    return SimilarityResources(embedding_from_env(), lexical_from_env(), weights_from_env())


class TaxonomyIn(BaseModel):
    skills: list[dict[str, Any]]


class SectionIn(BaseModel):
    section_type: str
    text: str


class PostingSkillIn(BaseModel):
    canonical_name: str
    weight: float = Field(ge=0)
    requirement_type: str = "mandatory"


class MatchIn(BaseModel):
    taxonomy_version: str
    resume_sections: list[SectionIn]
    posting_text: str
    posting_skills: list[PostingSkillIn]


class PlacementIn(BaseModel):
    artifact_uri: str
    artifact_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    features: dict[str, Any] | None = None  # ml/placement models
    record: dict[str, Any] | None = None  # ml/placement_study models


class EmbeddingIn(BaseModel):
    artifact_uri: str
    artifact_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    record: dict[str, Any]
    compute: bool = False


class WhatIfIn(BaseModel):
    artifact_uri: str = Field(min_length=1, max_length=500)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    record: dict[str, Any]
    variants: dict[str, dict[str, Any]] = Field(max_length=50)


class VocabularyIn(BaseModel):
    artifact_uri: str = Field(min_length=1, max_length=500)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    texts: list[str] = Field(max_length=500)


class ExplainIn(BaseModel):
    artifact_uri: str
    artifact_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    explainer_uri: str
    explainer_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    record: dict[str, Any]


class ExtractIn(BaseModel):
    taxonomy_version: str
    text: str


def pinned_model() -> tuple[str, str] | None:
    uri, sha = os.environ.get("SERVING_MODEL_URI", ""), os.environ.get("SERVING_MODEL_SHA256", "")
    return (uri, sha) if uri and sha else None


def _not_pinned(uri: str, sha: str) -> JSONResponse | None:
    pin = pinned_model()
    if pin is not None and (uri, sha) != pin:
        return _problem(409, "model_not_pinned", "this artifact is not the pinned serving model")
    return None


def _problem(status: int, code: str, detail: str = "") -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "detail": detail})


def create_app(
    config: ParserConfig | None = None,
    *,
    similarity_resources: SimilarityResources | None = None,
) -> FastAPI:
    parser_config = config or config_from_env()
    state: dict[str, Any] = {"matcher": None, "similarity": similarity_resources}
    lock = threading.Lock()

    def similarity_res() -> SimilarityResources:
        with lock:
            if state["similarity"] is None:
                state["similarity"] = similarity_from_env()
            return state["similarity"]  # type: ignore[no-any-return]

    def matcher_for(version: str | None) -> Any:
        matcher = state["matcher"]
        if version is None:
            return None
        if matcher is None or matcher.taxonomy.version != version:
            return TAXONOMY_OUT_OF_DATE
        return matcher

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if isinstance(parser_config.orgs, SpacyOrgExtractor):
            _load_spacy(parser_config.orgs.model)  # fail at start-up, not on the first résumé
        if os.environ.get("SIMILARITY_PRELOAD", "").casefold() == "true":
            await run_in_threadpool(similarity_res)
        pin = pinned_model()
        if pin is not None:  # warm start: BERT and the Pipeline loaded before the first request
            from pathlib import Path

            from ml.placement_study import serve as study_serve

            model_dir = Path(
                os.environ.get("PLACEMENT_STUDY_MODEL_DIR", "/srv/models/placement_study")
            )
            await run_in_threadpool(study_serve.load, model_dir, *pin)
        yield

    app = FastAPI(title="campus-ml-service", docs_url=None, redoc_url=None, lifespan=lifespan)
    api_key = os.environ.get("ML_SERVICE_API_KEY", "")

    @app.middleware("http")
    async def require_service_key(request: Request, call_next: Any) -> Any:
        if api_key and request.url.path != "/healthz":
            sent = request.headers.get("X-Service-Key", "")
            if not hmac.compare_digest(sent.encode(), api_key.encode()):
                return _problem(401, "service_key_required", "X-Service-Key missing or wrong")
        return await call_next(request)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        sim = state["similarity"]
        return {
            "status": "ok",
            "taxonomy_version": state["matcher"].taxonomy.version if state["matcher"] else None,
            "embedding_model": sim.embedder.model_version if sim else None,
        }

    @app.put("/taxonomy", response_model=None)
    async def put_taxonomy(body: TaxonomyIn) -> JSONResponse | dict[str, Any]:
        from ml.skills.matcher import TaxonomySkillMatcher

        try:
            taxonomy = parse_taxonomy(body.skills)
        except TaxonomyError as exc:
            return _problem(422, "invalid_taxonomy", str(exc))
        state["matcher"] = TaxonomySkillMatcher(taxonomy)
        return {"version": taxonomy.version, "skills": len(taxonomy.skills)}

    @app.get("/taxonomy")
    async def get_taxonomy() -> dict[str, Any]:
        matcher = state["matcher"]
        return {"version": matcher.taxonomy.version if matcher else None}

    @app.post(
        "/parse",
        response_model=ParseResult,
        responses={422: {"model": ParseRejection}},
    )
    async def parse(
        request: Request,
        file_type: Annotated[FileType, Query()],
        taxonomy_version: Annotated[str | None, Query()] = None,
    ) -> ParseResult | JSONResponse:
        """Body: the raw file bytes (application/octet-stream)."""
        matcher = matcher_for(taxonomy_version)
        if matcher == TAXONOMY_OUT_OF_DATE:
            return _problem(409, TAXONOMY_OUT_OF_DATE)
        run_config = replace(parser_config, skills=matcher) if matcher else parser_config
        body = await request.body()
        try:
            return await run_in_threadpool(parse_document, file_type, body, run_config)
        except FileRejectedError as exc:
            rejection = ParseRejection(code=exc.code.value, detail=exc.detail)
            return JSONResponse(status_code=422, content=rejection.model_dump())

    @app.post("/extract-skills", response_model=None)
    async def extract_skills(body: ExtractIn) -> JSONResponse | dict[str, Any]:
        from ml.similarity.engine import propose_posting_skills

        matcher = matcher_for(body.taxonomy_version)
        if matcher == TAXONOMY_OUT_OF_DATE:
            return _problem(409, TAXONOMY_OUT_OF_DATE)
        return {
            "taxonomy_version": body.taxonomy_version,
            "matcher_version": matcher.version,
            "proposals": propose_posting_skills(body.text, matcher),
        }

    @app.post("/match", response_model=None)
    async def match(body: MatchIn) -> JSONResponse | dict[str, Any]:
        from ml.similarity.coverage import PostingSkill
        from ml.similarity.engine import ResumeSectionText, similarity

        matcher = matcher_for(body.taxonomy_version)
        if matcher == TAXONOMY_OUT_OF_DATE:
            return _problem(409, TAXONOMY_OUT_OF_DATE)
        res = await run_in_threadpool(similarity_res)
        return await run_in_threadpool(
            lambda: similarity(
                [ResumeSectionText(s.section_type, s.text) for s in body.resume_sections],
                body.posting_text,
                [PostingSkill(**s.model_dump()) for s in body.posting_skills],
                matcher=matcher,
                lexical=res.lexical,
                embedder=res.embedder,
                weights=res.weights,
            )
        )

    @app.post("/embed", response_model=None)
    @app.post("/placement/embedding", response_model=None)
    async def placement_embedding(body: EmbeddingIn) -> JSONResponse | dict[str, Any]:
        """Whether the record's embedding is cached; with compute=true, compute it once."""
        if (refused := _not_pinned(body.artifact_uri, body.artifact_sha256)) is not None:
            return refused
        from pathlib import Path

        from ml.placement_study import serve as study_serve

        model_dir = Path(os.environ.get("PLACEMENT_STUDY_MODEL_DIR", "/srv/models/placement_study"))
        try:
            artifact = await run_in_threadpool(
                study_serve.load, model_dir, body.artifact_uri, body.artifact_sha256
            )
        except study_serve.ArtifactError as exc:
            return _problem(404, "model_artifact_unavailable", str(exc))
        if not study_serve.is_study_artifact(artifact):
            return _problem(422, "wrong_input_for_model", "not a placement-study model")
        if body.compute:
            return await run_in_threadpool(study_serve.ensure_embedding, artifact, body.record)
        return study_serve.embedding_status(artifact, body.record)

    @app.post("/explain", response_model=None)
    @app.post("/placement/explain", response_model=None)
    async def placement_explain(body: ExplainIn) -> JSONResponse | dict[str, Any]:
        """Explain one prediction with the model's explainer bundle (loaded by sha256)."""
        if (refused := _not_pinned(body.artifact_uri, body.artifact_sha256)) is not None:
            return refused
        from pathlib import Path

        from ml.explain import serve as explain_serve
        from ml.placement_study import serve as study_serve

        model_dir = Path(os.environ.get("PLACEMENT_STUDY_MODEL_DIR", "/srv/models/placement_study"))
        try:
            artifact = await run_in_threadpool(
                study_serve.load, model_dir, body.artifact_uri, body.artifact_sha256
            )
            bundle = await run_in_threadpool(
                explain_serve.load, model_dir, body.explainer_uri, body.explainer_sha256
            )
        except (study_serve.ArtifactError, explain_serve.ExplainerError) as exc:
            return _problem(404, "explainer_unavailable", str(exc))
        try:
            return await run_in_threadpool(explain_serve.explain, artifact, bundle, body.record)
        except explain_serve.ExplainerError as exc:
            return _problem(422, "explainer_mismatch", str(exc))

    @app.post("/placement/vocabulary", response_model=None)
    async def placement_vocabulary(body: VocabularyIn) -> JSONResponse | dict[str, Any]:
        """Share of each text's TF-IDF terms in the serving model's vocabulary (domain shift)."""
        if (refused := _not_pinned(body.artifact_uri, body.artifact_sha256)) is not None:
            return refused
        from pathlib import Path

        from ml.placement_study import serve as study_serve

        model_dir = Path(os.environ.get("PLACEMENT_STUDY_MODEL_DIR", "/srv/models/placement_study"))
        try:
            artifact = await run_in_threadpool(
                study_serve.load, model_dir, body.artifact_uri, body.artifact_sha256
            )
        except study_serve.ArtifactError as exc:
            return _problem(404, "model_artifact_unavailable", str(exc))
        coverage = await run_in_threadpool(study_serve.vocabulary_coverage, artifact, body.texts)
        return {"coverage": coverage}

    @app.post("/recommend", response_model=None)
    @app.post("/placement/whatif", response_model=None)
    async def placement_whatif(body: WhatIfIn) -> JSONResponse | dict[str, Any]:
        """Score the record and each variant (one skill added) with the serving pipeline."""
        if (refused := _not_pinned(body.artifact_uri, body.artifact_sha256)) is not None:
            return refused
        from pathlib import Path

        from ml.placement_study import serve as study_serve
        from ml.recommend import whatif

        model_dir = Path(os.environ.get("PLACEMENT_STUDY_MODEL_DIR", "/srv/models/placement_study"))
        try:
            artifact = await run_in_threadpool(
                study_serve.load, model_dir, body.artifact_uri, body.artifact_sha256
            )
        except study_serve.ArtifactError as exc:
            return _problem(404, "model_artifact_unavailable", str(exc))
        if not study_serve.is_study_artifact(artifact):
            return _problem(422, "wrong_input_for_model", "not a placement-study model")

        def run() -> dict[str, Any]:
            with study_serve._EMBED_LOCK:  # one BERT computation at a time
                return whatif.what_if(artifact, body.record, body.variants)

        return await run_in_threadpool(run)

    @app.post("/predict", response_model=None)
    @app.post("/placement/predict", response_model=None)
    async def placement_predict(body: PlacementIn) -> JSONResponse | dict[str, Any]:
        """Score one application with a promoted model (loaded by fingerprint; no fitting)."""
        if (refused := _not_pinned(body.artifact_uri, body.artifact_sha256)) is not None:
            return refused
        from pathlib import Path

        from ml.placement import serve
        from ml.placement_study import serve as study_serve

        record = body.record
        study = record is not None
        model_dir = Path(
            os.environ.get("PLACEMENT_STUDY_MODEL_DIR", "/srv/models/placement_study")
            if study
            else os.environ.get("PLACEMENT_MODEL_DIR", "/srv/models/placement")
        )
        loader = study_serve if study else serve
        try:
            artifact = await run_in_threadpool(
                loader.load, model_dir, body.artifact_uri, body.artifact_sha256
            )
        except (serve.ArtifactError, study_serve.ArtifactError) as exc:
            return _problem(404, "model_artifact_unavailable", str(exc))
        if study != study_serve.is_study_artifact(artifact):
            return _problem(422, "wrong_input_for_model", "features/record do not fit the model")
        if record is not None:
            return await run_in_threadpool(study_serve.predict, artifact, record)
        if body.features is None:
            return _problem(422, "features_required", "features are required")
        return await run_in_threadpool(serve.predict, artifact, body.features)

    return app
