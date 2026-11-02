"""Client for the internal ml-service.

The skill taxonomy lives in the database; ml-service holds a copy in memory, identified by its
content hash (ml.skills.taxonomy.taxonomy_version). Calls that need it send the version; when
ml-service answers 409 taxonomy_out_of_date (after a restart, or an import), the client pushes
the database taxonomy and retries once.
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.parsing import ParseRejectionIn, ParseResultIn
from ml.skills.taxonomy import Taxonomy

TAXONOMY_OUT_OF_DATE = "taxonomy_out_of_date"


class MlServiceError(RuntimeError):
    """Transient: ml-service unreachable, timed out or answered unexpectedly. Retried."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ParseOutcome:
    result: ParseResultIn | None = None
    rejection: ParseRejectionIn | None = None


class ParseClient(Protocol):
    def parse(
        self, file_type: str, data: bytes, taxonomy: Taxonomy | None = None
    ) -> ParseOutcome: ...


class MlClient(ParseClient, Protocol):
    def extract_skills(self, text: str, taxonomy: Taxonomy) -> dict[str, Any]: ...

    def match(self, payload: dict[str, Any], taxonomy: Taxonomy) -> dict[str, Any]: ...

    def predict_placement(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        features: dict[str, Any] | None = None,
        record: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def placement_embedding(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        record: dict[str, Any],
        *,
        compute: bool = False,
    ) -> dict[str, Any]: ...

    def explain_placement(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        explainer_uri: str,
        explainer_sha256: str,
        record: dict[str, Any],
    ) -> dict[str, Any]: ...

    def whatif_placement(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        record: dict[str, Any],
        variants: dict[str, dict[str, Any]],
    ) -> dict[str, Any]: ...

    def vocabulary_coverage(
        self, artifact_uri: str, artifact_sha256: str, texts: list[str]
    ) -> list[float | None]: ...


class _OutOfDateError(Exception):
    pass


class _UnprocessableError(Exception):
    def __init__(self, body: bytes) -> None:
        super().__init__("422")
        self.body = body


class HttpMlClient:
    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.ml_service_url.rstrip("/")
        self.timeout = settings.ml_service_timeout
        self.explain_timeout = settings.ml_service_explain_timeout
        self.api_key = settings.ml_service_api_key
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("ML_SERVICE_URL must be http(s)")

    def _send(
        self, method: str, path: str, body: bytes, content_type: str, timeout: float | None = None
    ) -> bytes:
        request = urllib.request.Request(  # noqa: S310 - scheme checked in __init__
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers={"Content-Type": content_type, "X-Service-Key": self.api_key},
        )
        try:
            with urllib.request.urlopen(  # noqa: S310
                request, timeout=timeout or self.timeout
            ) as response:
                return bytes(response.read())
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            if exc.code == 409 and TAXONOMY_OUT_OF_DATE.encode() in payload:
                raise _OutOfDateError from exc
            if exc.code == 422:
                raise _UnprocessableError(payload) from exc
            raise MlServiceError(f"ml_service_http_{exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise MlServiceError("ml_service_unreachable") from exc

    def _json(self, method: str, path: str, payload: Any, timeout: float | None = None) -> Any:
        body = self._send(
            method, path, json.dumps(payload).encode(), "application/json", timeout=timeout
        )
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise MlServiceError("ml_service_bad_response") from exc

    def push_taxonomy(self, taxonomy: Taxonomy) -> None:
        try:
            self._json("PUT", "/taxonomy", {"skills": [s.to_dict() for s in taxonomy.skills]})
        except _UnprocessableError as exc:
            raise MlServiceError("ml_service_rejected_taxonomy") from exc

    def _with_taxonomy(self, taxonomy: Taxonomy | None, call: Any) -> Any:
        try:
            return call()
        except _OutOfDateError:
            if taxonomy is None:
                raise MlServiceError("ml_service_bad_response") from None
            self.push_taxonomy(taxonomy)
            try:
                return call()
            except _OutOfDateError:
                raise MlServiceError("ml_service_taxonomy_mismatch") from None

    def parse(self, file_type: str, data: bytes, taxonomy: Taxonomy | None = None) -> ParseOutcome:
        query = f"?file_type={file_type}"
        if taxonomy is not None:
            query += f"&taxonomy_version={taxonomy.version}"

        def call() -> ParseOutcome:
            try:
                body = self._send("POST", f"/parse{query}", data, "application/octet-stream")
            except _UnprocessableError as exc:
                try:
                    return ParseOutcome(rejection=ParseRejectionIn.model_validate_json(exc.body))
                except ValidationError:
                    raise MlServiceError("ml_service_http_422") from exc
            try:
                return ParseOutcome(result=ParseResultIn.model_validate_json(body))
            except ValidationError as exc:
                raise MlServiceError("ml_service_bad_response") from exc

        return self._with_taxonomy(taxonomy, call)  # type: ignore[no-any-return]

    def extract_skills(self, text: str, taxonomy: Taxonomy) -> dict[str, Any]:
        payload = {"taxonomy_version": taxonomy.version, "text": text}
        return self._with_taxonomy(  # type: ignore[no-any-return]
            taxonomy, lambda: self._json("POST", "/extract-skills", payload)
        )

    def match(self, payload: dict[str, Any], taxonomy: Taxonomy) -> dict[str, Any]:
        body = {**payload, "taxonomy_version": taxonomy.version}
        return self._with_taxonomy(  # type: ignore[no-any-return]
            taxonomy, lambda: self._json("POST", "/match", body)
        )

    def predict_placement(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        features: dict[str, Any] | None = None,
        record: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """`features` for an ml/placement model, `record` for an ml/placement_study model."""
        payload = {
            "artifact_uri": artifact_uri,
            "artifact_sha256": artifact_sha256,
            "features": features,
            "record": record,
        }
        try:
            out: dict[str, Any] = self._json("POST", "/placement/predict", payload)
        except _UnprocessableError as exc:
            raise MlServiceError("ml_service_http_422") from exc
        return out

    def placement_embedding(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        record: dict[str, Any],
        *,
        compute: bool = False,
    ) -> dict[str, Any]:
        """A study model's BERT embedding of `record`: {needed, cached} (compute=False), or
        computed once and cached by text hash (compute=True, the embeddings worker)."""
        payload = {
            "artifact_uri": artifact_uri,
            "artifact_sha256": artifact_sha256,
            "record": record,
            "compute": compute,
        }
        try:
            out: dict[str, Any] = self._json("POST", "/placement/embedding", payload)
        except _UnprocessableError as exc:
            raise MlServiceError("ml_service_http_422") from exc
        return out

    def explain_placement(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        explainer_uri: str,
        explainer_sha256: str,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Explain a study model's prediction of `record` (slow: the explain worker calls it)."""
        payload = {
            "artifact_uri": artifact_uri,
            "artifact_sha256": artifact_sha256,
            "explainer_uri": explainer_uri,
            "explainer_sha256": explainer_sha256,
            "record": record,
        }
        try:
            out: dict[str, Any] = self._json(
                "POST", "/placement/explain", payload, timeout=self.explain_timeout
            )
        except _UnprocessableError as exc:
            raise MlServiceError("ml_service_http_422") from exc
        return out

    def whatif_placement(
        self,
        artifact_uri: str,
        artifact_sha256: str,
        record: dict[str, Any],
        variants: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Change in probability per added skill (slow: the recommend worker calls it)."""
        payload = {
            "artifact_uri": artifact_uri,
            "artifact_sha256": artifact_sha256,
            "record": record,
            "variants": variants,
        }
        try:
            out: dict[str, Any] = self._json(
                "POST", "/placement/whatif", payload, timeout=self.explain_timeout
            )
        except _UnprocessableError as exc:
            raise MlServiceError("ml_service_http_422") from exc
        return out

    def vocabulary_coverage(
        self, artifact_uri: str, artifact_sha256: str, texts: list[str]
    ) -> list[float | None]:
        payload = {"artifact_uri": artifact_uri, "artifact_sha256": artifact_sha256, "texts": texts}
        out: dict[str, Any] = self._json("POST", "/placement/vocabulary", payload)
        return list(out["coverage"])


# The parse job's name for the client; kept so its indirection point reads the same.
HttpParseClient = HttpMlClient
