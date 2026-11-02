"""Serving a promoted placement-study model. Loads and predicts only: nothing here fits.

The artifact (ml/placement_study/select.py) holds ONE fitted sklearn Pipeline (representation
+ sigmoid-calibrated classifier), the Platt parameters fitted on bootstrap resamples of the
validation scores (the per-prediction interval), and the validation-chosen threshold with the
precision and recall at it. The raw classifier score for the interval is read from the same
Pipeline.

A model with the frozen BERT step needs the résumé's embedding. Encoding a new text takes
seconds on a CPU, so the API asks `embedding_status` first and, when the text is not cached,
leaves `ensure_embedding` to the embeddings worker. The cache is keyed by SHA-256 of (model
version, text): one computation per résumé text. The BERT weights are the image's, loaded
with local_files_only; their version must equal the registry pin, else the model is refused.
"""

import hashlib
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.data.synthetic_ubs import BANNER
from ml.role_study import resources
from ml.role_study.representations import RESOURCES

_EMBED_LOCK = threading.Lock()  # one BERT computation at a time; a waiting twin finds it cached


class ArtifactError(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _load(path: str, sha256: str) -> dict[str, Any]:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ArtifactError("model artifact fingerprint does not match the registry")
    artifact: dict[str, Any] = joblib.load(path)
    if artifact.get("resources"):
        config = dict(artifact["representations_config"])
        if os.environ.get("WORD2VEC_PATH"):  # the container's mount of the same vectors
            config["word2vec"] = {**config["word2vec"], "source": os.environ["WORD2VEC_PATH"]}
        if os.environ.get("STUDY_BERT_DIR"):  # the image's baked-in bert-base-uncased
            config["bert"] = {
                **config["bert"],
                "model_dir": os.environ["STUDY_BERT_DIR"],
                "cache_dir": os.environ.get("STUDY_BERT_CACHE", config["bert"]["cache_dir"]),
            }
        resources.load(set(artifact["resources"]), config)
    pin = artifact.get("embedding_model")
    if pin and str(RESOURCES["bert"].model_version) != pin["model_version"]:
        raise ArtifactError(
            f"the loaded BERT model is {RESOURCES['bert'].model_version}, the registry pins "
            f"{pin['model_version']}"
        )
    return artifact


def load(model_dir: Path, artifact_uri: str, sha256: str) -> dict[str, Any]:
    path = (model_dir / artifact_uri).resolve()
    if not path.is_relative_to(model_dir.resolve()) or not path.is_file():
        raise ArtifactError(f"model artifact not found: {artifact_uri}")
    return _load(str(path), sha256)


def is_study_artifact(artifact: dict[str, Any]) -> bool:
    return "pipeline" in artifact and "platt_bootstrap" in artifact


def band(probability: float, bands: dict[str, float]) -> str:
    if probability < bands["low_below"]:
        return "low"
    return "high" if probability >= bands["high_from"] else "medium"


# ----------------------------------------------------------------------------- embeddings


def needs_embedding(artifact: dict[str, Any]) -> bool:
    return "bert" in (artifact.get("resources") or [])


def embedding_status(artifact: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Whether scoring `record` needs a BERT embedding, and whether it is cached. Computes
    nothing."""
    if not needs_embedding(artifact):
        return {"needed": False, "cached": True, "text_key": None, "embedding_model": None}
    bert = RESOURCES["bert"]
    text = str(record["model_text"])  # what the pipeline's TextSelector hands to BERT
    return {
        "needed": True,
        "cached": bool(bert.has(text)),
        "text_key": bert.key(text),
        "embedding_model": str(bert.model_version),
    }


def ensure_embedding(artifact: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Compute and cache the record's embedding unless it is cached (the embeddings worker)."""
    with _EMBED_LOCK:
        status = embedding_status(artifact, record)
        start = time.perf_counter()
        if status["needed"] and not status["cached"]:
            RESOURCES["bert"].embed([str(record["model_text"])])
        seconds = time.perf_counter() - start
    return {**status, "computed": status["needed"] and not status["cached"], "seconds": seconds}


# ----------------------------------------------------------------------------- prediction


def raw_classifier(pipeline: Any) -> Any:
    """The uncalibrated classifier inside the calibrated step (a FrozenEstimator)."""
    return pipeline[-1].calibrated_classifiers_[0].estimator


def scores(artifact: dict[str, Any], records: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Calibrated probabilities and the raw classifier scores the bootstrap Platt fits use."""
    pipeline = artifact["pipeline"]
    features = pipeline[:-1].transform(records)
    probability = np.asarray(pipeline[-1].predict_proba(features))[:, 1].astype(float)
    clf = raw_classifier(pipeline)
    raw = np.ravel(
        clf.decision_function(features)
        if hasattr(clf, "decision_function")
        else clf.predict_proba(features)[:, 1]
    ).astype(float)
    return probability, raw


def platt_replicates(artifact: dict[str, Any], raw: Any) -> Any:
    """Probabilities under each bootstrap Platt fit: shape (n_replicates, n_records)."""
    params = np.asarray(artifact["platt_bootstrap"], dtype=float).reshape(-1, 2)
    return 1 / (1 + np.exp(-(params[:, :1] * np.asarray(raw)[None, :] + params[:, 1:])))


def predict(artifact: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    probabilities, raw = scores(artifact, [record])
    probability = float(probabilities[0])
    platt = list(platt_replicates(artifact, raw)[:, 0])
    lo, hi = (
        (float(np.percentile(platt, 2.5)), float(np.percentile(platt, 97.5)))
        if platt
        else (None, None)
    )
    threshold = float(artifact["threshold"])
    out = {
        "label": "likely_placed" if probability >= threshold else "unlikely_placed",
        "probability": probability,
        "interval": [lo, hi],
        "interval_note": "spread of the sigmoid calibration over bootstrap resamples of the "
        "validation scores; it does not include the uncertainty of refitting the classifier",
        "band": band(probability, artifact["bands"]),
        "threshold": threshold,
        "precision_at_threshold": artifact["validation_precision"],
        "recall_at_threshold": artifact["validation_recall"],
        "placed_rate": artifact["placed_rate"],
        "n_positives": artifact["n_positives"],
        "academics_used": bool(record.get("academics_stated")),
        "data_provenance": artifact["data_provenance"],
        "model_version": artifact["version"],
    }
    if artifact["data_provenance"] == "synthetic":
        out["banner"] = BANNER
    return out


# ----------------------------------------------------------------------------- domain shift


def _tfidf(obj: Any) -> Any | None:
    """The fitted TfidfVectorizer inside a pipeline, or None (a model without TF-IDF)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if isinstance(obj, TfidfVectorizer):
        return obj
    if not hasattr(obj, "get_params"):
        return None
    for value in obj.get_params(deep=False).values():
        children = value if isinstance(value, list | tuple) else [value]
        for child in children:
            child = child[1] if isinstance(child, tuple) and len(child) >= 2 else child
            if hasattr(child, "get_params") and (found := _tfidf(child)) is not None:
                return found
    return None


def vocabulary_coverage(artifact: dict[str, Any], texts: list[str]) -> list[float | None]:
    """Per text: the share of its TF-IDF terms (unigrams and bigrams, as the model analyses
    them) that are in the vocabulary fitted on the training split. Lower than the reference
    (metrics.vocabulary_reference) means the text uses words the model never saw."""
    vectorizer = _tfidf(artifact["pipeline"])
    if vectorizer is None:
        return [None] * len(texts)
    analyse = vectorizer.build_analyzer()
    vocab = vectorizer.vocabulary_
    out: list[float | None] = []
    for text in texts:
        terms = analyse(text)
        out.append(sum(t in vocab for t in terms) / len(terms) if terms else None)
    return out
