"""What a fitted representation looks like and what it ran on, recorded with every arm.

representation(rep, texts)  vocabulary size of each TF-IDF, explained variance of each SVD and
                            PCA, the share of training tokens with a pretrained word vector,
                            and the feature dimension. Read from the fitted Pipeline only:
                            nothing is fitted here.
environment()               Python, platform and the versions of the libraries that shape the
                            results.
"""

import importlib.metadata
import platform
from collections.abc import Sequence
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from ml.role_study import representations as rs

LIBRARIES = ("numpy", "scipy", "scikit-learn", "torch", "transformers", "gensim", "shap")


def _walk(est: Any, path: str = "") -> list[tuple[str, Any]]:
    """Every (path, estimator) inside nested Pipelines and FeatureUnions."""
    found = [(path or "root", est)]
    for name, child in getattr(est, "steps", None) or getattr(est, "transformer_list", None) or []:
        found += _walk(child, f"{path}/{name}" if path else name)
    return found


def _coverage(vectors: str, texts: Sequence[str]) -> float | None:
    """The share of tokens with a vector, looked up as Word2VecMean does (as is, then lower)."""
    kv = rs.RESOURCES.get(vectors)
    if kv is None:
        return None
    vocabulary = kv.key_to_index
    total = known = 0
    for text in texts:
        for token in rs.tokens(text):
            total += 1
            known += token in vocabulary or token.lower() in vocabulary
    return known / total if total else None


def representation(rep: Any, texts: Sequence[str], dimension: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "feature_dimension": dimension,
        "tfidf_vocabulary": {},
        "svd_explained_variance": {},
        "pca_explained_variance": {},
        "embedding_coverage": {},
    }
    for path, est in _walk(rep):
        if isinstance(est, TfidfVectorizer) and hasattr(est, "vocabulary_"):
            out["tfidf_vocabulary"][path] = len(est.vocabulary_)
        elif isinstance(est, rs.CappedTruncatedSVD) and hasattr(est, "svd_"):
            out["svd_explained_variance"][path] = {
                "components": int(est.svd_.n_components),
                "explained_variance": float(est.svd_.explained_variance_ratio_.sum()),
            }
        elif isinstance(est, rs.CappedPCA) and hasattr(est, "pca_"):
            out["pca_explained_variance"][path] = {
                "components": int(est.pca_.n_components_),
                "explained_variance": float(est.pca_.explained_variance_ratio_.sum()),
            }
        elif isinstance(est, rs.Word2VecMean | rs.IdfWeightedWord2Vec):
            out["embedding_coverage"][path] = {
                "kind": "share of training tokens with a pretrained vector",
                "value": _coverage(est.vectors, texts),
            }
        elif isinstance(est, rs.BertFeatures):
            out["embedding_coverage"][path] = {
                "kind": "frozen BERT word pieces (chunked): no out-of-vocabulary tokens",
                "value": None,
            }
    return out


def environment() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "libraries": versions,
    }
