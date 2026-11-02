"""The four representations of the study (docs/architecture.md), as sklearn transformers.

Everything fitted to data (TF-IDF vocabulary and IDF, TruncatedSVD, PCA, the IDF weights of
the Word2Vec mean, the fold-trained Word2Vec arm) is a step of the Pipeline built here, so it
is refitted on every training fold and on every inner grid-search split. Pretrained Word2Vec and
frozen BERT have nothing fitted to the data; their vectors are looked up through `RESOURCES` by
key, so sklearn's clone() never copies a large model, and BERT vectors are cached by text hash
(ml/similarity/embedding.CachedEmbedding), which cannot leak because nothing is learned.

    tfidf            TF-IDF (1-2 grams, English stop words, 5,000 terms, sublinear tf, L2)
    word2vec         mean of pretrained vectors of known words, L2
    tfidf_word2vec   [TF-IDF -> TruncatedSVD(<=50) -> L2] + [IDF-weighted Word2Vec mean -> L2]
    tfidf_bert       [TF-IDF -> TruncatedSVD(<=50) -> L2] + [BERT mean-pool -> PCA(<=50) -> L2]
    word2vec_fold_trained  (extra arm, weak by design) Word2Vec trained on the training fold
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

MAIN = ("tfidf", "word2vec", "tfidf_word2vec", "tfidf_bert")
EXTRA = ("word2vec_fold_trained",)
WEAK_BY_DESIGN = "weak by design: Word2Vec trained on ~115 résumés per fold"
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*[A-Za-z0-9+#]|[A-Za-z]")
MASK = re.compile(r"\[[A-Z_]+\]")

# key -> loaded resource (gensim KeyedVectors, an EmbeddingModel). Filled by the runner.
RESOURCES: dict[str, Any] = {}


def register_resource(key: str, resource: Any) -> None:
    RESOURCES[key] = resource


def resource(key: str) -> Any:
    try:
        return RESOURCES[key]
    except KeyError:
        raise RuntimeError(f"resource {key!r} not loaded (ml/role_study/resources.py)") from None


def tokens(text: str) -> list[str]:
    return TOKEN.findall(MASK.sub(" ", text))


def _texts(X: Any) -> list[str]:
    return [str(x) for x in X]


def _l2(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms == 0, 1.0, norms)


def _lookup(kv: Any, token: str) -> np.ndarray | None:
    for candidate in (token, token.lower()):
        if candidate in kv.key_to_index:
            return np.asarray(kv[candidate], dtype=np.float64)
    return None


class Word2VecMean(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Mean of the pretrained vectors of known words, L2-normalised. Nothing is fitted."""

    def __init__(self, vectors: str = "word2vec") -> None:
        self.vectors = vectors

    def fit(self, X: Any, y: Any = None) -> "Word2VecMean":
        self.dim_ = int(resource(self.vectors).vector_size)
        return self

    def transform(self, X: Any) -> np.ndarray:
        kv = resource(self.vectors)
        out = np.zeros((len(X), self.dim_))
        for i, text in enumerate(_texts(X)):
            found = [v for t in tokens(text) if (v := _lookup(kv, t)) is not None]
            if found:
                out[i] = np.mean(found, axis=0)
        return _l2(out)


class IdfWeightedWord2Vec(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """IDF-weighted mean of pretrained vectors; the IDF is fitted on the training texts."""

    def __init__(self, vectors: str = "word2vec") -> None:
        self.vectors = vectors

    def fit(self, X: Any, y: Any = None) -> "IdfWeightedWord2Vec":
        docs = _texts(X)
        df: Counter[str] = Counter()
        for text in docs:
            df.update({t.lower() for t in tokens(text)})
        n = len(docs)
        self.idf_ = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.unseen_idf_ = math.log(1 + n) + 1
        self.dim_ = int(resource(self.vectors).vector_size)
        return self

    def transform(self, X: Any) -> np.ndarray:
        kv = resource(self.vectors)
        out = np.zeros((len(X), self.dim_))
        for i, text in enumerate(_texts(X)):
            total, weight = np.zeros(self.dim_), 0.0
            for t in tokens(text):
                v = _lookup(kv, t)
                if v is not None:
                    w = self.idf_.get(t.lower(), self.unseen_idf_)
                    total += w * v
                    weight += w
            if weight:
                out[i] = total / weight
        return _l2(out)


class FoldTrainedWord2Vec(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Extra arm, weak by design: Word2Vec trained from scratch on the training fold only."""

    def __init__(
        self, vector_size: int = 100, epochs: int = 30, min_count: int = 2, seed: int = 0
    ) -> None:
        self.vector_size = vector_size
        self.epochs = epochs
        self.min_count = min_count
        self.seed = seed

    def fit(self, X: Any, y: Any = None) -> "FoldTrainedWord2Vec":
        from gensim.models import Word2Vec

        sentences = [[t.lower() for t in tokens(text)] for text in _texts(X)]
        model = Word2Vec(
            sentences,
            vector_size=self.vector_size,
            min_count=self.min_count,
            epochs=self.epochs,
            seed=self.seed,
            workers=1,  # deterministic
        )
        self.kv_ = model.wv
        return self

    def transform(self, X: Any) -> np.ndarray:
        out = np.zeros((len(X), self.vector_size))
        for i, text in enumerate(_texts(X)):
            found = [self.kv_[t.lower()] for t in tokens(text) if t.lower() in self.kv_]
            if found:
                out[i] = np.mean(found, axis=0)
        return _l2(out)


class BertFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Frozen bert-base-uncased mean-pooled vectors (510-token chunks). Nothing is fitted."""

    def __init__(self, embedder: str = "bert") -> None:
        self.embedder = embedder

    def fit(self, X: Any, y: Any = None) -> "BertFeatures":
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(resource(self.embedder).embed(_texts(X)), dtype=np.float64)


class CappedTruncatedSVD(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """TruncatedSVD with at most `max_components`, fewer if the fold is too small."""

    def __init__(self, max_components: int = 50, random_state: int = 0) -> None:
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "CappedTruncatedSVD":
        k = max(1, min(self.max_components, X.shape[0] - 1, X.shape[1] - 1))
        self.svd_ = TruncatedSVD(n_components=k, random_state=self.random_state).fit(X)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(self.svd_.transform(X))


class CappedPCA(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """PCA with at most `max_components`, fewer if the fold is too small."""

    def __init__(self, max_components: int = 50, random_state: int = 0) -> None:
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "CappedPCA":
        k = max(1, min(self.max_components, X.shape[0] - 1, X.shape[1]))
        self.pca_ = PCA(n_components=k, random_state=self.random_state).fit(X)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(self.pca_.transform(X))


def tfidf(cfg: dict[str, Any]) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=tuple(cfg.get("ngram_range", (1, 2))),
        stop_words=cfg.get("stop_words", "english"),
        max_features=cfg.get("max_features", 5000),
        sublinear_tf=cfg.get("sublinear_tf", True),
        norm="l2",
        lowercase=True,
    )


def _tfidf_svd(cfg: dict[str, Any], seed: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", tfidf(cfg["tfidf"])),
            ("svd", CappedTruncatedSVD(cfg.get("svd_components", 50), random_state=seed)),
            ("l2", Normalizer()),
        ]
    )


def build(name: str, cfg: dict[str, Any], seed: int) -> Any:
    """A new, unfitted transformer for representation `name`."""
    if name == "tfidf":
        return tfidf(cfg["tfidf"])
    if name == "word2vec":
        return Word2VecMean("word2vec")
    if name == "tfidf_word2vec":
        return FeatureUnion(
            [
                ("tfidf_svd", _tfidf_svd(cfg, seed)),
                (
                    "w2v_idf",
                    Pipeline([("w2v", IdfWeightedWord2Vec("word2vec")), ("l2", Normalizer())]),
                ),
            ]
        )
    if name == "tfidf_bert":
        return FeatureUnion(
            [
                ("tfidf_svd", _tfidf_svd(cfg, seed)),
                (
                    "bert",
                    Pipeline(
                        [
                            ("bert", BertFeatures("bert")),
                            ("pca", CappedPCA(cfg.get("pca_components", 50), random_state=seed)),
                            ("l2", Normalizer()),
                        ]
                    ),
                ),
            ]
        )
    if name == "word2vec_fold_trained":
        w2v = cfg.get("word2vec_fold_trained", {})
        return FoldTrainedWord2Vec(
            vector_size=w2v.get("vector_size", 100),
            epochs=w2v.get("epochs", 30),
            min_count=w2v.get("min_count", 2),
            seed=seed,
        )
    raise ValueError(f"unknown representation {name!r}")


def needs(names: Sequence[str]) -> set[str]:
    """Resources the representations need loaded."""
    out = set()
    if {"word2vec", "tfidf_word2vec"} & set(names):
        out.add("word2vec")
    if "tfidf_bert" in names:
        out.add("bert")
    return out
