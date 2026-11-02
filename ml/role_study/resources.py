"""Load the pretrained resources the representations look up (never fitted to the data).

word2vec.source:
  "gensim:<name>"   gensim.downloader, e.g. gensim:word2vec-google-news-300 (1.6 GB download,
                    cached in ~/gensim-data; needs network once)
  a local path      .kv (gensim KeyedVectors.save), .bin (binary word2vec format) or
                    .txt / .vec (text word2vec format)
  word2vec.limit    load only the first N (most frequent) words, to bound memory
bert.model_dir      local bert-base-uncased directory (MiniLM is refused by HfMeanPoolEmbedding)
bert.cache_dir      raw-embedding cache keyed by text hash (leak-free: nothing is fitted)
bert.revision       optional pin: the directory's REVISION file must match it, else refused
"""

from pathlib import Path
from typing import Any

from ml.role_study.representations import register_resource
from ml.similarity.embedding import CachedEmbedding, HfMeanPoolEmbedding


class ResourceError(RuntimeError):
    pass


def load_word2vec(cfg: dict[str, Any]) -> Any:
    from gensim.models import KeyedVectors

    source = str(cfg.get("source", ""))
    limit = cfg.get("limit")
    if source.startswith("gensim:"):
        import gensim.downloader

        return gensim.downloader.load(source.removeprefix("gensim:"))
    path = Path(source).expanduser()
    if not path.is_file():
        raise ResourceError(
            f"word2vec vectors not found at {path}: set word2vec.source to a local file or to "
            "gensim:word2vec-google-news-300"
        )
    if path.suffix == ".kv":
        return KeyedVectors.load(str(path), mmap="r")
    binary = bool(cfg.get("binary", path.suffix == ".bin" or path.name.endswith(".bin.gz")))
    return KeyedVectors.load_word2vec_format(str(path), binary=binary, limit=limit)


def load_bert(cfg: dict[str, Any]) -> Any:
    model_dir = Path(str(cfg.get("model_dir", "")))
    if not model_dir.is_dir():
        raise ResourceError(f"bert model directory not found: {model_dir}")
    pinned = cfg.get("revision")
    revision_file = model_dir / "REVISION"
    found = revision_file.read_text().strip() if revision_file.is_file() else None
    if pinned and found != pinned:
        raise ResourceError(
            f"bert model at {model_dir} is revision {found}, but the config pins {pinned}"
        )
    cache = cfg.get("cache_dir")
    return CachedEmbedding(HfMeanPoolEmbedding(str(model_dir), max_tokens=512), cache)


def load(needed: set[str], cfg: dict[str, Any]) -> dict[str, str]:
    """Load and register what is needed (unless a test registered it already); return versions."""
    from ml.role_study.representations import RESOURCES

    versions = {}
    if "word2vec" in needed:
        if "word2vec" not in RESOURCES:
            register_resource("word2vec", load_word2vec(cfg["word2vec"]))
        kv = RESOURCES["word2vec"]
        versions["word2vec"] = (
            f"{cfg['word2vec'].get('source')}:{len(kv.key_to_index)}x{kv.vector_size}"
        )
    if "bert" in needed:
        if "bert" not in RESOURCES:
            register_resource("bert", load_bert(cfg["bert"]))
        versions["bert"] = str(RESOURCES["bert"].model_version)
    return versions
