"""Precompute frozen bert-base-uncased embeddings of every model_text the study needs, into the
disk cache keyed by text hash (leak-free: nothing is fitted on them). Resumable: cached texts
are skipped.

    python -m ml.placement_study.embed --provenance synthetic [--cache data/cache/bert]
"""

import argparse
import sys
import time
from pathlib import Path

from ml.data import synthetic_ubs
from ml.similarity.embedding import CachedEmbedding, HfMeanPoolEmbedding

BERT_DIR = Path("data/models/hf/bert-base-uncased")
CHUNK = 64


def texts_needed(provenance: str) -> list[str]:
    train, validation, test, _ = synthetic_ubs.load(provenance=provenance)
    stripped = synthetic_ubs.without_academics(test)
    ordered = [r["model_text"] for f in (validation, test) for r in f.records]
    ordered += [r["model_text"] for r in stripped.records]
    ordered += [r["model_text"] for r in train.records]
    return list(dict.fromkeys(ordered))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provenance", required=True, choices=["synthetic"])
    parser.add_argument("--cache", type=Path, default=Path("data/cache/bert"))
    parser.add_argument("--model-dir", type=Path, default=BERT_DIR)
    args = parser.parse_args(argv)
    texts = texts_needed(args.provenance)
    embedder = CachedEmbedding(HfMeanPoolEmbedding(str(args.model_dir)), args.cache)
    todo = [t for t in texts if not (args.cache / f"{embedder.key(t)}.npy").is_file()]
    print(f"{len(texts)} texts, {len(texts) - len(todo)} cached, {len(todo)} to embed", flush=True)
    start = time.time()
    for i in range(0, len(todo), CHUNK):
        embedder.embed(todo[i : i + CHUNK])
        done = i + len(todo[i : i + CHUNK])
        rate = done / max(time.time() - start, 1e-9)
        print(
            f"{done}/{len(todo)} ({rate:.1f}/s, ~{(len(todo) - done) / rate / 60:.0f} min left)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
