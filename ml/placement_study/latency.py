"""Latency of serving a new résumé with the serving cell (SIMULATION: synthetic résumé texts).

    python -m ml.placement_study.latency --provenance synthetic [--device cpu|cuda] [--n 30]

Encodes n test-split résumé texts with the frozen bert-base-uncased, uncached and one at a
time as the embeddings worker does, and times each (after one warm-up call). Then times the
registered serving_choice artifact's prediction for the same résumés with their embeddings
cached. Writes results/placement_study/latency_<device>.json. Without a CUDA device the cuda
run writes status "not measured" with the reason: no number is invented.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ml.data import synthetic_ubs
from ml.data.synthetic_ubs import BANNER, PROVENANCE
from ml.placement_study.run import load_config
from ml.similarity.embedding import HfMeanPoolEmbedding


def _cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown CPU"


def _summary(values: list[float]) -> dict[str, float]:
    a = np.asarray(values)
    return {
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
    }


def measure(cfg: dict[str, Any], device: str, n: int) -> dict[str, Any]:
    import torch

    from ml.placement_study import serve

    out: dict[str, Any] = {
        "data_provenance": PROVENANCE,
        "banner": BANNER,
        "device": device,
        "n": n,
    }
    if device == "cuda" and not torch.cuda.is_available():
        return {
            **out,
            "status": "not measured",
            "note": "no CUDA device on this machine (torch "
            f"{torch.__version__}, cuda available: False)",
        }
    _, _, test, _ = synthetic_ubs.load(
        provenance=PROVENANCE,
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    rng = np.random.default_rng(int(cfg["seed"]))
    records = [test.records[i] for i in rng.choice(len(test), n + 1, replace=False)]
    bert_cfg = cfg["representations"]["bert"]
    encoder = HfMeanPoolEmbedding(bert_cfg["model_dir"], max_tokens=512, device=device)
    start = time.perf_counter()
    encoder.embed([records[0]["model_text"]])  # warm-up, not counted
    first = time.perf_counter() - start
    seconds, chunks = [], []
    for r in records[1:]:
        text = str(r["model_text"])
        chunks.append(len(encoder._chunks(text)))
        start = time.perf_counter()
        encoder.embed([text])
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)

    registry = json.loads(
        (Path(cfg["output_dir"]) / "models" / "registry_serving_choice.json").read_text()
    )
    artifact = serve.load(
        Path(cfg["output_dir"]), registry["artifact_uri"], registry["artifact_sha256"]
    )
    predict_seconds = []
    for r in records[1:]:
        serve.ensure_embedding(artifact, r)  # cached already for the study's test texts
        start = time.perf_counter()
        serve.predict(artifact, r)
        predict_seconds.append(time.perf_counter() - start)
    return {
        **out,
        "status": "measured",
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else _cpu_name(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "embedding_model": encoder.model_version,
        "first_call_seconds": first,
        "encode_seconds": _summary(seconds),
        "median_chunks": float(np.median(chunks)),
        "max_chunks": int(max(chunks)),
        "predict_cached_seconds": _summary(predict_seconds),
        "model_version": artifact["version"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provenance", choices=["synthetic", "real"])
    parser.add_argument("--config", type=Path, default=Path("configs/placement_study.yaml"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args(argv)
    if args.provenance != PROVENANCE:
        print("refused: --provenance synthetic is required (CLAUDE.md rule 1)", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    result = measure(cfg, args.device, args.n)
    path = Path(cfg["output_dir"]) / f"latency_{args.device}.json"
    path.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "banner"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
