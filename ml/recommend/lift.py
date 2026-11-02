"""Skill lift on the training split, computed OFFLINE at training time and stored with the model
(metrics.skill_lift of the registry record). The what-if uses it for its candidates when no
posting is chosen; the training labels are never read at request time.

  lift(s) = placed rate among training résumés listing s / overall placed rate

with a percentile bootstrap interval over training rows. Skills listed in fewer than
`min_support` training résumés are left out (their rate is too noisy to rank).

    python -m ml.recommend.lift --provenance synthetic --config configs/placement_study.yaml
    (make placement-study-lift), then make placement-study-register.

SIMULATION: on the synthetic UBS data the lift is learned from simulated labels.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

TOP_K = 15
MIN_SUPPORT = 50
N_BOOT = 1000


def skill_lift(
    records: Sequence[dict[str, Any]],
    y: Any,
    *,
    top_k: int = TOP_K,
    min_support: int = MIN_SUPPORT,
    n_boot: int = N_BOOT,
    seed: int = 0,
    data_provenance: str,
) -> dict[str, Any]:
    labels = np.asarray(y, dtype=float)
    n = len(labels)
    names = sorted({s for r in records for s in r["skills"]})
    has = np.array([[s in set(r["skills"]) for s in names] for r in records], dtype=bool)
    support = has.sum(axis=0)
    keep = np.flatnonzero(support >= min_support)
    overall = float(labels.mean()) if n else 0.0
    out: dict[str, Any] = {
        "data_provenance": data_provenance,
        "split": "train",
        "n": n,
        "n_positives": int(labels.sum()),
        "min_support": min_support,
        "n_boot": n_boot,
        "seed": seed,
        "top": [],
    }
    if overall == 0 or len(keep) == 0:
        out["note"] = "no positives or no skill with enough support: no lift"
        return out
    with_rate = (has[:, keep] * labels[:, None]).sum(axis=0) / support[keep]
    lift = with_rate / overall
    rng = np.random.default_rng(seed)
    boots = np.full((n_boot, len(keep)), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, hb = labels[idx], has[idx][:, keep]
        base = yb.mean()
        cnt = hb.sum(axis=0)
        if base > 0:
            rate = np.divide(
                (hb * yb[:, None]).sum(axis=0), cnt, where=cnt > 0, out=np.full(len(keep), np.nan)
            )
            boots[b] = rate / base
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    order = sorted(range(len(keep)), key=lambda j: (-lift[j], names[keep[j]]))[:top_k]
    out["top"] = [
        {
            "skill": names[keep[j]],
            "lift": float(lift[j]),
            "interval": [float(lo[j]), float(hi[j])],
            "support": int(support[keep[j]]),
            "placed_rate_with": float(with_rate[j]),
        }
        for j in order
    ]
    out["overall_placed_rate"] = overall
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Skill lift on the training split (offline)")
    parser.add_argument("--provenance", choices=["synthetic", "real"])
    parser.add_argument("--config", type=Path, default=Path("configs/placement_study.yaml"))
    args = parser.parse_args(argv)
    if args.provenance != "synthetic":
        print(
            "refused: --provenance synthetic is required; the only registered model is the "
            "simulation study's serving cell (CLAUDE.md rule 1)",
            file=sys.stderr,
        )
        return 2
    import yaml

    from ml.data import synthetic_ubs

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train, _, _, _ = synthetic_ubs.load(
        provenance="synthetic",
        train_dir=Path(cfg["data"]["train_dir"]),
        test_dir=Path(cfg["data"]["test_dir"]),
    )
    rec_cfg = cfg.get("recommend") or {}
    result = skill_lift(
        train.records,
        train.y,
        top_k=int(rec_cfg.get("lift_top_k", TOP_K)),
        min_support=int(rec_cfg.get("lift_min_support", MIN_SUPPORT)),
        n_boot=int(rec_cfg.get("lift_bootstrap", N_BOOT)),
        seed=int(cfg["seed"]),
        data_provenance="synthetic",
    )
    registry = Path(cfg["output_dir"]) / "models" / "registry_serving_choice.json"
    record = json.loads(registry.read_text(encoding="utf-8"))
    record["metrics"]["skill_lift"] = result
    registry.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"skill lift: {len(result['top'])} skills written to {registry}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
