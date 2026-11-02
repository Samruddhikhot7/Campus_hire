"""configs/placement.yaml: load and validate."""

from pathlib import Path
from typing import Any

import yaml

from ml.role_study.config import _merge

REQUIRED = ("task", "dataset", "output_dir", "seed", "gate", "features")


class ConfigError(ValueError):
    pass


def validate(cfg: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ConfigError(f"placement config missing: {', '.join(missing)}")
    for key in ("min_positives_overall", "min_positives_holdout", "min_positives_per_predictor"):
        value = cfg["gate"].get(key)
        if not isinstance(value, int | float) or value < 0:
            raise ConfigError(f"gate.{key} must be a non-negative number")
    excluded = {e.casefold() for e in cfg.get("excluded_features", [])}
    for kind in ("numeric", "categorical"):
        for name in cfg["features"].get(kind, {}):
            if name.casefold() in excluded:
                raise ConfigError(f"feature {name!r} is on the excluded list")
    return cfg


def load(path: Path | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    base = Path(__file__).resolve().parents[2] / "configs" / "placement.yaml"
    raw = yaml.safe_load(Path(path or base).read_text(encoding="utf-8"))
    return validate(_merge(raw, overrides or {}))
