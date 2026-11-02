"""configs/role_study.yaml: defaults, merge and validation."""

import copy
from pathlib import Path
from typing import Any

import yaml

from ml.role_study import classifiers, representations

DEFAULTS: dict[str, Any] = {
    "study": "role_study",
    "dataset": "data/datasets/role_labels",
    "output_dir": "results/role_study",
    "seed": 20261031,
    "tasks": ["multilabel", "primary"],
    "min_positives_per_role": 10,
    "min_records": 30,
    "cv": {"repeats": 5, "folds": 5, "inner_folds": 3, "n_jobs": 1},
    "groups": {"shingle_size": 5, "num_perm": 128, "near_duplicate_jaccard": 0.5},
    "representations": {
        "main": list(representations.MAIN),
        "extra": [],
        "tfidf": {
            "ngram_range": [1, 2],
            "stop_words": "english",
            "max_features": 5000,
            "sublinear_tf": True,
        },
        "svd_components": 50,
        "pca_components": 50,
        "word2vec": {"source": "gensim:word2vec-google-news-300", "limit": None},
        "word2vec_fold_trained": {"vector_size": 100, "epochs": 30, "min_count": 2},
        "bert": {"model_dir": "data/models/hf/bert-base-uncased", "cache_dir": "data/cache/bert"},
    },
    "classifiers": {
        "main": list(classifiers.MAIN),
        "logreg": {"class_weight": "balanced", "grid": {"C": [0.1, 1.0, 10.0]}},
        "random_forest": {
            "n_estimators": 500,
            "grid": {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 3]},
        },
        "svc": {
            "grid": [
                {"kernel": ["linear"], "C": [0.1, 1.0, 10.0]},
                {"kernel": ["rbf"], "C": [1.0, 10.0], "gamma": ["scale"]},
            ]
        },
    },
    "controls": {
        "shuffled_labels": {"representation": "tfidf", "algorithm": "logreg"},
        "keyword_rules": {"min_hits": 1, "keywords": {}},
    },
    "bootstrap": {"samples": 1000},
    "learning_curve": {
        "fractions": [0.25, 0.5, 0.75, 1.0],
        "repeats": 1,
        "cells": [["tfidf", "logreg"], "best"],
    },
}


class ConfigError(ValueError):
    pass


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def validate(cfg: dict[str, Any]) -> dict[str, Any]:
    reps = cfg["representations"]
    for name in reps["main"] + reps["extra"]:
        if name not in representations.MAIN + representations.EXTRA:
            raise ConfigError(f"unknown representation {name!r}")
    for name in cfg["classifiers"]["main"]:
        if name not in classifiers.MAIN:
            raise ConfigError(f"unknown classifier {name!r}")
    for task in cfg["tasks"]:
        if task not in (classifiers.MULTILABEL, classifiers.PRIMARY):
            raise ConfigError(f"unknown task {task!r}")
    if "minilm" in str(reps["bert"].get("model_dir", "")).casefold():
        raise ConfigError("MiniLM is not allowed; use bert-base-uncased")
    if reps.get("svd_components", 50) > 50 or reps.get("pca_components", 50) > 50:
        raise ConfigError("SVD and PCA are capped at 50 components (about 115 training résumés)")
    if cfg["cv"]["repeats"] < 1 or cfg["cv"]["folds"] < 2 or cfg["cv"]["inner_folds"] < 2:
        raise ConfigError("cv needs repeats >= 1, folds >= 2, inner_folds >= 2")
    return cfg


def load(path: Path | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    return validate(_merge(_merge(DEFAULTS, raw or {}), overrides or {}))
