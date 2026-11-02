"""Explaining one prediction of a promoted placement-study model. Loads and explains only:
nothing here fits. The explainer bundle (ml/explain/build.py) is loaded by its SHA-256 from
the registry record and must belong to the same model version as the serving artifact.
"""

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.data.synthetic_ubs import BANNER
from ml.explain import methods
from ml.explain import sections as sec
from ml.explain import structured as st
from ml.explain.section_shap import explain_sections
from ml.placement_study.serve import raw_classifier


class ExplainerError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _load(path: str, sha256: str) -> dict[str, Any]:
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha256:
        raise ExplainerError("explainer fingerprint does not match the registry")
    bundle: dict[str, Any] = joblib.load(path)
    return bundle


def load(model_dir: Path, uri: str, sha256: str) -> dict[str, Any]:
    path = (model_dir / uri).resolve()
    if not path.is_relative_to(model_dir.resolve()) or not path.is_file():
        raise ExplainerError(f"explainer not found: {uri}")
    return _load(str(path), sha256)


def text_sha256(record: dict[str, Any]) -> str:
    return hashlib.sha256(str(record["model_text"]).encode()).hexdigest()


def _sections(artifact: dict[str, Any], bundle: dict[str, Any], record: dict[str, Any]) -> Any:
    pipeline = artifact["pipeline"]
    result = explain_sections(
        lambda rows: np.asarray(pipeline.predict_proba(list(rows)))[:, 1],
        record,
        **bundle["section_config"],
    )
    ordered = sorted(result["contributions"].items(), key=lambda kv: -kv[1])
    items = [{"section": p, "label": sec.LABELS[p], "contribution": v} for p, v in ordered]
    return {
        **result,
        "units": "calibrated probability",
        "contributions": items,
        "largest_positive": next((i for i in items if i["contribution"] > 0), None),
        "largest_negative": next((i for i in reversed(items) if i["contribution"] < 0), None),
        "sentences": methods.section_sentences(result, artifact["data_provenance"]),
        "note": methods.SECTION_NOTE,
        "global": bundle.get("global", {}).get("sections"),
    }


def _features(
    items: list[dict[str, Any]], provenance: str, units: str, extra: dict[str, Any]
) -> dict[str, Any]:
    top = methods.top_items(items)
    return {
        **extra,
        "units": units,
        "top_positive": top["positive"],
        "top_negative": top["negative"],
        "sentences": methods.feature_sentences(
            top["positive"] + top["negative"], provenance, units
        ),
    }


def _structured(artifact: dict[str, Any], bundle: dict[str, Any], record: dict[str, Any]) -> Any:
    pipeline = artifact["pipeline"]
    X = np.asarray(pipeline[:-1].transform([record]))
    clf = raw_classifier(pipeline).estimator
    names = pipeline.named_steps["features"].named_steps["structured"].feature_names()
    if hasattr(clf, "coef_"):
        base, values = st.linear_shap(clf, X, bundle["background"])
        algorithm, units = "shap.LinearExplainer", "log-odds"
    else:
        base, values = st.tree_shap(clf, X)
        algorithm, units = "shap.TreeExplainer", "probability before calibration"
    items = st.grouped(values[0], names, record)
    extra = {"method": "structured_shap", "algorithm": algorithm, "baseline": base}
    return _features(items, artifact["data_provenance"], units, extra)


def _tfidf(artifact: dict[str, Any], record: dict[str, Any]) -> Any:
    pipeline = artifact["pipeline"]
    result = st.tfidf_linear(pipeline, raw_classifier(pipeline).estimator, record)
    items = [
        {"feature": k, "label": k, "value": "in the text", "contribution": v, "academic": False}
        for k, v in result["contributions"].items()
    ]
    extra = {k: v for k, v in result.items() if k not in ("contributions", "units")}
    return _features(items, artifact["data_provenance"], "raw score", extra)


def _companion(companion: dict[str, Any], record: dict[str, Any], provenance: str) -> Any:
    cp = companion["pipeline"]
    X = np.asarray(cp[:-1].transform([record]))
    base, values = st.linear_shap(cp[-1], X, companion["background"])
    items = st.grouped(values[0], cp.named_steps["features"].feature_names(), record)
    fidelity = companion["fidelity"]
    extra = {
        "label": methods.COMPANION_LABEL.format(fidelity=fidelity["spearman"]),
        "model": companion["description"],
        "fidelity": fidelity,
        "baseline": base,
        "output": float(np.ravel(cp[-1].decision_function(X))[0]),
        "global": companion.get("global"),
    }
    out = _features(items, provenance, "log-odds of the companion model", extra)
    out["sentences"] = [f"Below: {extra['label']}.", *out["sentences"]]
    return out


def explain(
    artifact: dict[str, Any], bundle: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    if bundle["model_version"] != artifact["version"]:
        raise ExplainerError("the explainer belongs to another model version")
    provenance = artifact["data_provenance"]
    method = bundle["method"]
    if method == "section_shap":
        primary = _sections(artifact, bundle, record)
    elif method == "tfidf_linear":
        primary = _tfidf(artifact, record)
    else:
        primary = _structured(artifact, bundle, record)
    out: dict[str, Any] = {
        "data_provenance": provenance,
        "model_version": artifact["version"],
        "explainer_version": bundle["version"],
        "method": method,
        "text_sha256": text_sha256(record),
        "primary": primary,
        "companion": _companion(bundle["companion"], record, provenance)
        if bundle.get("companion")
        else None,
    }
    if provenance == "synthetic":
        out["banner"] = BANNER
    return out
