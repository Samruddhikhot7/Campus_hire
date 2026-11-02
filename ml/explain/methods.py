"""Which explanation a serving model gets, and the plain associational wording.

  structured models                      SHAP on the structured features (Linear or Tree)
  TF-IDF with a linear classifier        exact coefficient x TF-IDF contributions
  any other text model (tfidf_bert, ...) SHAP over résumé sections through the full pipeline,
                                         plus a companion model for finer detail
Embedding, SVD and PCA dimensions are never explained: no method names one.

Every set of sentences on synthetic provenance ends with SIMULATED_NOTE.
"""

from typing import Any

from ml.explain import sections as sec
from ml.placement_study import cells as cl

SIMULATED_NOTE = "Learned from simulated outcomes."
SECTION_NOTE = (
    "These are contributions of whole sections of your résumé to the model's estimate, not "
    "reasons tied to particular words or skills, and not advice on what would change the result."
)
COMPANION_LABEL = "explained by a companion model, fidelity = {fidelity:.2f}"


def choose_method(arm: str, params: dict[str, Any] | None = None) -> str:
    a = cl.arm(arm)
    if a.representation == "structured":
        return "structured_shap"
    linear = a.classifier == "logreg" or (
        a.classifier == "svc" and (params or {}).get("kernel") == "linear"
    )
    if a.representation == "tfidf" and linear:
        return "tfidf_linear"
    if a.representation in cl.REPRESENTATIONS or a.representation == "hybrid":
        return "section_shap"
    raise ValueError(f"no explanation method for {arm!r}")


def _direction(value: float) -> str:
    return "a higher" if value > 0 else "a lower"


def _close(sentences: list[str], provenance: str) -> list[str]:
    return [*sentences, SIMULATED_NOTE] if provenance == "synthetic" else sentences


def section_sentences(result: dict[str, Any], provenance: str, top: int = 2) -> list[str]:
    items = sorted(result["contributions"].items(), key=lambda kv: kv[1])
    negative = [kv for kv in items if kv[1] < 0][:top]
    positive = [kv for kv in reversed(items) if kv[1] > 0][:top]
    out = [
        f"{sec.LABELS[p]} is associated with {_direction(v)} estimate ({v:+.3f} in probability)."
        for p, v in positive + negative
    ]
    if not out:
        out = ["No section moves the model's estimate away from that of an empty résumé."]
    return _close([*out, SECTION_NOTE], provenance)


def feature_sentences(items: list[dict[str, Any]], provenance: str, units: str) -> list[str]:
    out = [
        f"{i['label'].capitalize()} ({i['value']}) is associated with "
        f"{_direction(i['contribution'])} score ({i['contribution']:+.3f} {units})."
        for i in items
    ]
    return _close(out, provenance)


def top_items(items: list[dict[str, Any]], k: int = 5) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(items, key=lambda i: i["contribution"])
    return {
        "positive": [i for i in reversed(ordered) if i["contribution"] > 0][:k],
        "negative": [i for i in ordered if i["contribution"] < 0][:k],
    }
