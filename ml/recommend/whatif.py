"""Method 2, the model-based what-if: a second opinion from the serving model.

For each candidate skill, the skill is added to the skills section of the résumé text (and to its
skill list), the record is rebuilt with ml/placement_study/real_record.py, and the full serving
pipeline scores it again. The answer per skill is the change in calibrated probability, with an
interval from the model's bootstrap: each bootstrap Platt fit is applied to the base and to the
changed raw score, and the 2.5th and 97.5th percentiles of the differences are reported.

Candidates: the posting's skills the student lacks or, with no posting, the stored skill lift
(ml/recommend/lift.py, computed offline from the training split). Training labels are never read
here. This module only scores; nothing is fitted. The embeddings worker side (ml-service) runs
it, never the API request, because BERT is slow on a CPU.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ml.placement_study import serve
from ml.recommend.whatif_inputs import (  # noqa: F401 - re-exported
    CANDIDATES_WITHOUT_POSTING,
    LABEL_REAL,
    LABEL_SYNTHETIC,
    add_skill_to_text,
    label,
)


def what_if(
    artifact: dict[str, Any], base: dict[str, Any], variants: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Change in calibrated probability per candidate skill, largest first."""
    names = list(variants)
    probabilities, raw = serve.scores(artifact, [base, *(variants[n] for n in names)])
    replicates = serve.platt_replicates(artifact, raw)  # (n_boot, 1 + n)
    results: list[dict[str, Any]] = []
    for i, name in enumerate(names, start=1):
        delta = float(probabilities[i] - probabilities[0])
        spread = replicates[:, i] - replicates[:, 0]
        lo, hi = (
            (float(np.percentile(spread, 2.5)), float(np.percentile(spread, 97.5)))
            if len(spread)
            else (None, None)
        )
        results.append(
            {
                "skill": name,
                "delta": delta,
                "interval": [lo, hi],
                "probability_with": float(probabilities[i]),
            }
        )
    results.sort(key=lambda r: (-r["delta"], r["skill"]))
    provenance = str(artifact["data_provenance"])
    return {
        "baseline_probability": float(probabilities[0]),
        "results": results,
        "interval_note": "spread over the model's bootstrap Platt fits; it does not include "
        "the uncertainty of refitting the classifier",
        "label": label(provenance),
        "data_provenance": provenance,
        "model_version": artifact["version"],
    }


def rank(results: Sequence[Mapping[str, Any]]) -> list[str]:
    return [str(r["skill"]) for r in results]
