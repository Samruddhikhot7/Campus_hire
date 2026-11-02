"""Inter-annotator agreement and consensus labels. Standard library only (the api image has no
numpy), so the admin API and the study use the same code.

Role labels: one annotation per (résumé, annotator), {"roles": [...], "primary": role | null}.
  * Cohen's kappa per role for every annotator pair with at least MIN_OVERLAP shared résumés,
    on the binary "suits this role" decision; with exactly two annotators that is the kappa.
  * A résumé is flagged when its annotators disagree on any role or on the primary role.
  * Consensus: a role is positive when a strict majority of the résumé's annotators chose it
    (with two annotators: both). The primary role is the majority choice, or None on a tie.

Fit ratings: 1-5 per (résumé, posting version, rater). Krippendorff's alpha (ordinal); a pair is
flagged when its ratings span 2 or more points.
"""

import itertools
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MIN_OVERLAP = 5
KAPPA_TARGET = 0.6
ALPHA_TARGET = 0.6
RATING_SPREAD_FLAG = 2


@dataclass(frozen=True)
class RoleLabel:
    item_id: str
    annotator_id: str
    roles: frozenset[str]
    primary: str | None


@dataclass(frozen=True)
class Rating:
    item_id: str  # "<resume>|<posting version>"
    rater_id: str
    rating: int


def cohen_kappa(a: Sequence[object], b: Sequence[object]) -> float | None:
    """Cohen's kappa of two equal-length label sequences. None if undefined (one category)."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two non-empty sequences of equal length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if expected == 1:
        return None  # both annotators used a single, identical category throughout
    return (observed - expected) / (1 - expected)


def krippendorff_alpha(units: Iterable[Sequence[float]], metric: str = "ordinal") -> float | None:
    """Alpha over units (the ratings of one item). Units with fewer than 2 ratings are ignored.

    Coincidence-matrix form (Krippendorff, Content Analysis, ch. 12). Metrics: "interval"
    (squared difference) or "ordinal" (squared cumulative-frequency distance).
    """
    pairable = [list(u) for u in units if len(u) >= 2]
    values = sorted({v for u in pairable for v in u})
    if len(values) < 2:
        return None if not pairable else 1.0
    index = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = [[0.0] * k for _ in range(k)]
    for unit in pairable:
        counts = [0] * k
        for v in unit:
            counts[index[v]] += 1
        for c in range(k):
            for d in range(k):
                pairs = counts[c] * counts[d] - (counts[c] if c == d else 0)
                o[c][d] += pairs / (len(unit) - 1)
    n_c = [sum(row) for row in o]
    n = sum(n_c)
    if metric == "interval":
        delta = [[(values[c] - values[d]) ** 2 for d in range(k)] for c in range(k)]
    elif metric == "ordinal":
        cum = list(itertools.accumulate(n_c))
        delta = [[0.0] * k for _ in range(k)]
        for c in range(k):
            for d in range(k):
                lo, hi = min(c, d), max(c, d)
                between = cum[hi] - (cum[lo - 1] if lo > 0 else 0)
                delta[c][d] = (between - (n_c[c] + n_c[d]) / 2) ** 2
    else:
        raise ValueError(f"unknown metric {metric}")
    observed = sum(o[c][d] * delta[c][d] for c in range(k) for d in range(k))
    expected = sum(n_c[c] * n_c[d] * delta[c][d] for c in range(k) for d in range(k))
    if expected == 0:
        return 1.0
    return 1 - (n - 1) * observed / expected


def _by_item(labels: Iterable[RoleLabel]) -> dict[str, dict[str, RoleLabel]]:
    out: dict[str, dict[str, RoleLabel]] = defaultdict(dict)
    for label in labels:
        out[label.item_id][label.annotator_id] = label
    return out


def role_agreement(labels: Sequence[RoleLabel], roles: Sequence[str]) -> dict[str, Any]:
    items = _by_item(labels)
    annotators = sorted({a for per in items.values() for a in per})
    pairs: list[dict[str, Any]] = []
    for a, b in itertools.combinations(annotators, 2):
        shared = sorted(i for i, per in items.items() if a in per and b in per)
        if len(shared) < MIN_OVERLAP:
            continue
        per_role: dict[str, float | None] = {}
        for role in roles:
            per_role[role] = cohen_kappa(
                [role in items[i][a].roles for i in shared],
                [role in items[i][b].roles for i in shared],
            )
        primary = cohen_kappa(
            [items[i][a].primary or "" for i in shared], [items[i][b].primary or "" for i in shared]
        )
        pairs.append(
            {
                "annotators": [a, b],
                "n_shared": len(shared),
                "kappa_per_role": per_role,
                "kappa_primary": primary,
            }
        )
    kappa_per_role: dict[str, float | None] = {}
    for role in roles:
        values = [p["kappa_per_role"][role] for p in pairs if p["kappa_per_role"][role] is not None]
        kappa_per_role[role] = sum(values) / len(values) if values else None
    flagged = []
    for item_id, per in sorted(items.items()):
        if len(per) < 2:
            continue
        role_sets = [lab.roles for lab in per.values()]
        disputed = sorted(set().union(*role_sets) - frozenset.intersection(*role_sets))
        primaries = {lab.primary for lab in per.values()}
        if disputed or len(primaries) > 1:
            flagged.append(
                {
                    "resume_id": item_id,
                    "n_annotators": len(per),
                    "disputed_roles": disputed,
                    "primary_disagrees": len(primaries) > 1,
                }
            )
    return {
        "roles": list(roles),
        "n_resumes": len(items),
        "n_resumes_double_annotated": sum(len(p) >= 2 for p in items.values()),
        "annotators": annotators,
        "pairs": pairs,
        "kappa_per_role": kappa_per_role,
        "kappa_target": KAPPA_TARGET,
        "kappa_note": (
            "mean over annotator pairs with at least "
            f"{MIN_OVERLAP} shared résumés; with two annotators it is their Cohen's kappa"
        ),
        "flagged": flagged,
    }


def consensus(per_annotator: Mapping[str, RoleLabel], roles: Sequence[str]) -> dict[str, Any]:
    n = len(per_annotator)
    votes = Counter(r for lab in per_annotator.values() for r in lab.roles)
    positive = [r for r in roles if votes[r] * 2 > n]
    primary_votes = Counter(lab.primary for lab in per_annotator.values() if lab.primary)
    top = primary_votes.most_common(2)
    primary = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None
    if primary is not None and primary_votes[primary] * 2 <= n:
        primary = None
    return {"roles": positive, "primary_role": primary, "n_annotators": n}


def rating_agreement(ratings: Sequence[Rating]) -> dict[str, Any]:
    units: dict[str, list[int]] = defaultdict(list)
    for r in ratings:
        units[r.item_id].append(r.rating)
    alpha = krippendorff_alpha([[float(v) for v in u] for u in units.values()])
    flagged = [
        {"pair": item, "ratings": sorted(vals), "spread": max(vals) - min(vals)}
        for item, vals in sorted(units.items())
        if len(vals) >= 2 and max(vals) - min(vals) >= RATING_SPREAD_FLAG
    ]
    return {
        "n_pairs": len(units),
        "n_pairs_multi_rated": sum(len(v) >= 2 for v in units.values()),
        "n_raters": len({r.rater_id for r in ratings}),
        "krippendorff_alpha_ordinal": alpha,
        "alpha_target": ALPHA_TARGET,
        "flagged": flagged,
    }
