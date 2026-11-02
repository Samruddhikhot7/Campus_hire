"""Why a similarity score is low, the skill categories and job-specific suggestions
(docs/architecture.md, "Requirements update 2026-11-02"; docs/recommend.md).

Everything here is deterministic and built only from stored numbers and names:
  reasons      the stored similarity result: the score against the fixed threshold, each
               signal's exact contribution w x s and the points it did not add w x (1 - s)
               (the combined score is their sum, ml/similarity/combine.py), and the posting
               skills the similarity score did not find, with their share of the skill weight.
  categories   Method 1's evidence per posting skill (ml/recommend/plan.py), from the confirmed
               profile: matched, weak or missing. Each skill also says whether the similarity
               score found it in the résumé text, because the two sources can differ.
  suggestions  fixed templates filled with this posting's own skill names and title and the
               student's own evidence, plus curated resources only. Nothing is generated, no
               skill is suggested that the posting does not list, and no suggestion tells a
               student to claim a skill they do not have (CLAUDE.md rule 8).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from app.core.threshold import SIMILARITY_THRESHOLD, score_100
from ml.recommend import plan

SIGNALS = {
    "coverage": "Skill coverage",
    "lexical": "Wording (TF-IDF)",
    "semantic": "Meaning (BERT)",
}
MAX_SUGGESTIONS = 10
SUGGESTION_NOTE = (
    "Only add a skill you have really used. These suggestions come from this posting's listed "
    "skills and your confirmed profile; they are not a promise of selection."
)
CATEGORY_SOURCE = (
    "From your confirmed profile. counted_in_similarity says whether the similarity score found "
    "the skill in your résumé's text."
)


def _points(value: float) -> float:
    """A share of the 0-to-1 score as points out of 100, one decimal (display only)."""
    return round(100 * value, 1)


def _names(rows: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join(str(r["skill"]) for r in rows)


def _signals(match: Mapping[str, Any]) -> list[dict[str, Any]]:
    weights = match.get("weights") or {}
    out: list[dict[str, Any]] = []
    for key, label in SIGNALS.items():
        value, weight = match.get(key), weights.get(key)
        if value is None or weight is None:
            out.append({"signal": key, "label": label, "available": False})
            continue
        v = min(max(float(value), 0.0), 1.0)
        out.append(
            {
                "signal": key,
                "label": label,
                "available": True,
                "score": value,
                "score_100": score_100(value),
                "weight": weight,
                "contribution": round(weight * v, 6),
                "not_added": round(weight * (1 - v), 6),
            }
        )
    return sorted(out, key=lambda r: (not r["available"], -r.get("not_added", 0.0)))


def _signal_text(row: Mapping[str, Any]) -> str:
    got, best = _points(row["contribution"]), _points(row["weight"])
    head = f"{row['label']} added {got} of its {best} possible points"
    if row["signal"] == "coverage":
        return f"{head}: your résumé shows {row['score_100']}% of this posting's skill weight."
    if row["signal"] == "lexical":
        return f"{head}: the wording overlap with the job description is {row['score_100']}/100."
    return (
        f"{head}: the meaning similarity of your skills, projects and experience to the job "
        f"description is {row['score_100']}/100."
    )


def low_score_reasons(match: Mapping[str, Any]) -> dict[str, Any]:
    """Why the stored similarity score is below the threshold. `match` is the analysis S2
    payload (app/services/match_job.py::match_stage)."""
    score = match.get("score")
    shown, cut = score_100(score), score_100(SIMILARITY_THRESHOLD)
    signals = _signals(match)
    reasons: list[dict[str, Any]] = []
    if score is None or shown is None or cut is None:
        summary = "No similarity score could be computed for this posting."
        short = None
    else:
        short = cut - shown
        summary = (
            f"Your similarity score is {shown} out of 100 and the threshold is {cut}, "
            f"so it is {short} point{'' if short == 1 else 's'} short."
        )
        for row in signals:
            if row["available"] and row["not_added"] > 0:
                reasons.append({"code": f"{row['signal']}_low", "text": _signal_text(row)})
    for row in signals:
        if not row["available"]:
            reasons.append(
                {
                    "code": f"{row['signal']}_not_computed",
                    "text": f"{row['label']} could not be computed, so the score uses the other "
                    "signals only.",
                }
            )
    matched = list(match.get("matched_skills") or [])
    missing = list(match.get("missing_skills") or [])
    total = sum(float(r.get("weight") or 0) for r in matched + missing)
    for kind in ("mandatory", "preferred"):
        of_kind = [r for r in matched + missing if r.get("requirement_type") == kind]
        absent = [r for r in missing if r.get("requirement_type") == kind]
        if not absent:
            continue
        share = sum(float(r.get("weight") or 0) for r in absent) / total if total else None
        weight = f" They carry {score_100(share)}% of its skill weight." if share else ""
        reasons.append(
            {
                "code": f"{kind}_skills_not_found",
                "text": f"{len(absent)} of this posting's {len(of_kind)} {kind} skills were not "
                f"found in your résumé: {_names(absent)}.{weight}",
                "skills": [r["skill"] for r in absent],
            }
        )
    if match.get("coverage") is None and total == 0:
        reasons.append(
            {
                "code": "no_posting_skills",
                "text": "This posting lists no weighted skills, so skill coverage is not part "
                "of the score.",
            }
        )
    return {
        "summary": summary,
        "points_short": short,
        "signals": signals,
        "reasons": reasons,
        "basis": f"the stored similarity result {match.get('match_id')}",
    }


def skill_categories(
    skills: Sequence[Mapping[str, Any]], found_in_text: set[str] | None
) -> dict[str, Any]:
    """Method 1's `skills` rows split into matched, weak and missing. `found_in_text`: the
    skills the similarity score found in the résumé text (None when there is no match yet)."""
    out: dict[str, list[dict[str, Any]]] = {"matched": [], "weak": [], "missing": []}
    for r in skills:
        level = r["evidence_level"] if r["confirmed"] else None
        out[r["evidence_category"]].append(
            {
                "skill": r["skill"],
                "requirement_type": r["requirement_type"],
                "weight": r["weight"],
                "evidence_level": level,
                "evidence": plan.EVIDENCE_LABELS[level] if level is not None else None,
                "counted_in_similarity": None
                if found_in_text is None
                else r["skill"] in found_in_text,
            }
        )
    return {
        **out,
        "counts": {k: len(v) for k, v in out.items()},
        "definitions": plan.CATEGORIES,
        "source": CATEGORY_SOURCE,
    }


def _suggestion(code: str, row: Mapping[str, Any], text: str, basis: str) -> dict[str, Any]:
    return {
        "code": code,
        "skill": row["skill"],
        "requirement_type": row["requirement_type"],
        "category": row["evidence_category"],
        "text": text,
        "basis": basis,
        "resource": row.get("resource"),
        "resource_note": row.get("resource_note"),
    }


def job_suggestions(
    title: str, skills: Sequence[Mapping[str, Any]], found_in_text: set[str] | None
) -> dict[str, Any]:
    """What to do for this posting, most important first: missing mandatory skills, weakly
    evidenced mandatory skills, confirmed skills the similarity score did not find in the text,
    then the same for preferred skills, then project-only skills."""
    ranked: list[tuple[int, dict[str, Any]]] = []
    for r in skills:
        skill, kind = r["skill"], r["requirement_type"]
        basis = f"{kind} skill of this posting (weight {r['weight']}); "
        mandatory = 0 if kind == "mandatory" else 3
        if r["evidence_category"] == "missing":
            text = (
                f"{title} lists {skill} as a {kind} skill, and it is not on your confirmed "
                f"skills. If you have used {skill}, add it to your profile and name it in the "
                f"project, internship or certificate where you used it. If you have not, it is "
                f"a skill to learn for this posting."
            )
            ranked.append((mandatory, _suggestion("add_or_learn", r, text, basis + "missing")))
            continue
        if found_in_text is not None and skill not in found_in_text:
            text = (
                f"{skill} is on your confirmed skills, but the similarity score did not find it "
                f"in your résumé's text. Write it in your résumé's skills section so it counts."
            )
            ranked.append(
                (mandatory + 2, _suggestion("not_in_resume_text", r, text, basis + "not in text"))
            )
        if r["evidence_category"] == "weak":
            text = (
                f"You list {skill}, but no project, internship or certification on your résumé "
                f"names it. If you used {skill} in one of them, name it in that entry."
            )
            ranked.append(
                (mandatory + 1, _suggestion("add_evidence", r, text, basis + "listed only"))
            )
        elif r["evidence_level"] == 1:
            text = (
                f"{skill} is named in a project. An internship or a certificate that uses "
                f"{skill} counts as stronger evidence in this method."
            )
            ranked.append((6, _suggestion("strengthen_evidence", r, text, basis + "project only")))
    ranked.sort(key=lambda t: t[0])  # stable: Method 1's rank breaks ties
    rows = [{**s, "order": i + 1} for i, (_, s) in enumerate(ranked[:MAX_SUGGESTIONS])]
    return {"items": rows, "n": len(ranked), "note": SUGGESTION_NOTE}
