"""Below-threshold reasons, skill categories and job-specific suggestions
(app/services/skill_report.py) on FIXTURE data. No database."""

import pytest

from app.services import skill_report
from tests.test_recommend import POSTING, run

POSTING_NAMES = {s.canonical_name for s in POSTING}


def match_payload(**extra: object) -> dict[str, object]:
    """The analysis S2 payload (app/services/match_job.py::match_stage), FIXTURE values."""
    base: dict[str, object] = {
        "match_id": "FIXTURE-match",
        "score": (0.2 + 0.1 + 0.24) / 3,  # equal weights: 0.18
        "coverage": 0.2,
        "lexical": 0.1,
        "semantic": 0.24,
        "weights": {"coverage": 1 / 3, "lexical": 1 / 3, "semantic": 1 / 3},
        "matched_skills": [
            {"skill": "React", "weight": 0.2, "requirement_type": "preferred"},
        ],
        "missing_skills": [
            {"skill": "Python", "weight": 0.4, "requirement_type": "mandatory"},
            {"skill": "SQL", "weight": 0.2, "requirement_type": "mandatory"},
            {"skill": "PostgreSQL", "weight": 0.1, "requirement_type": "mandatory"},
            {"skill": "JavaScript", "weight": 0.1, "requirement_type": "preferred"},
        ],
    }
    return {**base, **extra}


def test_reasons_explain_the_score_exactly() -> None:
    out = skill_report.low_score_reasons(match_payload())
    assert out["summary"] == (
        "Your similarity score is 18 out of 100 and the threshold is 25, so it is 7 points short."
    )
    assert out["points_short"] == 7
    signals = out["signals"]
    # The signal that added the least comes first; the contributions add up to the score.
    assert [s["signal"] for s in signals] == ["lexical", "coverage", "semantic"]
    assert sum(s["contribution"] for s in signals) == pytest.approx(0.18, abs=1e-6)
    for s in signals:
        assert s["contribution"] + s["not_added"] == pytest.approx(s["weight"], abs=1e-6)
    codes = [r["code"] for r in out["reasons"]]
    assert codes == [
        "lexical_low",
        "coverage_low",
        "semantic_low",
        "mandatory_skills_not_found",
        "preferred_skills_not_found",
    ]
    mandatory = out["reasons"][3]
    assert mandatory["skills"] == ["Python", "SQL", "PostgreSQL"]
    # 0.7 of the posting's 1.0 skill weight.
    assert mandatory["text"] == (
        "3 of this posting's 3 mandatory skills were not found in your résumé: Python, SQL, "
        "PostgreSQL. They carry 70% of its skill weight."
    )
    assert "Skill coverage added 6.7 of its 33.3 possible points" in out["reasons"][1]["text"]
    assert out["basis"] == "the stored similarity result FIXTURE-match"


def test_reasons_use_the_rounded_down_score_and_say_one_point() -> None:
    out = skill_report.low_score_reasons(match_payload(score=0.2499))
    assert out["points_short"] == 1
    assert out["summary"] == (
        "Your similarity score is 24 out of 100 and the threshold is 25, so it is 1 point short."
    )


def test_reasons_when_a_signal_or_the_posting_skills_are_missing() -> None:
    no_semantic = skill_report.low_score_reasons(
        match_payload(semantic=None, weights={"coverage": 0.5, "lexical": 0.5})
    )
    assert "semantic_not_computed" in [r["code"] for r in no_semantic["reasons"]]
    assert {s["signal"] for s in no_semantic["signals"] if not s["available"]} == {"semantic"}
    no_skills = skill_report.low_score_reasons(
        match_payload(coverage=None, matched_skills=[], missing_skills=[])
    )
    assert "no_posting_skills" in [r["code"] for r in no_skills["reasons"]]
    no_score = skill_report.low_score_reasons(match_payload(score=None))
    assert no_score["points_short"] is None
    assert no_score["summary"] == "No similarity score could be computed for this posting."


def test_skill_categories_from_the_confirmed_profile() -> None:
    skills = run({"Python", "SQL", "React"})["skills"]
    found = {"Python", "React"}  # what the similarity score found in the résumé text
    out = skill_report.skill_categories(skills, found)
    assert [r["skill"] for r in out["matched"]] == ["Python", "SQL"]
    assert [r["skill"] for r in out["weak"]] == ["React"]  # listed only: weak, never missing
    assert {r["skill"] for r in out["missing"]} == {"PostgreSQL", "JavaScript"}
    assert out["counts"] == {"matched": 2, "weak": 1, "missing": 2}
    by_skill = {r["skill"]: r for k in ("matched", "weak", "missing") for r in out[k]}
    assert by_skill["SQL"]["evidence"] == "used in an internship or backed by a certificate"
    assert by_skill["SQL"]["counted_in_similarity"] is False  # confirmed, but not in the text
    assert by_skill["React"]["evidence_level"] == 0
    assert by_skill["PostgreSQL"]["evidence_level"] is None
    no_match = skill_report.skill_categories(skills, None)
    assert no_match["matched"][0]["counted_in_similarity"] is None


def test_suggestions_are_job_specific_ordered_and_invent_nothing() -> None:
    method1 = run(
        {"Python", "SQL", "React"},
        resources={"PostgreSQL": [{"title": "FIXTURE PostgreSQL course", "url": "https://x"}]},
    )
    out = skill_report.job_suggestions("FIXTURE Backend Engineer", method1["skills"], {"Python"})
    items = out["items"]
    assert [(i["code"], i["skill"]) for i in items] == [
        ("add_or_learn", "PostgreSQL"),  # missing mandatory first
        ("not_in_resume_text", "SQL"),  # mandatory, confirmed, not found in the text
        ("add_or_learn", "JavaScript"),  # then preferred
        ("add_evidence", "React"),
        ("not_in_resume_text", "React"),
        ("strengthen_evidence", "Python"),  # project only
    ]
    assert [i["order"] for i in items] == list(range(1, len(items) + 1))
    assert {i["skill"] for i in items} <= POSTING_NAMES  # only skills this posting lists
    first = items[0]
    assert first["text"].startswith("FIXTURE Backend Engineer lists PostgreSQL as a mandatory")
    assert "If you have used PostgreSQL" in first["text"]  # never "add it" unconditionally
    assert first["resource"] == [{"title": "FIXTURE PostgreSQL course", "url": "https://x"}]
    assert items[2]["resource"] is None
    assert items[2]["resource_note"] == "no curated resource yet"
    assert out["note"].startswith("Only add a skill you have really used.")
    assert out["n"] == len(items)


def test_suggestions_are_capped_and_counted() -> None:
    method1 = run(set())  # nothing confirmed: every posting skill is missing
    skills = method1["skills"] * 3  # more rows than the cap
    out = skill_report.job_suggestions("FIXTURE role", skills, None)
    assert len(out["items"]) == skill_report.MAX_SUGGESTIONS
    assert out["n"] == 15
    assert {i["code"] for i in out["items"]} == {"add_or_learn"}
