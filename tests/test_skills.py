"""Skill taxonomy loader and matcher, on the FIXTURE taxonomy."""

import json
from pathlib import Path

import pytest

from ml.skills.matcher import TaxonomySkillMatcher
from ml.skills.taxonomy import TaxonomyError, load_taxonomy, parse_csv, parse_json

FIXTURE = Path(__file__).parent / "fixtures" / "FIXTURE_taxonomy.csv"
HEADER = "canonical_name,category,aliases,prerequisites\n"


@pytest.fixture(scope="module")
def matcher() -> TaxonomySkillMatcher:
    return TaxonomySkillMatcher(load_taxonomy(FIXTURE))


def found(matcher: TaxonomySkillMatcher, text: str) -> dict[str, str]:
    return {m.canonical_name: m.match_type for m in matcher.match(text)}


@pytest.mark.parametrize(
    ("text", "skill", "kind"),
    [
        ("Frontend in ReactJS.", "React", "alias"),
        ("Frontend in React.js.", "React", "alias"),
        ("Frontend in react js.", "React", "alias"),
        ("Frontend in React.", "React", "exact"),
        ("Backend on Node.js.", "Node.js", "exact"),
        ("Backend on NodeJS.", "Node.js", "alias"),
        ("Models with scikit-learn.", "scikit-learn", "exact"),
        ("Models with sklearn.", "scikit-learn", "alias"),
        ("Models with Scikit-Learn.", "scikit-learn", "exact"),
        ("Models with scikit learn.", "scikit-learn", "alias"),
        ("Wrote C++ code.", "C++", "exact"),
        ("Wrote CPP code.", "C++", "alias"),
        ("Wrote C# services.", "C#", "exact"),
        ("Wrote C Sharp services.", "C#", "alias"),
    ],
)
def test_aliases_resolve_to_one_skill(
    matcher: TaxonomySkillMatcher, text: str, skill: str, kind: str
) -> None:
    assert found(matcher, text) == {skill: kind}


def test_c_family_stays_three_skills(matcher: TaxonomySkillMatcher) -> None:
    assert set(found(matcher, "Languages: C, C++, C#")) == {"C", "C++", "C#"}


def test_evidence_is_the_sentence(matcher: TaxonomySkillMatcher) -> None:
    text = "Education: B.Tech.\nBuilt a dashboard with React and Node.js. Deployed on Docker."
    by_skill = {m.canonical_name: m for m in matcher.match(text)}
    assert by_skill["React"].evidence == "Built a dashboard with React and Node.js."
    assert by_skill["Docker"].evidence == "Deployed on Docker."
    assert by_skill["React"].surface == "React"


def test_case_sensitive_names(matcher: TaxonomySkillMatcher) -> None:
    assert "Go" not in found(matcher, "We go to the market and get to work.")
    assert found(matcher, "Services written in Go.") == {"Go": "exact"}
    assert found(matcher, "Services written in golang.") == {"Go": "alias"}
    assert "C" not in found(matcher, "Grade c in maths.")


def test_longest_match_wins(matcher: TaxonomySkillMatcher) -> None:
    assert found(matcher, "Apps in React Native.") == {"React Native": "exact"}


def test_fuzzy_needs_a_high_score(matcher: TaxonomySkillMatcher) -> None:
    assert found(matcher, "Deployed on Kubernates.") == {"Kubernetes": "fuzzy"}
    assert found(matcher, "Fed the panda.") == {}  # too short to fuzz against "Pandas"
    assert found(matcher, "Wrote Javascipt.") == {"JavaScript": "fuzzy"}


def test_separators_split_windows(matcher: TaxonomySkillMatcher) -> None:
    assert set(found(matcher, "HTML/CSS, Python | SQL")) == {"HTML", "CSS", "Python", "SQL"}


def test_masked_text_tokens_are_not_skills(matcher: TaxonomySkillMatcher) -> None:
    assert found(matcher, "[NAME] [EMAIL] [PHONE]") == {}


def test_version_ignores_row_order() -> None:
    rows = HEADER + "Python,language,,\nPandas,library,,Python\n"
    swapped = HEADER + "Pandas,library,,Python\nPython,language,,\n"
    assert parse_csv(rows).version == parse_csv(swapped).version
    assert parse_csv(rows).version != parse_csv(rows.replace("library", "lib")).version


def test_json_form_matches_csv() -> None:
    csv_tax = parse_csv(HEADER + "Python,language,Py3,\n")
    json_tax = parse_json(
        json.dumps(
            {"skills": [{"canonical_name": "Python", "category": "language", "aliases": ["Py3"]}]}
        )
    )
    assert csv_tax.version == json_tax.version


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("Python,language,,\nPython,language,,\n", "twice"),
        ("React,fw,ReactJS,\nReact Native,fw,react.js,\n", "names both"),
        ("Pandas,library,,Numpy\n", "unknown prerequisite"),
        ("A1,x,,B1\nB1,x,,A1\n", "cycle"),
        ("Python,language,,Python\n", "itself"),
        (",language,,\n", "empty"),
        ("Python,,,\n", "category"),
    ],
)
def test_taxonomy_errors(body: str, message: str) -> None:
    with pytest.raises(TaxonomyError, match=message):
        parse_csv(HEADER + body)


def test_missing_columns() -> None:
    with pytest.raises(TaxonomyError, match="missing columns"):
        parse_csv("name,category\nPython,language\n")
