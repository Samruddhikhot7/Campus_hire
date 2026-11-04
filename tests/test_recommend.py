"""Skill recommendations (ml/recommend) on FIXTURE data. No database."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.recommend import catalogues, evaluate, lift, plan, whatif
from ml.similarity.coverage import PostingSkill
from ml.skills.taxonomy import load_taxonomy

FIXTURES = Path(__file__).parent / "fixtures"
TAXONOMY = load_taxonomy(FIXTURES / "FIXTURE_taxonomy.csv")
KNOWN = {s.canonical_name for s in TAXONOMY.skills}

ITEMS = [
    # Stored shape, as the parser writes it.
    {"item_type": "project", "data": {"fields": {"technologies": {"value": ["Python"]}}}},
    {"item_type": "internship", "data": {"role": "Intern", "description": "Wrote SQL reports"}},
    {"item_type": "certification", "data": {"title": "FIXTURE Cloud Basics"}},
]
POSTING = [
    PostingSkill("Python", 0.4, "mandatory"),
    PostingSkill("SQL", 0.2, "mandatory"),
    PostingSkill("React", 0.2, "preferred"),
    PostingSkill("PostgreSQL", 0.1, "mandatory"),
    PostingSkill("JavaScript", 0.1, "preferred"),
]
DEMAND = {"Python": 1.0, "SQL": 1.0, "React": 0.5, "PostgreSQL": 0.5, "JavaScript": 0.5}


def run(
    confirmed: set[str],
    *,
    resources: dict[str, list[dict[str, Any]]] | None = None,
    prerequisites: dict[str, list[str]] | None = None,
    rules: dict[str, Any] | None = None,
    academics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return plan.recommend(
        POSTING,
        confirmed,
        ITEMS,
        TAXONOMY,
        DEMAND,
        resources or {},
        prerequisites,
        rules or {},
        academics,
    )


def test_evidence_levels_count_only_confirmed_skills() -> None:
    levels = plan.evidence_levels(
        ["Python", "SQL", "React", "Docker", "Java"], {"Python", "SQL", "React"}, ITEMS, TAXONOMY
    )
    assert levels == {"Python": 1, "SQL": 2, "React": 0, "Docker": None, "Java": None}
    # SQL is named in the internship, but the student has not confirmed it: missing.
    assert plan.evidence_levels(["SQL"], set(), ITEMS, TAXONOMY) == {"SQL": None}


def test_whole_word_matching() -> None:
    items = [{"item_type": "project", "data": {"description": "A JavaScript app in C++"}}]
    confirmed = {"Java", "C", "C++", "JavaScript"}
    levels = plan.evidence_levels(["Java", "C", "C++", "JavaScript"], confirmed, items, TAXONOMY)
    assert levels == {"Java": 0, "C": 0, "C++": 1, "JavaScript": 1}


def test_gap_focus_improve_and_priority() -> None:
    out = run({"Python", "SQL", "React"})
    focus = {r["skill"]: r for r in out["focus_skills"]}
    improve = {r["skill"]: r for r in out["improve_skills"]}
    # Missing (PostgreSQL, JavaScript) -> FOCUS. Limited evidence -> IMPROVE: React listed only
    # (0), Python in a project only (1). SQL (internship, 2) is demonstrated: in neither list.
    assert set(focus) == {"PostgreSQL", "JavaScript"}
    assert set(improve) == {"Python", "React"}
    assert "SQL" not in focus
    assert "SQL" not in improve
    assert improve["Python"]["gap"] == pytest.approx(0.2)  # 0.4 * (1 - 1/2)
    assert improve["Python"]["priority"] == pytest.approx(0.2)  # x demand 1.0
    assert improve["React"]["gap"] == pytest.approx(0.2)  # 0.2 * (1 - 0/2)
    assert improve["React"]["priority"] == pytest.approx(0.1)  # x demand 0.5
    assert focus["PostgreSQL"]["priority"] == pytest.approx(0.05)
    assert improve["React"]["confirmed"] is True
    assert "listed only" in improve["React"]["reason"]
    assert "not on your confirmed skills" in focus["PostgreSQL"]["reason"]
    # Mandatory above preferred, then priority.
    assert [r["skill"] for r in out["focus_skills"]] == ["PostgreSQL", "JavaScript"]
    assert [r["skill"] for r in out["improve_skills"]] == ["Python", "React"]
    assert [r["order"] for r in out["focus_skills"]] == [1, 2]
    assert out["demand_note"] is None


def test_evidence_levels_0_1_2_and_missing_versus_listed_only() -> None:
    """Level 0 listed only, 1 project, 2 internship or certificate; missing is also level 0 but
    stays apart from listed-only in category, reason and list."""
    items = [
        {"item_type": "project", "data": {"technologies": ["Python"]}},
        {"item_type": "internship", "data": {"role": "Intern", "description": "Docker"}},
        {"item_type": "certification", "data": {"title": "FIXTURE React Certificate"}},
    ]
    posting = [PostingSkill(n, 1.0, "mandatory") for n in ("SQL", "Python", "Docker", "React")]
    out = plan.recommend(
        [*posting, PostingSkill("Java", 1.0, "mandatory")],
        {"SQL", "Python", "Docker", "React"},
        items,
        TAXONOMY,
        {},
        {},
        None,
        {},
        None,
    )
    rows = {r["skill"]: r for r in out["skills"]}
    assert {n: rows[n]["evidence_level"] for n in rows} == {
        "SQL": 0,
        "Python": 1,
        "Docker": 2,
        "React": 2,
        "Java": 0,
    }
    # Same level 0, different meaning.
    assert (rows["SQL"]["evidence_category"], rows["Java"]["evidence_category"]) == (
        "weak",
        "missing",
    )
    assert (rows["SQL"]["confirmed"], rows["Java"]["confirmed"]) == (True, False)
    assert "listed only" in rows["SQL"]["reason"]
    assert "not on your confirmed skills" in rows["Java"]["reason"]
    assert [r["skill"] for r in out["focus_skills"]] == ["Java"]
    assert sorted(r["skill"] for r in out["improve_skills"]) == ["Python", "SQL"]
    # Level 2 is demonstrated: never shown as something to focus on or improve.
    listed = {r["skill"] for r in out["focus_skills"] + out["improve_skills"]}
    assert not listed & {"Docker", "React"}


def test_zero_weight_skill_leaves_no_gap() -> None:
    out = plan.recommend(
        [PostingSkill("SQL", 0.0, "mandatory")], set(), [], TAXONOMY, {}, {}, None, {}, None
    )
    assert out["focus_skills"] == []
    assert out["skills"][0]["evidence_category"] == "missing"


def test_no_open_posting_leaves_demand_unavailable() -> None:
    """demand is undefined (not zero) with no open posting: no value is invented, priority is
    null and the gap ranks instead."""
    out = plan.recommend(POSTING, {"Python"}, ITEMS, TAXONOMY, None, {}, None, {}, None)
    assert out["demand_note"] == plan.NO_OPEN_POSTINGS
    assert all(r["demand"] is None and r["priority"] is None for r in out["skills"])
    # Mandatory first, then gap: SQL 0.2, PostgreSQL 0.1; preferred React 0.2, JavaScript 0.1.
    assert [r["skill"] for r in out["focus_skills"]] == [
        "SQL",
        "PostgreSQL",
        "React",
        "JavaScript",
    ]
    assert out["rules"]["demand"] == plan.DEMAND_RULE


def test_every_posting_skill_gets_a_category() -> None:
    out = run({"Python", "SQL", "React"})
    category = {r["skill"]: r["evidence_category"] for r in out["skills"]}
    # Project (Python) and internship (SQL) evidence: matched. Listed only (React): weak, not
    # missing. Not confirmed (PostgreSQL, JavaScript): missing.
    assert category == {
        "Python": "matched",
        "SQL": "matched",
        "React": "weak",
        "PostgreSQL": "missing",
        "JavaScript": "missing",
    }
    # Mandatory first, then priority (gap x demand): Python 0.2, PostgreSQL 0.05, SQL 0.
    assert [r["skill"] for r in out["skills"]][:3] == ["Python", "PostgreSQL", "SQL"]
    assert out["rules"]["categories"] == plan.CATEGORIES
    assert plan.evidence_category(None) == "missing"
    assert [plan.evidence_category(level) for level in (0, 1, 2)] == ["weak", "matched", "matched"]


def test_at_most_five_per_heading() -> None:
    many = [PostingSkill(s.canonical_name, 1.0) for s in TAXONOMY.skills[:9]]
    out = plan.recommend(many, set(), [], TAXONOMY, {}, {}, None, {}, None)
    assert len(out["focus_skills"]) == plan.SHOW == 5
    assert out["n_focus"] == 9


def test_topological_order() -> None:
    rows = [
        {"skill": "React Native", "requirement_type": "mandatory", "priority": 0.9},
        {"skill": "React", "requirement_type": "preferred", "priority": 0.1},
        {"skill": "JavaScript", "requirement_type": "preferred", "priority": 0.2},
        {"skill": "SQL", "requirement_type": "mandatory", "priority": 0.5},
    ]
    prereqs = {"React Native": ["React"], "React": ["JavaScript"], "PostgreSQL": ["SQL"]}
    order = plan.topological_order(rows, prereqs)
    assert order.index("JavaScript") < order.index("React") < order.index("React Native")
    assert order[0] == "SQL"  # no prerequisite among the rows: rank decides (mandatory first)
    assert plan.topological_order(rows, None) == ["React Native", "SQL", "JavaScript", "React"]


def test_ordering_uses_prerequisites_csv_or_says_so() -> None:
    graph = catalogues.parse_prerequisites(
        (FIXTURES / "FIXTURE_prerequisites.csv").read_bytes(), KNOWN
    )
    out = run(set(), prerequisites=graph)
    names = [r["skill"] for r in out["focus_skills"]]
    assert names.index("JavaScript") < names.index("React")
    assert out["ordering"] == "prerequisites"
    assert out["ordering_note"] is None
    missing = run(set())
    assert missing["ordering"] == "priority"
    assert (
        missing["ordering_note"]
        == "prerequisites.csv has not been loaded: ordered by priority only"
    )


def test_resources_come_only_from_resources_csv() -> None:
    curated = catalogues.parse_resources((FIXTURES / "FIXTURE_resources.csv").read_bytes(), KNOWN)
    out = run({"Python"}, resources=curated)
    rows = out["focus_skills"] + out["improve_skills"]
    allowed = {r["url"] for entries in curated.values() for r in entries}
    produced = {e["url"] for r in rows for e in (r["resource"] or [])}
    assert produced <= allowed
    for r in rows:
        if r["skill"] in curated:
            assert r["resource"] == curated[r["skill"]]
        else:
            assert r["resource"] is None
            assert r["resource_note"] == "no curated resource yet"
    # Nothing in the output looks like a link unless it came from the file.
    text = json.dumps(out)
    assert text.count("http") == sum(text.count(u) for u in allowed)


def test_eligibility_cannot_check_when_one_side_has_no_value() -> None:
    rules = {"min_cgpa": 7.0}
    out = run(set(), rules=rules, academics={})
    assert out["eligibility"]["status"] == "cannot_check"
    assert "cannot check" in out["eligibility"]["reasons"][0]
    assert run(set(), rules=rules, academics={"cgpa": 8.0})["eligibility"]["status"] == "eligible"
    assert run(set(), rules=rules, academics={"cgpa": 6.0})["eligibility"]["status"] == (
        "not_eligible"
    )


def test_catalogues_refuse_what_is_not_curated() -> None:
    with pytest.raises(catalogues.CatalogueError, match="not canonical taxonomy skills"):
        catalogues.parse_resources(
            b"skill,title,provider,url,hours,cost,reviewer\nKubernetez,T,P,https://x.org,,free,R\n",
            KNOWN,
        )
    with pytest.raises(catalogues.CatalogueError, match="http"):
        catalogues.parse_resources(
            b"skill,title,provider,url,hours,cost,reviewer\nSQL,T,P,example.com,,free,R\n", KNOWN
        )
    with pytest.raises(catalogues.CatalogueError, match="cycle"):
        catalogues.parse_prerequisites(
            b"skill,prerequisite\nSQL,PostgreSQL\nPostgreSQL,SQL\n", KNOWN
        )
    with pytest.raises(catalogues.CatalogueError, match="header"):
        catalogues.parse_prerequisites(b"a,b\nSQL,C\n", KNOWN)


def test_demand() -> None:
    assert plan.demand([{"SQL", "Python"}, {"SQL"}]) == {"SQL": 1.0, "Python": 0.5}
    assert plan.demand([]) is None  # no open posting: undefined, never zero


def test_prerequisite_cycle_is_reported_not_ordered() -> None:
    """A cycle cannot be loaded from prerequisites.csv; if one reaches the ordering anyway (for
    example from an older load), its skills are not forced into an invalid order: they follow in
    rank order and the response names them."""
    cyclic = {"React": ["JavaScript"], "JavaScript": ["React"], "PostgreSQL": ["SQL"]}
    out = run(set(), prerequisites=cyclic)
    names = [r["skill"] for r in out["focus_skills"]]
    assert names.index("SQL") < names.index("PostgreSQL")  # the valid edge is kept
    assert names[-2:] == ["React", "JavaScript"]  # the cycle: after the others, by rank
    assert out["prerequisite_cycle"] == ["JavaScript", "React"]
    assert out["ordering_note"] == plan.PREREQUISITE_CYCLE.format(skills="JavaScript, React")
    _, stuck = plan.ordered_with_cycles(out["focus_skills"], cyclic)
    assert stuck == ["React", "JavaScript"]
    assert run(set(), prerequisites={"React": ["JavaScript"]})["prerequisite_cycle"] is None


def test_unreviewed_resources_are_refused() -> None:
    header = b"skill,title,provider,url,hours,cost,reviewer\n"
    row = b"SQL,FIXTURE course,FIXTURE provider,https://example.com/x,,free,"
    with pytest.raises(catalogues.CatalogueError, match="UNREVIEWED"):
        catalogues.parse_resources(header + row + b"UNREVIEWED draft\n", KNOWN)
    assert catalogues.parse_resources(header + row + b"FIXTURE reviewer\n", KNOWN)["SQL"]


def test_missing_catalogue_messages_are_exact() -> None:
    assert plan.PREREQUISITES_MISSING == (
        "prerequisites.csv has not been loaded: ordered by priority only"
    )
    assert plan.NO_RESOURCE == "no curated resource yet"
    out = run(set())
    assert out["ordering_note"] == plan.PREREQUISITES_MISSING
    assert {r["resource_note"] for r in out["focus_skills"]} == {plan.NO_RESOURCE}


# ----------------------------------------------------------------------------- what-if


def test_add_skill_to_text() -> None:
    text = "Header\nSkills\nPython, SQL\nProjects\nX"
    start = text.index("Python")
    span = (start, start + len("Python, SQL\n"))
    assert whatif.add_skill_to_text(text, span, "Docker") == (
        "Header\nSkills\nPython, SQL, Docker\nProjects\nX"
    )
    assert whatif.add_skill_to_text("No skills here", None, "Docker").endswith("Skills\nDocker\n")


def fixture_artifact() -> dict[str, Any]:
    """A FIXTURE structured logistic regression over real_record fields (fitted here, in the
    test: serving code never fits)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from ml.placement_study.features import StructuredFeatures

    rng = np.random.default_rng(0)
    pool = ["Python", "SQL", "Docker", "React"]
    records, y = [], []
    for i in range(40):
        skills = [s for s in pool if rng.random() < 0.5]
        records.append(fixture_record(skills))
        y.append(i % 2)
    features = StructuredFeatures(min_df=1).fit(records)
    x = features.transform(records)
    clf = LogisticRegression().fit(x, y)
    calibrated = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(x, y)
    return {
        "pipeline": Pipeline([("features", features), ("clf", calibrated)]),
        "platt_bootstrap": [(1.0, 0.0), (1.2, -0.1), (0.8, 0.1)],
        "data_provenance": "synthetic",
        "version": "FIXTURE-whatif",
        "_clf": clf,
    }


def fixture_record(skills: list[str]) -> dict[str, Any]:
    from ml.placement_study import real_record

    return real_record.build(
        "FIXTURE résumé\nSkills\n" + ", ".join(skills),
        [],
        [(s, "fixture") for s in skills],
        date(2026, 1, 1),
    )


def _set_skill_weight(artifact: dict[str, Any], skill: str, weight: float) -> None:
    features = artifact["pipeline"][0]
    vocab = list(features.skills_.get_feature_names_out())
    offset = artifact["_clf"].coef_.shape[1] - len(vocab)
    artifact["_clf"].coef_[0, offset + vocab.index(skill.casefold())] = weight


def test_what_if_ranking_follows_the_model_coefficients() -> None:
    artifact = fixture_artifact()
    base = fixture_record(["Python"])
    variants = {s: fixture_record(["Python", s]) for s in ("Docker", "React")}
    _set_skill_weight(artifact, "Docker", 3.0)
    _set_skill_weight(artifact, "React", -3.0)
    first = whatif.what_if(artifact, base, variants)
    assert whatif.rank(first["results"]) == ["Docker", "React"]
    assert first["results"][0]["delta"] > 0 > first["results"][1]["delta"]
    lo, hi = first["results"][0]["interval"]
    assert lo <= hi
    assert (
        first["label"]
        == "association learned from simulated outcomes, not advice about real hiring"
    )
    _set_skill_weight(artifact, "Docker", -3.0)
    _set_skill_weight(artifact, "React", 3.0)
    second = whatif.what_if(artifact, base, variants)
    assert whatif.rank(second["results"]) == ["React", "Docker"]
    assert whatif.label("real") == "an association in past data, not a cause"


def test_skill_lift_on_fixture() -> None:
    records = [{"skills": ["A"] if i < 10 else ["B"]} for i in range(40)]
    y = np.array([1 if i < 5 else 0 for i in range(40)])  # A: 5 of 10 placed; B: 0 of 30
    out = lift.skill_lift(
        records, y, min_support=5, n_boot=200, seed=0, data_provenance="synthetic"
    )
    assert out["top"][0]["skill"] == "A"
    assert out["top"][0]["lift"] == pytest.approx(0.5 / (5 / 40))
    lo, hi = out["top"][0]["interval"]
    assert lo <= out["top"][0]["lift"] <= hi
    assert out["data_provenance"] == "synthetic"
    assert lift.skill_lift(records, np.zeros(40), data_provenance="synthetic")["top"] == []


def test_lift_runner_needs_provenance(capsys: pytest.CaptureFixture[str]) -> None:
    assert lift.main([]) == 2
    assert "--provenance synthetic is required" in capsys.readouterr().err


# ----------------------------------------------------------------------------- evaluation


def test_recommend_eval_without_ratings_says_what_is_needed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "recommendation_ratings.json"
    assert evaluate.main(["--provenance", "real", "--ratings", str(path)]) == 2
    err = capsys.readouterr().err
    assert "Needed: faculty ratings" in err
    assert "recommendation_ratings_schema.json" in err
    assert not path.exists()  # never creates ratings
    assert evaluate.main(["--ratings", str(path)]) == 2  # no --provenance


def test_precision_at_5_with_interval(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lists = [
        {
            "recommendation_id": f"FIXTURE-{i}",
            "resume_id": f"FIXTURE-r{i % 3}",
            "rater_id": "FIXTURE-rater",
            "items": [
                {"rank": k + 1, "skill": f"S{k}", "useful": k < (i % 5) + 1} for k in range(5)
            ],
        }
        for i in range(6)
    ]
    out = evaluate.evaluate(
        evaluate.validate({"synthetic": False, "guidelines_version": "F", "lists": lists})
    )
    expected = np.mean([((i % 5) + 1) / 5 for i in range(6)])
    assert out["precision_at_5"] == pytest.approx(expected)
    assert out["ci95"][0] <= out["precision_at_5"] <= out["ci95"][1]
    assert (out["n_lists"], out["n_resumes"]) == (6, 3)
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"synthetic": False, "guidelines_version": "F", "lists": lists}))
    assert evaluate.main(["--provenance", "real", "--ratings", str(path)]) == 0
    assert evaluate.main(["--provenance", "synthetic", "--ratings", str(path)]) == 2


def test_lift_candidates_need_a_stored_interval() -> None:
    """Without a posting the what-if candidates come from the stored training-split lift, and
    only from entries whose lift and bootstrap interval both exist. Nothing is filled in."""
    from types import SimpleNamespace

    from app.services import recommendations as svc

    top = [
        {"skill": "Docker", "lift": 1.4, "interval": [1.1, 1.8], "support": 60},
        {"skill": "SQL", "lift": 1.3},  # no interval
        {"skill": "React", "lift": 1.2, "interval": [None, 1.5]},
        {"skill": "Python", "lift": 1.1, "interval": [1.0, float("nan")]},
        {"skill": "Kotlin", "lift": 1.05, "interval": [1.0, 1.1]},  # not in the taxonomy
        {"skill": "Java", "lift": 1.0, "interval": [0.9, 1.2]},
    ]
    model = SimpleNamespace(metrics={"skill_lift": {"split": "train", "top": top}})
    stored = svc.stored_lift(model)  # type: ignore[arg-type]
    assert stored is not None
    assert list(stored) == ["Docker", "Kotlin", "Java"]
    assert stored["Docker"] == {
        "lift": 1.4,
        "interval": [1.1, 1.8],
        "support": 60,
        "split": "train",
    }
    assert svc.lift_candidates(stored, KNOWN, {"Java"}) == ["Docker"]
    assert svc.stored_lift(SimpleNamespace(metrics={})) is None  # type: ignore[arg-type]


DRAFTS = Path(__file__).resolve().parents[1] / "data" / "taxonomy"


def test_inactive_drafts_are_never_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Claude-written drafts are refused by fingerprint. A FIXTURE file stands in for them
    (data/ is gitignored, so the check cannot depend on the drafts being present)."""
    prereq = (FIXTURES / "FIXTURE_prerequisites.csv").read_bytes()
    resources = (FIXTURES / "FIXTURE_resources.csv").read_bytes()
    monkeypatch.setattr(
        catalogues,
        "INACTIVE_DRAFTS",
        {catalogues.sha256(prereq): "prerequisites.csv", catalogues.sha256(resources): "r"},
    )
    with pytest.raises(catalogues.CatalogueError, match="inactive, unreviewed draft"):
        catalogues.parse_prerequisites(prereq, KNOWN)
    with pytest.raises(catalogues.CatalogueError, match="inactive, unreviewed draft"):
        catalogues.parse_resources(resources, KNOWN)


def test_the_draft_files_on_disk_are_the_inactive_ones() -> None:
    """When the drafts exist locally, they are exactly the fingerprints refused."""
    full_taxonomy = (
        {s.canonical_name for s in load_taxonomy(DRAFTS / "draft_taxonomy_2026.csv").skills}
        if (DRAFTS / "draft_taxonomy_2026.csv").is_file()
        else KNOWN
    )
    for name, parse in (
        ("prerequisites.csv", catalogues.parse_prerequisites),
        ("resources.csv", catalogues.parse_resources),
    ):
        path = DRAFTS / name
        if path.is_file():
            data = path.read_bytes()
            assert catalogues.INACTIVE_DRAFTS[catalogues.sha256(data)] == name
            with pytest.raises(catalogues.CatalogueError, match="inactive, unreviewed draft"):
                parse(data, full_taxonomy)


def _manifest(data: bytes, kind: str = "prerequisites", **extra: str) -> dict[str, str]:
    return {
        "catalogue": kind,
        "file_sha256": catalogues.sha256(data),
        "verified_by": "FIXTURE verifier",
        "verified_on": "2026-11-01",
        "source": "FIXTURE syllabus",
        "statement": "FIXTURE: every row checked",
        **extra,
    }


def test_verification_manifest_is_bound_to_the_file_and_a_named_person() -> None:
    data = (FIXTURES / "FIXTURE_prerequisites.csv").read_bytes()
    today = date(2026, 11, 2)
    ok = catalogues.check_verification(_manifest(data), data, "prerequisites", today)
    assert ok["verified_by"] == "FIXTURE verifier"
    cases = [
        ({"file_sha256": "0" * 64}, "does not match the file"),
        ({"catalogue": "resources"}, "this load is 'prerequisites'"),
        ({"verified_by": "Claude (Anthropic)"}, "not independently verified"),
        ({"verified_by": "AI assistant"}, "not independently verified"),
        ({"source": "UNREVIEWED draft"}, "not independently verified"),
        ({"source": "generated list"}, "not independently verified"),
        ({"verified_on": "2026-12-01"}, "in the future"),
        ({"verified_on": "Nov 2026"}, "YYYY-MM-DD"),
        ({"statement": " "}, "missing statement"),
        ({"approved": "yes"}, "unknown fields"),
    ]
    for change, message in cases:
        with pytest.raises(catalogues.CatalogueError, match=message):
            catalogues.check_verification(_manifest(data, **change), data, "prerequisites", today)
    # An edited copy needs its own manifest: the one for the original no longer matches.
    edited = data + b"Docker,Python\n"
    with pytest.raises(catalogues.CatalogueError, match="does not match the file"):
        catalogues.check_verification(_manifest(data), edited, "prerequisites", today)
