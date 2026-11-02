"""Academic values as stated on the résumé (unverified): CGPA scales, percentages, ambiguity."""

import pytest

from ml.parsing import academics


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("B.Tech in Computer Engineering; CGPA: 8.55; 2022-2026", 8.55),  # out of 10
        ("B.E. Computer, CGPA 8.2/10", 8.2),
        ("B.Tech IT, GPA 3.6/4", 9.0),  # out of 4 -> x 2.5
        ("B.Tech, CGPA: 3.2 out of 4.0", 8.0),
        ("Bachelor of Engineering, Aggregate: 82%", 8.2),  # percentage -> / 10
        ("B.Tech in IT, 76.5 percent", 7.65),
    ],
)
def test_cgpa_is_converted_to_a_10_point_scale(text: str, value: float) -> None:
    stated = academics.parse_cgpa(text)
    assert stated is not None
    assert stated.value == pytest.approx(value)
    assert stated.original  # the text it came from is kept


@pytest.mark.parametrize(
    "text",
    ["B.Tech, GPA 3.4", "B.Tech, CGPA 3.9", "B.Tech in Computer Engineering", "CGPA 11/10"],
)
def test_ambiguous_or_absent_cgpa_is_missing(text: str) -> None:
    assert academics.parse_cgpa(text) is None


def test_education_lines_by_kind() -> None:
    degree = academics.from_education_text(
        "Bachelor of Technology (B.Tech) in Information Technology, [COLLEGE]; "
        "CGPA: 8.55; 2022-2026."
    )
    assert degree["cgpa"].value == 8.55
    assert degree["branch"].value == "Information Technology"
    assert degree["graduation_year"].value == 2026
    twelfth = academics.from_education_text(
        "Higher Secondary Education, [SCHOOL]; Percentage: 79.51; 2022."
    )
    assert twelfth["twelfth_percentage"].value == 79.51
    tenth = academics.from_education_text(
        "Secondary School Education, [SCHOOL]; Percentage: 91.54; 2020."
    )
    assert tenth["tenth_percentage"].value == 91.54
    assert "cgpa" not in tenth
    cbse = academics.from_education_text("Class X (CBSE), CGPA 9.4")
    assert "tenth_percentage" not in cbse  # a 10th CGPA has no single conversion: missing


def test_entrance_percentile() -> None:
    stated = academics.parse_entrance("MHT-CET 2022: 98.67 percentile")
    assert stated is not None
    assert stated.value == 98.67
    jee = academics.parse_entrance("Scored 97.2 percentile in JEE Main")
    assert jee is not None
    assert jee.value == 97.2


def test_every_value_is_labelled_unverified() -> None:
    stated = academics.parse_cgpa("CGPA 8.1/10")
    assert stated is not None
    assert stated.to_dict()["source"] == "as stated on your résumé (unverified)"


def test_from_profile_items_reads_the_stored_shape_and_student_edits() -> None:
    items = [
        {"item_type": "project", "data": {"fields": {"title": {"value": "x"}}}},
        {
            "item_type": "education",
            "data": {
                "fields": {
                    "cgpa": {"value": 8.4, "match_type": "student"},
                    "branch": {"value": "Information Technology"},
                }
            },
        },
        {"item_type": "education", "data": {"fields": {"twelfth_percentage": {"value": 79.5}}}},
    ]
    assert academics.from_profile_items(items) == {
        "cgpa": 8.4,
        "branch": "Information Technology",
        "twelfth_percentage": 79.5,
    }
