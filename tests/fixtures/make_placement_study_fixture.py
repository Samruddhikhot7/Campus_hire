"""Write the TINY FIXTURE version of the simulated UBS dataset (tests only; ml/ never imports it).

    python tests/fixtures/make_placement_study_fixture.py

Writes tests/fixtures/FIXTURE_placement_study/{train,test}/ in the same shape as
data/datasets/ubs_simulation_*: records {resume_id, split, y, X{text_original, skills,
numeric_raw, categorical}} plus split_manifest.json, and decoy label_generation_audit.json and
source_trace.json files that must never be opened. Invented people, colleges and cities, all
watermarked FIXTURE; truth.json lists them so tests can check they are masked.
"""

import json
import random
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "FIXTURE_placement_study"
FIRST = ["Asha", "Ravi", "Meera", "Kiran", "Nikhil", "Pooja", "Tanvi", "Rohan"]
LAST = ["Fixtureson", "Testkar", "Mockwale", "Stubray"]
COLLEGES = ["Fixture Institute of Technology", "Mockpur College of Engineering"]
SCHOOLS = ["Stubnagar High School", "Fixture Vidya Mandir"]
CITIES = ["Fixtureabad", "Mockgaon", "Stubpur"]
STRONG = ["kubernetes", "system design", "distributed systems", "golang"]
COMMON = ["python", "sql", "react", "java", "git", "html"]
BRANCHES = ["Computer Engineering", "Information Technology"]
SPLITS = [("train", 240), ("validation", 80), ("test", 80)]


def record(i: int, split: str, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    college, school, city = rng.choice(COLLEGES), rng.choice(SCHOOLS), rng.choice(CITIES)
    cgpa = round(rng.uniform(6.0, 9.8), 2)
    strong = rng.random() < 0.35
    skills = rng.sample(COMMON, 3) + (rng.sample(STRONG, 2) if strong else [])
    y = int((cgpa > 8.2 and strong) or (strong and rng.random() < 0.3))
    twelfth, tenth = round(rng.uniform(60, 95), 2), round(rng.uniform(65, 98), 2)
    branch = rng.choice(BRANCHES)
    text = (
        f"{name}\n{city}, Maharashtra | {name.split()[0].lower()}{i}@example.com | "
        f"+91 90000 {i:05d}\n\n"
        f"Summary\nFIXTURE résumé {i}: invented, not a real person. Student at {college}.\n\n"
        f"Projects\nFIXTURE tracker built with {', '.join(skills)}.\n\n"
        f"Education\nB.Tech in {branch}, {college}, {city}; CGPA: {cgpa}; 2022-2026.\n"
        f"Higher Secondary Education, {school}, {city}; Percentage: {twelfth}; 2022.\n"
        f"Secondary School Education, {school}, {city}; Percentage: {tenth}; 2020.\n"
    )
    numeric = {
        "cgpa": cgpa,
        "twelfth_percentage": twelfth,
        "tenth_percentage": tenth,
        "entrance_percentile": None,
        "has_entrance_exam": 0,
        "n_skills_technical": float(len(skills)),
        "n_programming_languages": 2.0,
        "n_frameworks_libraries": 1.0,
        "n_databases": 1.0,
        "n_tools_platforms": 1.0,
        "n_technical_concepts": float(strong) * 2,
        "n_soft_skills": 1.0,
        "n_projects": 1.0,
        "n_project_technologies": float(len(skills)),
        "n_internships": float(rng.randint(0, 2)),
        "internship_months_total": float(rng.randint(0, 6)),
        "n_certifications": 0.0,
        "n_achievements": 0.0,
        "n_coding_profiles": 1.0,
        "max_problems_solved": 100.0,
        "max_rating": 1500.0,
        "n_positions_of_responsibility": 0.0,
        "n_coursework": 3.0,
        "n_spoken_languages": 2.0,
        "n_interests": 1.0,
        "has_coding_rating": 1,
    }
    rid = f"FIXTURE-{'TE' if split == 'test' else 'TR'}-{i:04d}"
    rec = {
        "resume_id": rid,
        "split": split,
        "y": y,
        "X": {
            "text_original": text,
            "skills": skills,
            "numeric_raw": numeric,
            "categorical": {"branch": branch, "graduation_year": "2026"},
        },
    }
    truth = {"resume_id": rid, "name": name, "college": college, "school": school, "city": city}
    return rec, truth


def main() -> None:
    rng = random.Random(20261101)  # noqa: S311 - fixture values, not security
    records: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    truth, manifest = [], {}
    i = 0
    for split, n in SPLITS:
        for _ in range(n):
            rec, t = record(i, split, rng)
            records["test" if split == "test" else "train"].append(rec)
            truth.append(t)
            manifest[rec["resume_id"]] = split
            i += 1
    counts = {s: sum(v == s for v in manifest.values()) for s, _ in SPLITS}
    everyone = [r for f in records.values() for r in f]
    positives = {s: sum(r["y"] for r in everyone if r["split"] == s) for s, _ in SPLITS}
    for folder in ("train", "test"):
        d = OUT / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / "FIXTURE_records.json").write_text(
            json.dumps({"metadata": {"FIXTURE": True}, "records": records[folder]})
        )
        (d / "label_generation_audit.json").write_text('{"FIXTURE": "must never be opened"}')
        (d / "source_trace.json").write_text('{"FIXTURE": "must never be opened"}')
    (OUT / "train" / "split_manifest.json").write_text(
        json.dumps(
            {
                "metadata": {"counts": counts, "positives": positives, "FIXTURE": True},
                "split": manifest,
            }
        )
    )
    (OUT / "truth.json").write_text(json.dumps(truth, indent=0))


if __name__ == "__main__":
    main()
