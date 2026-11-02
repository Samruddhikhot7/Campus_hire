"""Write FIXTURE_placement.jsonl: 160 invented applications (2 batches) for tests only.

    python tests/fixtures/make_placement_fixture.py

Deterministic. ml/ never imports this file or its output. The label depends on CGPA, skill
coverage and semantic similarity, so a working pipeline beats the baselines; companies and
texts are watermarked FIXTURE. Tiny on purpose: the default data gate (150 positives) is NOT
passed by it, which the acceptance test relies on.
"""

import json
import math
import random
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "FIXTURE_placement.jsonl"
BRANCHES = ["CSE", "IT", "ENTC"]
FAMILIES = ["backend", "data_ml", "web_frontend"]


def main() -> None:
    rng = random.Random(20261031)  # noqa: S311 - fixture values, not security
    rows: list[dict[str, Any]] = []
    for i in range(160):
        student = f"FIXTURE-STUDENT-{i // 2:03d}"  # two applications per student
        batch = 2025 if i < 100 else 2026
        cgpa = round(rng.uniform(6.0, 9.8), 2)
        coverage = round(rng.random(), 3)
        semantic = round(rng.uniform(0.4, 0.9), 3)
        z = 2.2 * (cgpa - 8.0) + 3.0 * (coverage - 0.5) + 4.0 * (semantic - 0.65) - 1.0
        label = int(rng.random() < 1 / (1 + math.exp(-z)))
        rows.append(
            {
                "application_id": f"FIXTURE-APP-{i:03d}",
                "student_ref": student,
                "batch": batch,
                "drive_date": f"{batch}-09-15",
                "resume_snapshot_date": f"{batch}-07-01",
                "company": f"FIXTURE Company {i % 4}",
                "role_family": FAMILIES[i % 3],
                "label": label,
                "features": {
                    "cgpa": cgpa,
                    "tenth_percentage": round(rng.uniform(60, 98), 1),
                    "twelfth_percentage": round(rng.uniform(55, 97), 1),
                    "entrance_percentile": rng.choice([None, round(rng.uniform(40, 99), 2)]),
                    "branch": BRANCHES[i % 3],
                    "n_projects": rng.randint(0, 5),
                    "n_internships": rng.randint(0, 2),
                    "internship_months": float(rng.randint(0, 8)),
                    "n_certifications": rng.randint(0, 4),
                    "coding_evidence": rng.randint(0, 3),
                    "skill_coverage": coverage,
                    "lexical_similarity": round(rng.uniform(0.0, 0.3), 3),
                    "semantic_similarity": semantic,
                    "role_family": FAMILIES[i % 3],
                },
                "has_similarity": True,
                "text_masked": f"[NAME]\nFIXTURE résumé {i // 2:03d}: invented, not a person.\n"
                f"Skills: Python, SQL. Project: FIXTURE tracker {i // 2:03d}.",
                "project_names": [f"FIXTURE tracker {i // 2:03d}"],
            }
        )
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()
