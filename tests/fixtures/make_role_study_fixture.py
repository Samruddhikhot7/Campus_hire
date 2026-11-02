"""Write FIXTURE_role_study.jsonl: 36 invented, watermarked résumé texts with role labels.

    python tests/fixtures/make_role_study_fixture.py

Deterministic. Only for tests of ml/role_study (which never import this file). Each text uses
words typical of its roles, so a working pipeline separates the roles and a shuffled-label run
cannot. Two records share a team project and two are near-duplicates, to exercise grouping.
"""

import json
import random
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent / "FIXTURE_role_study.jsonl"
ROLE_WORDS = {
    "backend": ["node.js", "express", "postgresql", "rest api", "microservices", "django", "redis"],
    "web_frontend": ["react", "css", "html", "tailwind", "next.js", "javascript", "figma"],
    "data_ml": [
        "pandas",
        "scikit-learn",
        "tensorflow",
        "numpy",
        "machine learning",
        "nlp",
        "kaggle",
    ],
}
COMMON = ["git", "teamwork", "communication", "github", "linux", "problem solving", "leadership"]
PLAN = (
    [["backend"]] * 10
    + [["web_frontend"]] * 10
    + [["data_ml"]] * 10
    + [["backend", "web_frontend"]] * 3
    + [["data_ml", "backend"]] * 3
)


def main() -> None:
    rng = random.Random(20261031)  # noqa: S311 - fixture text, not security
    lines: list[dict[str, Any]] = []
    for i, roles in enumerate(PLAN):
        words = [w for r in roles for w in rng.sample(ROLE_WORDS[r], 4)] + rng.sample(COMMON, 3)
        rng.shuffle(words)
        project = f"FIXTURE project {i:02d} {rng.choice(['tracker', 'portal', 'bot', 'app'])}"
        if i in (0, 1):
            project = "FIXTURE Hostel Mess Ledger"  # a team project shared by two résumés
        text = (
            f"[NAME]\n[EMAIL] | [PHONE]\nFIXTURE résumé {i:02d}: invented, not a real person.\n"
            f"Skills: {', '.join(words)}.\nProjects: {project}, built with {words[0]} and "
            f"{words[1]}.\nInternship: FIXTURE Labs, worked with {words[2]}."
        )
        if i == 3:
            text = lines[2]["text_masked"].replace("résumé 02", "résumé 03")  # near-duplicate
        lines.append(
            {
                "resume_id": f"FIXTURE-{i:03d}",
                "text_masked": text,
                "project_names": [project],
                "roles": roles,
                "primary_role": roles[0],
                "n_annotators": 2,
            }
        )
    lines[3]["roles"], lines[3]["primary_role"] = lines[2]["roles"], lines[2]["primary_role"]
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines))


if __name__ == "__main__":
    main()
