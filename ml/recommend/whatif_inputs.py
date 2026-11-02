"""What the what-if needs without numpy (the api image has none): its labels, the candidate
limit and the text change. ml/recommend/whatif.py does the scoring in ml-service."""

LABEL_SYNTHETIC = "association learned from simulated outcomes, not advice about real hiring"
LABEL_REAL = "an association in past data, not a cause"
CANDIDATES_WITHOUT_POSTING = 15


def label(data_provenance: str) -> str:
    return LABEL_SYNTHETIC if data_provenance == "synthetic" else LABEL_REAL


def add_skill_to_text(text: str, skills_span: tuple[int, int] | None, skill: str) -> str:
    """The résumé text with `skill` appended to its skills section (span into `text`), or with a
    new skills section at the end when the résumé has none."""
    if skills_span is None:
        return f"{text.rstrip()}\n\nSkills\n{skill}\n"
    head = text[: skills_span[1]]
    kept = head.rstrip()
    return f"{kept}, {skill}{head[len(kept) :]}{text[skills_span[1] :]}"
