"""pre-commit hook: refuse to commit anything that may be student data.

Fails if a staged path is under data/, or is a .pdf, .docx or .csv file outside tests/fixtures/.
pre-commit passes the staged file names as arguments.
"""

import sys
from pathlib import PurePosixPath

BLOCKED_SUFFIXES = frozenset({".pdf", ".docx", ".csv"})
FIXTURES = PurePosixPath("tests/fixtures")


def violation(path: str) -> str | None:
    p = PurePosixPath(path.replace("\\", "/").removeprefix("./"))
    if p.parts and p.parts[0] == "data":
        return "files under data/ are never committed"
    if p.suffix.lower() in BLOCKED_SUFFIXES and not p.is_relative_to(FIXTURES):
        return f"{p.suffix.lower()} files are only allowed under tests/fixtures/"
    return None


def main(argv: list[str]) -> int:
    failures = [(path, reason) for path in argv if (reason := violation(path))]
    for path, reason in failures:
        print(f"blocked: {path}: {reason}", file=sys.stderr)
    if failures:
        print("Unstage these files (git restore --staged <file>).", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
