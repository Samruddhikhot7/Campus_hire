"""The api image installs no ML libraries (pyproject: the base dependencies only): the api, its
workers and every route must import without them."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BLOCKED = ("numpy", "joblib", "sklearn", "scipy", "torch", "transformers", "shap", "rapidfuzz")


def test_api_and_workers_import_without_ml_libraries() -> None:
    code = (
        "import sys\n"
        f"for name in {BLOCKED!r}: sys.modules[name] = None\n"
        "import app.main, app.worker\n"
        "import app.services.recommendation_job, app.services.feedback, app.services.catalogues\n"
        "app.main.create_app\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        env={"PYTHONPATH": f"{REPO / 'backend'}:{REPO}", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
