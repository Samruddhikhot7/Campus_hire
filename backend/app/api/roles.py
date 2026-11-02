"""POST /roles/classify: role suitability (docs/architecture.md, API architecture).

No role model is served: the role study runs only on real faculty role labels, and none exist
yet (docs/role_study.md). The route answers 409 and says what is needed, instead of a number.
"""

from typing import Any

from fastapi import APIRouter

from app.api.deps import PrincipalDep
from app.core.problems import ProblemError

router = APIRouter(prefix="/roles", tags=["roles"])


@router.post("/classify")
def classify(_: PrincipalDep) -> dict[str, Any]:
    raise ProblemError(
        409,
        "no_role_model",
        "No role model is available",
        "the role study needs real role labels from at least two faculty annotators "
        "(docs/annotation.md); no role model has been trained or registered",
    )
