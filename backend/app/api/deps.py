import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Literal, TypeVar

from fastapi import Depends, Header, Query, Response
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.problems import ProblemError
from app.db.session import get_sessionmaker
from app.services.analyses import AnalysisQueue, RqAnalysisQueue
from app.services.explanations import ExplainQueue, RqExplainQueue
from app.services.match_job import MatchQueue, RqMatchQueue
from app.services.ml_client import HttpMlClient, MlClient
from app.services.parsing_job import ParseQueue, RqParseQueue
from app.services.prediction_job import RqEmbeddingQueue
from app.services.predictions import EmbeddingQueue
from app.services.realcheck import RealCheckQueue, RqRealCheckQueue
from app.services.recommendation_job import RqRecommendQueue
from app.services.recommendations import RecommendQueue
from app.services.storage import FileStore, LocalFileStore
from app.services.study_job import RqStudyQueue, StudyQueue

T = TypeVar("T")
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_db() -> Iterator[Session]:
    with get_sessionmaker()() as session:
        yield session


def current_student_id(
    settings: SettingsDep,
    x_dev_student_id: Annotated[str | None, Header()] = None,
) -> uuid.UUID:
    """Interim identity: replaced by JWT authentication (module M9). Off unless
    DEV_AUTH_ENABLED=true, and refused in production by Settings validation."""
    if not settings.dev_auth_enabled:
        raise ProblemError(401, "not_authenticated", "Authentication required")
    try:
        return uuid.UUID(x_dev_student_id or "")
    except ValueError:
        raise ProblemError(
            401, "not_authenticated", "Authentication required", "send X-Dev-Student-Id: <uuid>"
        ) from None


Role = Literal["student", "admin_viewer", "admin_editor"]
ADMIN_ROLES: frozenset[str] = frozenset({"admin_viewer", "admin_editor"})


@dataclass(frozen=True)
class Principal:
    id: uuid.UUID
    role: Role

    @property
    def is_admin(self) -> bool:
        return self.role in ADMIN_ROLES


def current_principal(
    settings: SettingsDep,
    x_dev_student_id: Annotated[str | None, Header()] = None,
    x_dev_admin_id: Annotated[str | None, Header()] = None,
    x_dev_role: Annotated[str | None, Header()] = None,
) -> Principal:
    """Interim identity (module M9 replaces it): a student sends X-Dev-Student-Id; an admin
    sends X-Dev-Admin-Id and X-Dev-Role (admin_viewer or admin_editor)."""
    if not settings.dev_auth_enabled:
        raise ProblemError(401, "not_authenticated", "Authentication required")
    if x_dev_admin_id:
        if x_dev_role not in ADMIN_ROLES:
            raise ProblemError(
                401,
                "not_authenticated",
                "Authentication required",
                "send X-Dev-Role: admin_viewer or admin_editor",
            )
        try:
            return Principal(uuid.UUID(x_dev_admin_id), x_dev_role)  # type: ignore[arg-type]
        except ValueError:
            raise ProblemError(401, "not_authenticated", "Authentication required") from None
    return Principal(current_student_id(settings, x_dev_student_id), "student")


def require_admin(principal: Annotated[Principal, Depends(current_principal)]) -> Principal:
    if not principal.is_admin:
        raise ProblemError(403, "forbidden", "Admin role required")
    return principal


def require_admin_editor(principal: Annotated[Principal, Depends(current_principal)]) -> Principal:
    if principal.role != "admin_editor":
        raise ProblemError(403, "forbidden", "admin_editor role required")
    return principal


def get_store(settings: SettingsDep) -> FileStore:
    return LocalFileStore(settings.upload_dir)


def get_parse_queue(settings: SettingsDep) -> ParseQueue:
    return RqParseQueue(settings)


def get_match_queue(settings: SettingsDep) -> MatchQueue:
    return RqMatchQueue(settings)


def get_embedding_queue(settings: SettingsDep) -> EmbeddingQueue:
    return RqEmbeddingQueue(settings)


def get_explain_queue(settings: SettingsDep) -> ExplainQueue:
    return RqExplainQueue(settings)


def get_realcheck_queue(settings: SettingsDep) -> RealCheckQueue:
    return RqRealCheckQueue(settings)


def get_study_queue(settings: SettingsDep) -> StudyQueue:
    return RqStudyQueue(settings)


def get_analysis_queue(settings: SettingsDep) -> AnalysisQueue:
    return RqAnalysisQueue(settings)


def get_recommend_queue(settings: SettingsDep) -> RecommendQueue:
    return RqRecommendQueue(settings)


def get_ml_client(settings: SettingsDep) -> MlClient:
    return HttpMlClient(settings)


DbDep = Annotated[Session, Depends(get_db)]
StudentDep = Annotated[uuid.UUID, Depends(current_student_id)]
StoreDep = Annotated[FileStore, Depends(get_store)]
QueueDep = Annotated[ParseQueue, Depends(get_parse_queue)]
MatchQueueDep = Annotated[MatchQueue, Depends(get_match_queue)]
MlClientDep = Annotated[MlClient, Depends(get_ml_client)]
EmbeddingQueueDep = Annotated[EmbeddingQueue, Depends(get_embedding_queue)]
ExplainQueueDep = Annotated[ExplainQueue, Depends(get_explain_queue)]
RecommendQueueDep = Annotated[RecommendQueue, Depends(get_recommend_queue)]
AnalysisQueueDep = Annotated[AnalysisQueue, Depends(get_analysis_queue)]
StudyQueueDep = Annotated[StudyQueue, Depends(get_study_queue)]
RealCheckQueueDep = Annotated[RealCheckQueue, Depends(get_realcheck_queue)]
PrincipalDep = Annotated[Principal, Depends(current_principal)]
AdminDep = Annotated[Principal, Depends(require_admin)]
EditorDep = Annotated[Principal, Depends(require_admin_editor)]


@dataclass(frozen=True)
class Page:
    limit: int
    offset: int


def page_params(
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page:
    return Page(limit, offset)


PageDep = Annotated[Page, Depends(page_params)]


def paginate(response: Response, rows: list[T], page: Page) -> list[T]:
    """One page of `rows`; the total goes in X-Total-Count."""
    response.headers["X-Total-Count"] = str(len(rows))
    return rows[page.offset : page.offset + page.limit]
