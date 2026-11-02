"""Companies: admin editors write; students read active companies only. Writes are audited."""

import uuid
from typing import Any

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import DbDep, EditorDep, PageDep, PrincipalDep, paginate
from app.core.problems import ProblemError
from app.db.models import Company
from app.services import audit

router = APIRouter(prefix="/companies", tags=["companies"])


class CompanyIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    sector: str | None = Field(default=None, max_length=100)
    active: bool = True


def _out(c: Company) -> dict[str, Any]:
    return {"id": str(c.id), "name": c.name, "sector": c.sector, "active": c.active}


@router.get("")
def list_companies(
    db: DbDep, principal: PrincipalDep, response: Response, page: PageDep
) -> list[dict[str, Any]]:
    query = select(Company).order_by(Company.name)
    if not principal.is_admin:
        query = query.where(Company.active)
    response.headers["Cache-Control"] = "no-store"
    return [_out(c) for c in paginate(response, list(db.scalars(query)), page)]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_company(body: CompanyIn, db: DbDep, editor: EditorDep) -> dict[str, Any]:
    if db.scalar(select(Company).where(Company.name == body.name.strip())) is not None:
        raise ProblemError(409, "company_exists", "A company with this name exists")
    row = Company(id=uuid.uuid4(), name=body.name.strip(), sector=body.sector, active=body.active)
    db.add(row)
    audit.record(db, editor, "company.create", "company", row.id, detail=body.model_dump())
    db.commit()
    return _out(row)


@router.put("/{company_id}")
def update_company(
    company_id: uuid.UUID, body: CompanyIn, db: DbDep, editor: EditorDep
) -> dict[str, Any]:
    row = db.get(Company, company_id)
    if row is None:
        raise ProblemError(404, "company_not_found", "Company not found")
    row.name, row.sector, row.active = body.name.strip(), body.sector, body.active
    audit.record(db, editor, "company.update", "company", row.id, detail=body.model_dump())
    db.commit()
    return _out(row)
