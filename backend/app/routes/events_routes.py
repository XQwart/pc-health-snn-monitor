from typing import Literal

from fastapi import APIRouter, Query

from ..dependencies.repositories import EventRepoDep
from ..schemas.event_schemas import EventsListResponse

router = APIRouter()


@router.get("/events")
async def events(
    repository: EventRepoDep,
    severity: Literal["info", "warning", "critical"] | None = None,
    active_only: bool = False,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> EventsListResponse:
    rows = [
        e for e in repository.newest() if severity is None or e["severity"] == severity
    ]
    count = sum(e["status"] == "active" for e in rows)
    rows = sorted(
        (e for e in rows if not active_only or e["status"] == "active"),
        key=lambda e: e["started_at"],
        reverse=True,
    )
    return {
        "items": rows[offset : offset + limit],
        "total": len(rows),
        "active_count": count,
        "offset": offset,
        "limit": limit,
    }
