from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, status

from ..core.constants import DEFAULT_EVENTS_LIMIT, MAX_EVENTS_LIMIT
from ..dependencies import EventRepoDep
from ..schemas import EventSeverityEnum, EventsListResponse

router = APIRouter(tags=["events"])


@router.get("/events", status_code=status.HTTP_200_OK)
async def list_events(
    event_repo: EventRepoDep,
    severity: EventSeverityEnum | None = None,
    active_only: bool = False,
    limit: Annotated[int, Query(ge=1, le=MAX_EVENTS_LIMIT)] = DEFAULT_EVENTS_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EventsListResponse:
    items, total = event_repo.list_events(
        severity=severity,
        active_only=active_only,
        limit=limit,
        offset=offset,
    )
    return EventsListResponse(
        items=items,
        total=total,
        active_count=event_repo.active_count(severity=severity),
        limit=limit,
        offset=offset,
    )
