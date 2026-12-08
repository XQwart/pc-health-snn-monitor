from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request, WebSocket, status
from fastapi.responses import StreamingResponse

from ..core.constants import DEFAULT_STREAM_REPLAY_MINUTES, MAX_HISTORY_LIMIT
from ..dependencies import StreamServiceDep
from ..services.stream_service import SSE_HEADERS, SSE_MEDIA_TYPE

router = APIRouter(tags=["stream"])


@router.websocket("/ws/telemetry")
async def telemetry_websocket(
    ws: WebSocket,
    stream_service: StreamServiceDep,
    include_history: bool = True,
    history_limit: Annotated[
        int, Query(ge=0, le=MAX_HISTORY_LIMIT)
    ] = DEFAULT_STREAM_REPLAY_MINUTES,
) -> None:
    await stream_service.serve_websocket(
        ws,
        include_history=include_history,
        history_limit=history_limit,
    )


@router.get("/stream/telemetry", status_code=status.HTTP_200_OK)
async def telemetry_sse_stream(
    request: Request,
    stream_service: StreamServiceDep,
    include_history: bool = True,
    history_limit: Annotated[
        int, Query(ge=0, le=MAX_HISTORY_LIMIT)
    ] = DEFAULT_STREAM_REPLAY_MINUTES,
) -> StreamingResponse:
    return StreamingResponse(
        stream_service.iter_sse_frames(
            request.is_disconnected,
            include_history=include_history,
            history_limit=history_limit,
        ),
        media_type=SSE_MEDIA_TYPE,
        headers=SSE_HEADERS,
    )
