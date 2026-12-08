import asyncio
import json
from contextlib import contextmanager

import anyio
from fastapi import APIRouter, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from ..schemas.stream_events import envelope

router = APIRouter()


@contextmanager
def subscribed(session, include_history, limit):
    queue = asyncio.Queue(maxsize=256)
    session.stream.listeners.add(queue)
    try:
        queue.put_nowait(
            envelope(
                "snapshot",
                {
                    "session": session.snapshot(),
                    "history": list(session.telemetry.minutes)[-limit:]
                    if include_history
                    else [],
                    "events": session.events.newest() if include_history else [],
                },
            )
        )
        yield queue
    finally:
        session.stream.listeners.discard(queue)


@router.websocket("/ws/telemetry")
async def websocket(
    ws: WebSocket,
    include_history: bool = True,
    history_limit: int = Query(30, ge=1, le=1440),
):
    await ws.accept()
    with subscribed(ws.app.state.session, include_history, history_limit) as queue:

        async def send():
            while (message := await queue.get()) is not None:
                await ws.send_json(message)
            await ws.close(code=1013)

        async def receive():
            while True:
                message = await ws.receive_json()
                if isinstance(message, dict) and message.get("type") == "ping":
                    await queue.put(envelope("pong", {}))

        async with anyio.create_task_group() as group:

            async def run(fn):
                try:
                    await fn()
                except (WebSocketDisconnect, ValueError):
                    pass
                finally:
                    group.cancel_scope.cancel()

            group.start_soon(run, send)
            group.start_soon(run, receive)


@router.get("/stream/telemetry")
async def stream(
    request: Request,
    include_history: bool = True,
    history_limit: int = Query(30, ge=1, le=1440),
):
    async def frames():
        with subscribed(
            request.app.state.session, include_history, history_limit
        ) as queue:
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), 15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if message is None:
                    return
                yield f"event: {message['type']}\ndata: {json.dumps(message, ensure_ascii=False, allow_nan=False)}\n\n"

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
