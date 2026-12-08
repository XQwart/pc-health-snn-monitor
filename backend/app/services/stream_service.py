from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress

from fastapi import WebSocket, WebSocketDisconnect

from ..schemas.stream_events import (
    SnapshotPayload,
    StreamEnvelope,
    StreamEventType,
)
from ..schemas.telemetry_schemas import TelemetryMinuteOut
from .session_manager import SessionManager
from .session_state import SessionDependencies

SSE_MEDIA_TYPE: str = "text/event-stream"
SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}
_SSE_KEEPALIVE_FRAME: str = ": keepalive\n\n"
_CLIENT_PING_TYPE: str = "ping"
_WS_SENDER_TASK_NAME: str = "ws-sender"
_WS_RECEIVER_TASK_NAME: str = "ws-receiver"


async def _send_ws_envelope(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    envelope: StreamEnvelope,
) -> None:
    payload = envelope.model_dump_json()
    async with send_lock:
        await ws.send_text(payload)


async def _ws_sender_loop(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    queue: asyncio.Queue[StreamEnvelope],
) -> None:
    try:
        while True:
            envelope = await queue.get()
            await _send_ws_envelope(ws, send_lock, envelope)
    except (WebSocketDisconnect, RuntimeError):
        return


async def _ws_receiver_loop(
    ws: WebSocket,
    send_lock: asyncio.Lock,
) -> None:
    try:
        while True:
            raw_text = await ws.receive_text()
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed.get("type") == _CLIENT_PING_TYPE:
                pong = StreamEnvelope.create(StreamEventType.PONG, {})
                await _send_ws_envelope(ws, send_lock, pong)
    except (WebSocketDisconnect, RuntimeError):
        return


class StreamService:
    """Orchestrates initial snapshots, WebSocket pumps, and SSE event streams."""

    _session_manager: SessionManager
    _deps: SessionDependencies

    def __init__(
        self,
        session_manager: SessionManager,
        deps: SessionDependencies,
    ) -> None:
        self._session_manager = session_manager
        self._deps = deps

    def build_initial_snapshot(
        self,
        *,
        include_history: bool,
        history_limit: int,
    ) -> StreamEnvelope:
        history: list[TelemetryMinuteOut] = []
        events = []
        if include_history:
            if history_limit > 0:
                raw_items, _ = self._deps.telemetry_repo.get_history(
                    resolution="minute",
                    limit=history_limit,
                )
                history = [
                    item for item in raw_items if isinstance(item, TelemetryMinuteOut)
                ]
            events = self._deps.event_repo.all_events()
        payload = SnapshotPayload(
            session=self._session_manager.snapshot(),
            history=history,
            events=events,
        )
        return StreamEnvelope.create(StreamEventType.SNAPSHOT, payload)

    async def serve_websocket(
        self,
        ws: WebSocket,
        *,
        include_history: bool,
        history_limit: int,
    ) -> None:
        """Accept a WebSocket subscriber, emit snapshot, and pump frames until close."""
        await ws.accept()
        send_lock = asyncio.Lock()

        with self._deps.broadcaster.subscription() as queue:
            snapshot = self.build_initial_snapshot(
                include_history=include_history,
                history_limit=history_limit,
            )
            try:
                await _send_ws_envelope(ws, send_lock, snapshot)
            except (WebSocketDisconnect, RuntimeError):
                return

            sender = asyncio.create_task(
                _ws_sender_loop(ws, send_lock, queue),
                name=_WS_SENDER_TASK_NAME,
            )
            receiver = asyncio.create_task(
                _ws_receiver_loop(ws, send_lock),
                name=_WS_RECEIVER_TASK_NAME,
            )
            try:
                await asyncio.wait(
                    {sender, receiver},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for task in (sender, receiver):
                    if not task.done():
                        task.cancel()
                        with suppress(asyncio.CancelledError):
                            await task

    async def iter_sse_frames(
        self,
        is_disconnected: Callable[[], Awaitable[bool]],
        *,
        include_history: bool,
        history_limit: int,
    ) -> AsyncIterator[str]:
        """Yield named SSE frames starting with snapshot and periodic keepalives."""
        with self._deps.broadcaster.subscription() as queue:
            snapshot = self.build_initial_snapshot(
                include_history=include_history,
                history_limit=history_limit,
            )
            yield snapshot.to_sse_frame()
            while not await is_disconnected():
                try:
                    envelope = await asyncio.wait_for(
                        queue.get(),
                        timeout=self._deps.config.sse_keepalive_s,
                    )
                except TimeoutError:
                    if await is_disconnected():
                        break
                    yield _SSE_KEEPALIVE_FRAME
                    continue
                yield envelope.to_sse_frame()
