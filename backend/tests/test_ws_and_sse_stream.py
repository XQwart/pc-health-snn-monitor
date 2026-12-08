"""Tests for WebSocket /ws/telemetry, SSE /stream/telemetry, and StreamBroadcaster."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from app.main import create_app
from app.schemas.stream_events import StreamEventType
from app.services.stream_broadcaster import StreamBroadcaster
from fastapi import FastAPI
from fastapi.testclient import TestClient

from .support import (
    API_PREFIX,
    FakeKnpService,
    build_minute_series_csv,
    make_probe_class,
    make_test_config,
    open_test_app,
    parse_sse_frame,
    wait_for_state,
)


def _make_sse_scope(query_string: str) -> dict[str, Any]:
    path = f"{API_PREFIX}/stream/telemetry"
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("test", 80),
    }


def _record_asgi_message(
    message: dict[str, Any],
    headers: dict[str, str],
    chunks: asyncio.Queue[bytes | None],
) -> None:
    if message["type"] == "http.response.start":
        for raw_key, raw_val in message.get("headers", ()):
            headers[raw_key.decode("latin1").lower()] = raw_val.decode("latin1")
        return
    if message["type"] != "http.response.body":
        return
    body = message.get("body", b"")
    if body:
        chunks.put_nowait(body)
    if not message.get("more_body", False):
        chunks.put_nowait(None)


async def _consume_sse_chunks(
    chunks: asyncio.Queue[bytes | None],
    target_frames: int,
    after_snapshot: Callable[[], Awaitable[None]] | None,
) -> list[str]:
    buffer = ""
    frames: list[str] = []
    triggered = False
    while len(frames) < target_frames:
        chunk = await chunks.get()
        if chunk is None:
            break
        buffer += chunk.decode("utf-8")
        while "\n\n" in buffer and len(frames) < target_frames:
            frame, buffer = buffer.split("\n\n", 1)
            if not frame:
                continue
            frames.append(frame)
            if not triggered and after_snapshot is not None:
                triggered = True
                await after_snapshot()
    return frames


async def _read_sse_frames(
    app: FastAPI,
    query_string: str,
    target_frames: int,
    *,
    after_snapshot: Callable[[], Awaitable[None]] | None = None,
    timeout_s: float = 5.0,
) -> tuple[dict[str, str], list[str]]:
    disconnect = asyncio.Event()
    headers: dict[str, str] = {}
    chunks: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        _record_asgi_message(message, headers, chunks)

    task = asyncio.create_task(app(_make_sse_scope(query_string), receive, send))
    try:
        async with asyncio.timeout(timeout_s):
            frames = await _consume_sse_chunks(chunks, target_frames, after_snapshot)
    finally:
        disconnect.set()
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    return headers, frames


def test_websocket_snapshot_ping_malformed_json_and_live_broadcasts(
    tmp_path: Path,
) -> None:
    hot_csv = build_minute_series_csv(
        [60.0, 93.0],
        device_id="pc2",
        stage="poor_cooling",
        step_s=60,
        throttle_cnt=12,
    )
    knp = FakeKnpService(online=False)
    app = create_app(
        config=make_test_config(tmp_path),
        probe_factory=make_probe_class(),
        knp_http_client=knp.make_client(),
    )

    with TestClient(app) as client:
        uploaded = client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("ws_hot.csv", hot_csv)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        file_id = uploaded.json()["file_id"]

        with client.websocket_connect(f"{API_PREFIX}/ws/telemetry") as ws:
            snapshot = ws.receive_json()
            assert snapshot["type"] == "snapshot"
            assert "session" in snapshot["payload"]
            assert snapshot["payload"]["history"] == []

            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"
            assert pong["payload"] == {}

            ws.send_text("{malformed json")
            ws.send_json({"type": "ping"})
            pong_after_bad = ws.receive_json()
            assert pong_after_bad["type"] == "pong"

            started = client.post(
                f"{API_PREFIX}/session/start-replay",
                json={"file_id": file_id, "speed": 120.0, "model": "persistence"},
            )
            assert started.status_code == 200

            seen_types: set[str] = set()
            while True:
                message = ws.receive_json()
                seen_types.add(message["type"])
                if (
                    message["type"] == "status"
                    and message["payload"].get("state") == "completed"
                ):
                    break

            assert {"tick", "minute", "event", "status"} <= seen_types

        with client.websocket_connect(
            f"{API_PREFIX}/ws/telemetry?include_history=true&history_limit=1"
        ) as ws_limited:
            replay_snap = ws_limited.receive_json()
            assert replay_snap["type"] == "snapshot"
            assert len(replay_snap["payload"]["history"]) == 1
            assert len(replay_snap["payload"]["events"]) >= 1

        with client.websocket_connect(
            f"{API_PREFIX}/ws/telemetry?include_history=false"
        ) as ws_no_hist:
            empty_snap = ws_no_hist.receive_json()
            assert empty_snap["type"] == "snapshot"
            assert empty_snap["payload"]["history"] == []
            assert empty_snap["payload"]["events"] == []


async def test_sse_stream_initial_snapshot_named_events_and_keepalive(
    tmp_path: Path,
) -> None:
    csv_bytes = build_minute_series_csv([50.0, 51.0, 52.0], step_s=60)
    async with open_test_app(tmp_path, sse_keepalive_s=0.05) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("sse_3m.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={
                "file_id": uploaded.json()["file_id"],
                "speed": 120.0,
                "model": "persistence",
            },
        )
        assert started.status_code == 200
        await wait_for_state(app, "completed", timeout_s=5.0)

        async def _push_status_event() -> None:
            app.state.stream_broadcaster.broadcast(
                StreamEventType.STATUS,
                app.state.session_manager.snapshot(),
            )

        headers, frames = await _read_sse_frames(
            app,
            "include_history=true&history_limit=2",
            target_frames=3,
            after_snapshot=_push_status_event,
        )

        assert headers["content-type"].startswith("text/event-stream")
        assert headers["cache-control"] == "no-cache, no-transform"
        assert headers["x-accel-buffering"] == "no"

        event_0, envelope_0 = parse_sse_frame(frames[0])
        assert event_0 == "snapshot"
        assert envelope_0 is not None
        assert envelope_0["type"] == "snapshot"
        assert len(envelope_0["payload"]["history"]) == 2

        event_1, envelope_1 = parse_sse_frame(frames[1])
        assert event_1 == "status"
        assert envelope_1 is not None
        assert envelope_1["type"] == "status"
        assert envelope_1["payload"]["state"] == "completed"

        assert frames[2] == ": keepalive"


def test_stream_broadcaster_drops_oldest_for_slow_subscriber_only() -> None:
    broadcaster = StreamBroadcaster(maxsize=10)
    slow = broadcaster.subscribe(maxsize=2)
    fast = broadcaster.subscribe(maxsize=10)
    try:
        for idx in range(5):
            broadcaster.broadcast(StreamEventType.TICK, {"row": idx})

        slow_rows = [slow.get_nowait().payload["row"] for _ in range(slow.qsize())]
        fast_rows = [fast.get_nowait().payload["row"] for _ in range(fast.qsize())]
        assert slow_rows == [3, 4]
        assert fast_rows == [0, 1, 2, 3, 4]
    finally:
        broadcaster.unsubscribe(slow)
        broadcaster.unsubscribe(fast)
