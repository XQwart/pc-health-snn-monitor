import asyncio
import threading
import time

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.routes.stream_routes import stream

from .support import API, FakeProbe


def test_live_ws_and_sse(tmp_path):
    app = create_app(uploads=tmp_path, probe_factory=FakeProbe)
    with TestClient(app) as c, c.websocket_connect(API + "/ws/telemetry") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        assert (
            c.post(
                API + "/session/start-live",
                json={"gpu_backend": "none", "model": "persistence"},
            ).status_code
            == 200
        )
        while (msg := ws.receive_json())["type"] != "tick":
            assert msg["type"] != "error", msg
        tick = msg["payload"]["tick"]
        assert (
            tick["cpu_temp_c"] == 51
            and tick["cpu_util_pct"] is tick["gpu_temp_c"] is None
        )
        c.post(API + "/session/stop")
        assert c.get(API + "/session/state").json()["latest_tick"] == tick

        async def first_frame():
            response = await stream(type("Request", (), {"app": app})(), True, 30)
            frame = await anext(response.body_iterator)
            await response.body_iterator.aclose()
            return frame

        assert asyncio.run(first_frame()).startswith("event: snapshot\ndata: ")


def test_stop_waits_for_inflight_read(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from .support import FakeProbe

    entered, release, closed = (threading.Event() for _ in range(3))

    class BlockingProbe(FakeProbe):
        def poll(self):
            entered.set()
            assert release.wait(5)
            assert not closed.is_set()
            return super().poll()

        def close(self):
            closed.set()

    with TestClient(
        create_app(uploads=tmp_path, probe_factory=BlockingProbe)
    ) as client:
        client.post(
            API + "/session/start-live",
            json={"model": "persistence", "gpu_backend": "none"},
        ).raise_for_status()
        assert entered.wait(3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            stopped = pool.submit(client.post, API + "/session/stop")
            time.sleep(0.1)
            assert not closed.is_set() and not stopped.done()
            release.set()
            state = stopped.result(timeout=3).json()
            assert state["latest_tick"] is None and state["state"] == "idle"
            assert closed.is_set()


def test_slow_subscriber_does_not_drop_ticks_for_other_clients():
    from backend.app.services.stream_broadcaster import StreamBroadcaster

    stream = StreamBroadcaster()
    slow, fast = asyncio.Queue(2), asyncio.Queue(10)
    stream.listeners.update((slow, fast))
    for i in range(5):
        stream.publish("tick", {"row": i})
    assert slow.get_nowait() is None and slow not in stream.listeners
    assert [fast.get_nowait()["payload"]["row"] for _ in range(5)] == list(range(5))
