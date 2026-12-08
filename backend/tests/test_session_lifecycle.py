"""Tests for session lifecycle: replay, pause/resume, live sensors, step_s=60, loop."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from app.core.constants import DEMO_RECORDING_ID
from app.schemas.stream_events import StreamEventType

from .support import (
    API_PREFIX,
    FakeKnpService,
    FakeProbe,
    NoCpuSensorProbe,
    build_minute_series_csv,
    collect_envelopes_until,
    open_test_app,
    wait_for_state,
)


async def test_replay_lifecycle_controls_and_reset(tmp_path: Path) -> None:
    async with open_test_app(tmp_path) as (app, client):
        start_body = {
            "file_id": DEMO_RECORDING_ID,
            "speed": 60.0,
            "model": "persistence",
        }
        started = await client.post(
            f"{API_PREFIX}/session/start-replay", json=start_body
        )
        assert started.status_code == 200
        assert started.json()["state"] == "running"

        conflict = await client.post(
            f"{API_PREFIX}/session/start-replay", json=start_body
        )
        assert conflict.status_code == 409

        paused = await client.post(f"{API_PREFIX}/session/pause")
        assert paused.status_code == 200
        assert paused.json()["state"] == "paused"

        speed_upd = await client.patch(
            f"{API_PREFIX}/session/speed", json={"speed": 120.0}
        )
        assert speed_upd.status_code == 200
        assert speed_upd.json()["speed"] == 120.0

        resumed = await client.post(f"{API_PREFIX}/session/resume")
        assert resumed.status_code == 200
        assert resumed.json()["state"] == "running"

        completed = await wait_for_state(app, "completed", timeout_s=15.0)
        assert completed["progress"]["current_row"] == 540
        assert completed["device"]["device_type"] == "ноутбук"
        assert completed["device"]["gpu_backend"] == "nvml"
        assert completed["latest_minute"] is not None
        assert completed["forecast"] is not None

        speed_after = await client.patch(
            f"{API_PREFIX}/session/speed", json={"speed": 30.0}
        )
        assert speed_after.status_code == 409

        stopped = await client.post(f"{API_PREFIX}/session/stop")
        assert stopped.status_code == 200
        assert stopped.json()["state"] == "idle"
        assert stopped.json()["latest_minute"] is not None

        reset = await client.post(f"{API_PREFIX}/session/reset")
        assert reset.status_code == 200
        reset_body = reset.json()
        assert reset_body["state"] == "idle"
        assert reset_body["latest_tick"] is None
        assert reset_body["latest_minute"] is None
        assert reset_body["forecast"] is None
        assert reset_body["progress"] is None
        assert reset_body["health"]["status"] == "unknown"
        assert reset_body["calibration"]["status"] == "not_started"
        assert (await client.get(f"{API_PREFIX}/telemetry/history")).json()[
            "items"
        ] == []
        assert (await client.get(f"{API_PREFIX}/events")).json()["items"] == []


async def test_replay_unknown_file_and_invalid_transitions(tmp_path: Path) -> None:
    async with open_test_app(tmp_path) as (_, client):
        missing = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={"file_id": "../nonexistent.csv"},
        )
        assert missing.status_code == 404
        assert isinstance(missing.json()["detail"], str)

        assert (await client.post(f"{API_PREFIX}/session/pause")).status_code == 409
        assert (await client.post(f"{API_PREFIX}/session/resume")).status_code == 409
        assert (
            await client.patch(f"{API_PREFIX}/session/speed", json={"speed": 10.0})
        ).status_code == 409


async def test_start_live_fast_fails_503_without_cpu_sensor(tmp_path: Path) -> None:
    async with open_test_app(tmp_path, probe_factory=NoCpuSensorProbe) as (_, client):
        response = await client.post(
            f"{API_PREFIX}/session/start-live",
            json={"device_id": "pc1", "model": "persistence"},
        )
        assert response.status_code == 503
        body = response.json()
        assert isinstance(body["detail"], str)
        assert isinstance(body.get("traceId"), str)
        assert len(body["traceId"]) > 0

        bad_id = await client.post(
            f"{API_PREFIX}/session/start-live",
            json={"device_id": "invalid_name"},
        )
        assert bad_id.status_code == 400


async def test_start_live_preserves_default_cpu_thresholds_and_stops_cleanly(
    tmp_path: Path,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class ControlledProbe(FakeProbe):
        default_thresholds = {
            "cpu_warn_c": None,
            "cpu_crit_c": None,
            "gpu_power_limit_w": None,
        }

        def poll(self) -> dict[str, Any]:
            entered.set()
            release.wait(5.0)
            return super().poll()

        def close(self) -> None:
            if self.primed:
                closed.set()
            super().close()

    async with open_test_app(tmp_path, probe_factory=ControlledProbe) as (app, client):
        started = await client.post(
            f"{API_PREFIX}/session/start-live",
            json={
                "device_id": "pc1",
                "gpu_backend": "none",
                "model": "persistence",
            },
        )
        assert started.status_code == 200
        state = started.json()
        assert state["state"] == "running"
        assert state["thresholds"]["cpu_warn_c"] == 82.0
        assert state["thresholds"]["cpu_crit_c"] == 92.0

        with app.state.stream_broadcaster.subscription() as queue:
            assert await asyncio.to_thread(entered.wait, 5.0)
            release.set()
            envelopes = await collect_envelopes_until(
                queue,
                lambda env: env.type is StreamEventType.TICK,
                timeout_s=5.0,
            )
        tick = envelopes[-1].payload["tick"]
        assert tick["cpu_temp_c"] == 51.0
        assert tick["cpu_util_pct"] is None
        assert tick["gpu_temp_c"] is None

        stopped = await client.post(f"{API_PREFIX}/session/stop")
        assert stopped.status_code == 200
        assert stopped.json()["state"] == "idle"
        assert closed.is_set()


async def test_live_stop_waits_for_inflight_poll_before_closing_probe(
    tmp_path: Path,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class BlockingPollProbe(FakeProbe):
        def poll(self) -> dict[str, Any]:
            entered.set()
            assert release.wait(5.0)
            assert not closed.is_set()
            return super().poll()

        def close(self) -> None:
            if self.primed:
                closed.set()
            super().close()

    async with open_test_app(
        tmp_path, probe_factory=BlockingPollProbe
    ) as (_, client):
        started = await client.post(
            f"{API_PREFIX}/session/start-live",
            json={
                "device_id": "pc1",
                "gpu_backend": "none",
                "model": "persistence",
            },
        )
        assert started.status_code == 200
        assert await asyncio.to_thread(entered.wait, 5.0)

        stop_task = asyncio.create_task(client.post(f"{API_PREFIX}/session/stop"))
        await asyncio.sleep(0.05)
        assert not closed.is_set()
        assert not stop_task.done()

        release.set()
        stopped = await stop_task
        assert stopped.status_code == 200
        assert stopped.json()["state"] == "idle"
        assert closed.is_set()


async def test_step_60_minute_csv_replay_completes_with_all_minutes(
    tmp_path: Path,
) -> None:
    csv_bytes = build_minute_series_csv(
        [50.0, 51.0, 52.0, 51.5, 52.5],
        device_id="pc2",
        stage="idle",
        step_s=60,
    )
    async with open_test_app(tmp_path) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("minute_series.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        assert uploaded.json()["step_s"] == 60

        file_id = uploaded.json()["file_id"]
        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={"file_id": file_id, "speed": 120.0, "model": "persistence"},
        )
        assert started.status_code == 200
        completed = await wait_for_state(app, "completed", timeout_s=5.0)
        assert completed["progress"]["current_row"] == 5

        history = (await client.get(f"{API_PREFIX}/telemetry/history")).json()
        assert len(history["items"]) == 5
        assert [p["cpu_temp_c"] for p in history["items"]] == [
            50.0,
            51.0,
            52.0,
            51.5,
            52.5,
        ]


async def test_loop_replay_calls_knp_reset_on_wrap(tmp_path: Path) -> None:
    csv_bytes = build_minute_series_csv(
        [48.0, 49.0, 50.0],
        device_id="pc2",
        stage="idle",
        step_s=60,
    )
    knp = FakeKnpService(online=True)
    async with open_test_app(tmp_path, knp=knp) as (app, client):
        uploaded = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("loop_3m.csv", csv_bytes)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert uploaded.status_code == 201
        file_id = uploaded.json()["file_id"]

        with app.state.stream_broadcaster.subscription() as queue:
            started = await client.post(
                f"{API_PREFIX}/session/start-replay",
                json={
                    "file_id": file_id,
                    "speed": 120.0,
                    "model": "knp_snn",
                    "loop": True,
                },
            )
            assert started.status_code == 200
            minute_count = 0

            def _wrapped(env: Any) -> bool:
                nonlocal minute_count
                if env.type is StreamEventType.MINUTE:
                    minute_count += 1
                return minute_count >= 5

            await collect_envelopes_until(queue, _wrapped, timeout_s=5.0)

        stopped = await client.post(f"{API_PREFIX}/session/stop")
        assert stopped.status_code == 200
        assert len(knp.reset_calls) >= 2
        assert all(call["device_id"] == "pc2" for call in knp.reset_calls)


async def test_calibration_file_id_prefits_t_base_on_start_replay(
    tmp_path: Path,
) -> None:
    calm_csv = build_minute_series_csv(
        [44.0, 45.0, 46.0],
        device_id="pc2",
        stage="idle",
        step_s=60,
        start_iso="2026-12-07T09:50:00Z",
    )
    run_csv = build_minute_series_csv(
        [60.0, 62.0],
        device_id="pc2",
        stage="normal",
        step_s=60,
        start_iso="2026-12-07T10:00:00Z",
    )
    async with open_test_app(tmp_path) as (app, client):
        cal_up = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("cal.csv", calm_csv)},
            data={"source": "unified", "device_id": "pc2"},
        )
        run_up = await client.post(
            f"{API_PREFIX}/session/upload",
            files={"file": ("run.csv", run_csv)},
            data={"source": "unified", "device_id": "pc2"},
        )
        assert cal_up.status_code == 201
        assert run_up.status_code == 201

        started = await client.post(
            f"{API_PREFIX}/session/start-replay",
            json={
                "file_id": run_up.json()["file_id"],
                "calibration_file_id": cal_up.json()["file_id"],
                "speed": 120.0,
                "model": "persistence",
            },
        )
        assert started.status_code == 200
        assert started.json()["thresholds"]["t_base_cpu_c"] == 45.0

        await wait_for_state(app, "completed", timeout_s=5.0)
        history = (await client.get(f"{API_PREFIX}/telemetry/history")).json()
        items = history["items"]
        assert items[0]["cpu_temp_base_c"] == 45.0
        assert items[0]["cpu_temp_rel_c"] == 15.0
