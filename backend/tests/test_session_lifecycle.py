import threading
import time

from fastapi.testclient import TestClient
from realtime_features import MinuteFeatureProcessor, ProcessorConfig

from backend.app.core.constants import DEMO, ROOT
from backend.app.main import create_app

from .support import API, upload, wait_state


def test_replay_lifecycle_parity_and_export(client):
    c = client
    assert c.get("/").status_code == 200
    assert c.get(API + "/health").status_code == 200
    recording = c.get(API + "/system/info").json()["available_recordings"][1]
    options = {"file_id": recording["file_id"], "speed": 120, "model": "persistence"}
    assert (
        c.post(API + "/session/start-replay", json=options).json()["state"] == "running"
    )
    assert c.post(API + "/session/pause").json()["state"] == "paused"
    pos = c.get(API + "/session/state").json()["progress"]["current_row"]
    time.sleep(0.05)
    assert c.get(API + "/session/state").json()["progress"]["current_row"] == pos
    assert c.post(API + "/session/start-replay", json=options).status_code == 409
    assert upload(c, DEMO, auto_start="true").status_code == 409
    assert c.patch(API + "/session/speed", json={"speed": 120}).status_code == 200
    c.post(API + "/session/resume")
    final = wait_state(c, "completed", timeout=18)
    assert final["progress"]["current_row"] == recording["rows"]
    assert final["health"]["status"] == "calibrating"
    assert final["device"]["device_type"] == "ноутбук"
    report = c.get(API + "/reports/export").json()
    processor = MinuteFeatureProcessor(
        ProcessorConfig(enable_online_baseline_fallback=True)
    )
    import csv

    with (ROOT / "data/demo" / recording["filename"]).open() as f:
        expected = list(processor.push_many(csv.DictReader(f))) + processor.flush()
    assert len(report["telemetry_minutes"]) == len(expected)
    for row, minute in zip(report["telemetry_minutes"], expected):
        for field, value in minute.to_dict().items():
            assert row[field] == value
    assert report["summary"]["assessment_status"] == "calibrating"
    assert {e["code"] for e in report["events"]} == {"crit_cpu_throttle", "fc_cpu"}
    assert all(e["status"] == "resolved" and e["ended_at"] for e in report["events"])
    assert c.patch(API + "/session/speed", json={"speed": 30}).status_code == 409
    c.post(API + "/session/stop")
    assert (
        c.post(
            API + "/session/start-replay", json={"file_id": "../sample.csv"}
        ).status_code
        == 404
    )
    assert c.get(API + "/reports/export").json()["summary"] == report["summary"]
    assert c.get(API + "/reports/export?format=csv").text.startswith("id,")
    assert c.post(API + "/session/reset").json()["forecast"] is None
    assert c.get(API + "/telemetry/history").json()["items"] == []


def test_late_probe_failure(tmp_path):
    gate = threading.Event()

    def fail(**kwargs):
        gate.wait(5)
        raise RuntimeError("test discovery failure")

    with TestClient(create_app(uploads=tmp_path, probe_factory=fail)) as c:
        assert c.post(API + "/session/start-live", json={}).json()["state"] == "running"
        gate.set()
        assert "test discovery" in wait_state(c, "error")["error_message"]


def test_streamed_report_survives_reset(client):
    import json

    from backend.app.services.report_service import export

    session = client.app.state.session

    async def exercise():
        for i in range(1500):
            session.telemetry.add_minute(
                {"index": i, "cpu_temp_c": 80 if i == 0 else 40}
            )
        assert len(session.telemetry.minutes) == 1440
        assert session.telemetry.minutes[0]["index"] == 60
        response = export(session, "json", True)
        parts = []

        async def send(message):
            if message["type"] == "http.response.body":
                if not parts:
                    session.telemetry.add_minute({"index": 1500, "cpu_temp_c": 90})
                    await session.control("reset")
                parts.append(message["body"])

        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
        result = json.loads(b"".join(parts))
        assert result["summary"]["max_cpu_temp_c"] == 80
        assert result["summary"]["minutes_total"] == 1500
        assert [p["index"] for p in result["telemetry_minutes"]] == list(range(1500))
        assert session.telemetry.minutes_total == 0

    client.portal.call(exercise)
