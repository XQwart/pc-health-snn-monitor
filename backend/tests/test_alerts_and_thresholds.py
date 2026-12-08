from fastapi.testclient import TestClient

from backend.app.core.constants import DEMO
from backend.app.main import create_app
from backend.app.services.alert_service import unknown

from .support import API, wait_state


def test_baseline_patch_updates_minute_features(client):
    rows = DEMO.read_bytes().splitlines()[:92]
    uploaded = client.post(
        API + "/session/upload", files={"file": ("sample.csv", b"\n".join(rows))}
    )
    uploaded.raise_for_status()
    key = uploaded.json()["file_id"]
    started = client.post(
        API + "/session/start-replay",
        json={
            "file_id": key,
            "calibration_file_id": key,
            "speed": 120,
            "model": "persistence",
        },
    )
    started.raise_for_status()
    assert started.json()["thresholds"]["t_base_cpu_c"] is not None
    updated = client.patch(API + "/thresholds", json={"t_base_cpu_c": 30})
    assert updated.json()["t_base_cpu_c"] == 30
    wait_state(client, "completed")
    points = client.get(API + "/telemetry/history").json()["items"]
    measured = next(p for p in points if p["cpu_temp_c"] is not None)
    assert measured["cpu_temp_base_c"] == 30
    assert measured["cpu_temp_rel_c"] == measured["cpu_temp_c"] - 30


def test_detector_incident(tmp_path):
    class Detector:
        def evaluate(self, minute, previous, forecast, thresholds):
            ts = minute["timestamp"]
            assert previous is None or previous["target_timestamp"] == ts
            assert forecast["target_timestamp"] > ts
            return unknown(ts), [
                {
                    "id": "test-event",
                    "device_id": "pc2",
                    "code": "test",
                    "severity": "info",
                    "title": "Тестовый инцидент",
                    "message": "test fixture",
                    "status": "resolved" if previous else "active",
                    "started_at": "2026-11-07T10:07:00Z",
                    "updated_at": ts,
                    "ended_at": ts if previous else None,
                    "metrics_snapshot": {},
                }
            ]

    with TestClient(create_app(uploads=tmp_path, detector_factory=Detector)) as c:
        with c.websocket_connect(API + "/ws/telemetry") as ws:
            data = b"\n".join(DEMO.read_bytes().splitlines()[:92])
            result = c.post(
                API + "/session/upload",
                files={"file": ("test.csv", data)},
            )
            assert result.status_code == 201, result.text
            c.post(
                API + "/session/start-replay",
                json={
                    "file_id": result.json()["file_id"],
                    "model": "persistence",
                    "speed": 120,
                },
            ).raise_for_status()
            statuses = []
            while len(statuses) < 2:
                msg = ws.receive_json()
                if msg["type"] == "event":
                    statuses.append(msg["payload"]["status"])
            assert statuses == ["active", "resolved"]
        wait_state(c, "completed")
        journal = c.get(API + "/events").json()
        assert journal["total"] == 1 and journal["active_count"] == 0
        assert c.get(API + "/reports/export").json()["events"] == journal["items"]
        assert "test-event" in c.get(API + "/reports/export?format=csv").text
